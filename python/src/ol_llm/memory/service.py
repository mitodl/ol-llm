"""What call sites hold: the token handling, tracing, and checks around a backend.

Every operation gets a span with the §4 attribution fields (app, use case,
environment, and the per-call ``Attribution``), so recall is visible in the calling
trace. Kinds, subjects, courses, apps and counts are recorded always: they come from
the kind registry and the writer's closed sets. Note text, queries and metadata are
recorded only when ``include_content`` is on and the operation does not run inside a
call whose use case keeps content out of its traces (``UseCase.trace_content``).

Every ``put`` is checked against the kind registry (spec §5.5) before it reaches
the backend, and the deployed service checks it again.
"""

import builtins
import json
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

from opentelemetry.trace import Span

from ol_llm import trace_attributes as attrs
from ol_llm.attribution import NO_ATTRIBUTION, Attribution
from ol_llm.loops import run_coroutine
from ol_llm.memory.errors import MemoryUnsupported
from ol_llm.memory.interface import (
    DEFAULT_SEARCH_LIMIT,
    Capability,
    ForgetStore,
    LearnerCredential,
    MemoryBackend,
    Note,
    NoteStore,
    NoteWrite,
    ServiceCredential,
    TokenSource,
    check_general_name,
)
from ol_llm.memory.kinds import (
    KindScope,
    NoteKind,
    NoteKinds,
    check_course,
    load_note_kinds,
)
from ol_llm.memory.tokens import TokenExchange
from ol_llm.policy import _NAME
from ol_llm.settings import get_settings
from ol_llm.traces import _record_error, content_allowed
from ol_llm.tracing import include_content, tracer_provider

Scope = Literal["learner", "general", "admin"]

MAX_CLOCK_SKEW = timedelta(minutes=1)
"""How far past now an event time may be. A later one is refused: it would also
stop every correction until that time, since an older event never replaces a note."""

_AttributeValue = str | int | float | bool | Sequence[str]


@dataclass(frozen=True, kw_only=True)
class _Call:
    """Who is calling, for the spans, the capability checks and the registry."""

    backend: MemoryBackend
    kinds: NoteKinds
    use_case: str
    attribution: Attribution
    scope: Scope
    general_name: str | None = None

    def require(self, capability: Capability, operation: str) -> None:
        if capability not in self.backend.capabilities:
            msg = f"the {self.backend.name} memory backend does not support {operation}"
            raise MemoryUnsupported(msg, operation=operation)

    def registered(self, name: str) -> NoteKind:
        """Return the kind ``name``, refusing one the registry does not list."""
        if (kind := self.kinds.get(name)) is None:
            msg = f"not registered note kinds: {name}"
            raise ValueError(msg)
        return kind

    def readable(self, kinds: Collection[str] | None) -> builtins.list[str] | None:
        """Return ``kinds`` as a list, refusing a name the registry does not list."""
        if kinds is None:
            return None
        if isinstance(kinds, str):
            msg = f"kinds is a collection of kind names, not the string {kinds!r}"
            raise TypeError(msg)
        if not kinds:
            # Hindsight drops an empty tag filter and returns every kind.
            msg = "kinds is empty; pass None to read every kind"
            raise ValueError(msg)
        unknown = sorted(set(kinds) - set(self.kinds.kinds))
        if unknown:
            msg = f"not registered note kinds: {', '.join(unknown)}"
            raise ValueError(msg)
        return sorted(kinds)

    def write(  # noqa: PLR0913 - the note contract's fields
        self,
        kind_name: str,
        text: str,
        *,
        event_time: datetime,
        subject: str | None,
        course: str | None,
        metadata: Mapping[str, str] | None,
    ) -> NoteWrite:
        """Check a note against the registry and return what the backend stores."""
        scope: KindScope = "general" if self.scope == "general" else "learner"
        kind = self.kinds.writable(kind_name, app=self.backend.app, scope=scope)
        kind.check_subject(subject)
        if kind.course and course is None:
            msg = f"{kind.name!r} notes carry a course"
            raise ValueError(msg)
        if not kind.course and course is not None:
            msg = f"{kind.name!r} notes do not carry a course"
            raise ValueError(msg)
        if course is not None:
            check_course(course)
        if not text.strip():
            msg = "a note has text"
            raise ValueError(msg)
        if len(text) > kind.max_chars:
            msg = (
                f"{kind.name!r} notes are at most {kind.max_chars} characters, "
                f"not {len(text)}"
            )
            raise ValueError(msg)
        if event_time.tzinfo is None or event_time.utcoffset() is None:
            msg = "event_time must be timezone-aware"
            raise ValueError(msg)
        # In UTC, so every comparison is between instants: two datetimes sharing a
        # tzinfo compare by wall clock and ignore fold, which gets a DST fall-back
        # wrong.
        event_time = event_time.astimezone(UTC)
        if event_time > datetime.now(UTC) + MAX_CLOCK_SKEW:
            msg = "event_time is in the future"
            raise ValueError(msg)
        return NoteWrite(
            kind=kind.name,
            source=kind.source,
            subject=subject,
            course=course,
            event_time=event_time,
            text=text,
            metadata=dict(metadata or {}),
        )

    @contextmanager
    def span(
        self,
        operation: str,
        attributes: Mapping[str, _AttributeValue] | None = None,
        content: Mapping[str, _AttributeValue] | None = None,
    ) -> Generator[Span | None]:
        """Open the operation's span; ``None`` when tracing is off."""
        provider = tracer_provider(self.backend.app)
        if provider is None:
            yield None
            return
        with_content = include_content() and content_allowed()
        recorded: dict[str, _AttributeValue] = {
            attrs.attribution("app"): self.backend.app,
            attrs.attribution("use_case"): self.use_case,
            attrs.attribution("environment"): get_settings().environment,
            attrs.MEMORY_OPERATION: operation,
            attrs.MEMORY_SCOPE: self.scope,
            attrs.MEMORY_BACKEND: self.backend.name,
            **(attributes or {}),
        }
        if self.general_name is not None:
            recorded[attrs.MEMORY_GENERAL_NAME] = self.general_name
        for name in ("user_id", "run_id"):
            if (value := getattr(self.attribution, name)) is not None:
                recorded[attrs.attribution(name)] = value
        if self.attribution.thread_id is not None:
            recorded[attrs.CONVERSATION_ID] = self.attribution.thread_id
        if with_content:
            recorded.update(content or {})
        with provider.get_tracer("ol_llm").start_as_current_span(
            f"memory {operation}",
            attributes=recorded,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                yield span
            except Exception as exc:
                _record_error(span, exc, content=with_content)
                raise


def _record_notes(span: Span | None, notes: Sequence[Note]) -> None:
    if span is None or not span.is_recording():
        return
    span.set_attributes(
        {
            attrs.MEMORY_RESULTS_COUNT: len(notes),
            attrs.MEMORY_RESULT_IDS: [note.id for note in notes],
        }
    )
    if include_content() and content_allowed():
        span.set_attribute(
            attrs.MEMORY_RESULTS,
            json.dumps(
                [
                    {
                        "id": note.id,
                        "source": note.source,
                        "event_time": note.event_time.isoformat(),
                        "text": note.text,
                        "score": note.score,
                    }
                    for note in notes
                ]
            ),
        )


def _identity(
    kind: str, subject: str | None, course: str | None = None
) -> dict[str, _AttributeValue]:
    recorded: dict[str, _AttributeValue] = {attrs.MEMORY_KIND: kind}
    if subject is not None:
        recorded[attrs.MEMORY_SUBJECT] = subject
    if course is not None:
        recorded[attrs.MEMORY_COURSE] = course
    return recorded


class _Notes:
    """The five note operations, traced, over one backend store."""

    def __init__(self, store: NoteStore, call: _Call) -> None:
        self._store = store
        self._call = call

    @property
    def app(self) -> str:
        """The app this handle writes as."""
        return self._call.backend.app

    async def put(  # noqa: PLR0913 - the note contract's fields
        self,
        kind: str,
        text: str,
        *,
        event_time: datetime,
        subject: str | None = None,
        course: str | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        """Store this app's note, replacing one of the same kind and subject.

        A note whose event is older than the stored note's is dropped, so a
        delayed retry cannot overwrite newer evidence. There is no update in place.

        :param kind: a kind the registry lists for this app, e.g.
            ``stated-preference``. It fixes the note's source.
        :param text: the note, within the kind's length limit.
        :param event_time: when what the note describes happened; for an
            inferred note, the time of its oldest evidence. Timezone-aware, and
            never defaulted: pass the event's own time, not the time of writing.
        :param subject: what the note is about, for a kind that holds many
            notes, e.g. a bot or a topic. Lowercase letters, digits, ``_`` and
            ``-``; never learner content, since the service does not redact it.
        :param course: the course key, e.g. ``course-v1:MITx+6.00x+1T2026``;
            required for a kind that takes one, refused for any other.
        :param metadata: stored with the note; redacted like the text.
        :raises ValueError: if the registry does not let this app write the kind
            here, or a field breaks its rule.
        :raises MemoryFenced: while the learner's memory is being forgotten.
        :raises MemoryForbidden: if this credential may not write here.
        """
        note = self._call.write(
            kind,
            text,
            event_time=event_time,
            subject=subject,
            course=course,
            metadata=metadata,
        )
        content = {attrs.MEMORY_TEXT: text}
        if metadata:
            content[attrs.MEMORY_METADATA] = json.dumps(dict(metadata))
        with self._call.span("put", _identity(kind, subject, course), content):
            await self._store.put(note)

    async def get(
        self, kind: str, *, subject: str | None = None, app: str | None = None
    ) -> Note:
        """Return the note of ``kind`` and ``subject`` written by ``app``.

        :param kind: the note's kind.
        :param subject: the note's subject, for a kind that holds many notes.
        :param app: the app that wrote it; this app when omitted.
        :returns: the note.
        :rtype: Note
        :raises ValueError: if the kind is not registered or the subject is not
            valid.
        :raises MemoryNotFound: if there is no such note.
        """
        self._call.registered(kind).check_subject(subject)
        writer = app or self.app
        with self._call.span(
            "get", {**_identity(kind, subject), attrs.MEMORY_WRITER: writer}
        ) as span:
            note = await self._store.get(kind, subject=subject, app=writer)
            _record_notes(span, [note])
        return note

    async def search(
        self,
        query: str,
        *,
        kinds: Collection[str] | None = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> builtins.list[Note]:
        """Return up to ``limit`` notes most relevant to ``query``, best first.

        :param query: what to look for.
        :param kinds: the kinds to search; every kind when omitted.
        :param limit: the most notes to return.
        :returns: the notes, each with its score.
        :rtype: list[Note]
        :raises ValueError: if ``limit`` is not positive or a kind is not
            registered.
        :raises MemoryUnsupported: if the backend cannot search.
        """
        if limit < 1:
            msg = f"limit must be positive, not {limit}"
            raise ValueError(msg)
        wanted = self._call.readable(kinds)
        self._call.require("search", "search")
        recorded: dict[str, _AttributeValue] = {attrs.MEMORY_LIMIT: limit}
        if wanted is not None:
            recorded[attrs.MEMORY_KINDS] = wanted
        with self._call.span("search", recorded, {attrs.MEMORY_QUERY: query}) as span:
            notes = await self._store.search(query, kinds=wanted, limit=limit)
            _record_notes(span, notes)
        return notes

    async def delete(self, kind: str, *, subject: str | None = None) -> None:
        """Delete this app's note. Deleting a missing note is not an error.

        :param kind: the note's kind.
        :param subject: the note's subject, for a kind that holds many notes.
        :raises ValueError: if the kind is not registered or the subject is not
            valid.
        :raises MemoryForbidden: if this credential may not write here.
        """
        self._call.registered(kind).check_subject(subject)
        with self._call.span("delete", _identity(kind, subject)):
            await self._store.delete(kind, subject=subject)

    async def list(
        self, *, kinds: Collection[str] | None = None
    ) -> builtins.list[Note]:
        """Return every note of ``kinds``, every app's.

        :param kinds: the kinds to list; every kind when omitted.
        :returns: the notes.
        :rtype: list[Note]
        :raises ValueError: if a kind is not registered.
        """
        wanted = self._call.readable(kinds)
        recorded: dict[str, _AttributeValue] = {}
        if wanted is not None:
            recorded[attrs.MEMORY_KINDS] = wanted
        with self._call.span("list", recorded) as span:
            notes = await self._store.list(kinds=wanted)
            _record_notes(span, notes)
        return notes


class GeneralMemory(_Notes):
    """A general memory: facts that belong to no learner, e.g. about courses.

    Every app reads it. Writing needs the general grant, so only a handle from
    ``Memory.general`` writes; one from ``LearnerMemory.general`` raises
    ``MemoryForbidden`` on ``put`` and ``delete``.
    """


class LearnerMemory(_Notes):
    """One learner's memory, as one app sees it, for one request.

    The learner is whoever the session token was for; nothing names the learner
    otherwise. Every app reads every app's notes for the learner, and writes and
    deletes only its own. The handle holds a token that expires (300 s on the
    deployed service), so get a new one for each request rather than keeping it.
    """

    def __init__(
        self, store: NoteStore, call: _Call, credential: LearnerCredential
    ) -> None:
        """Wrap the backend's store for the learner."""
        super().__init__(store, call)
        self._credential = credential

    def general(self, name: str) -> GeneralMemory:
        """Return the general memory ``name`` to read with this learner's token.

        :param name: e.g. ``courses``: lowercase letters, digits and ``-``.
        :returns: the general memory, read-only.
        :rtype: GeneralMemory
        :raises MemoryUnsupported: if the backend has no general memory.
        """
        check_general_name(name)
        self._call.require("general", "general memory")
        call = _Call(
            backend=self._call.backend,
            kinds=self._call.kinds,
            use_case=self._call.use_case,
            attribution=self._call.attribution,
            scope="general",
            general_name=name,
        )
        return GeneralMemory(self._call.backend.general(name, self._credential), call)


class AdminMemory:
    """The platform's forget path. Only the platform admin client uses it."""

    def __init__(self, store: ForgetStore, call: _Call) -> None:
        """Wrap the backend's forget path."""
        self._store = store
        self._call = call

    async def forget(self, learner_id: str) -> int:
        """Delete everything stored for one learner, for every app, in one call.

        Writes for the learner are refused for as long as the backend's fence
        lasts afterwards (an hour on the deployed service). Repeating it is safe,
        and a caller that gets an error must repeat it: until it completes, the
        learner's memory is fenced but not gone.

        :param learner_id: the learner's platform user id (the Keycloak ``sub``).
        :returns: how many stored items were removed.
        :rtype: int
        """
        with self._call.span(
            "forget", {attrs.attribution("user_id"): learner_id}
        ) as span:
            removed = await self._store.forget(learner_id)
            if span is not None and span.is_recording():
                span.set_attribute(attrs.MEMORY_REMOVED_COUNT, removed)
        return removed


class Memory:
    """An app's memory service client: a backend, plus the tokens it needs.

    Build it from configuration with ``ol_llm.memory.build_memory`` rather than
    naming a backend, so the backend can change without touching call sites.

    :param backend: the backend.
    :param exchange: turns a learner's session token into one for the service;
        ``None`` hands the session token to the backend as it is, for a backend
        without authentication.
    :param general_tokens: the general writer's client-credentials tokens.
    :param admin_tokens: the platform admin client's tokens.
    :param kinds: the note kind registry; the one released with the library when
        omitted. Tests pass their own, for apps the released one does not list.
    """

    def __init__(
        self,
        backend: MemoryBackend,
        *,
        exchange: TokenExchange | None = None,
        general_tokens: TokenSource | None = None,
        admin_tokens: TokenSource | None = None,
        kinds: NoteKinds | None = None,
    ) -> None:
        """Hold the backend, the token sources and the kind registry."""
        self.backend = backend
        self.kinds = kinds if kinds is not None else load_note_kinds()
        self._exchange = exchange
        self._general_tokens = general_tokens
        self._admin_tokens = admin_tokens

    @property
    def app(self) -> str:
        """The app this client writes as."""
        return self.backend.app

    def _call(
        self,
        use_case: str,
        attribution: Attribution,
        scope: Scope,
        general_name: str | None = None,
    ) -> _Call:
        if not _NAME.fullmatch(use_case):
            msg = (
                "use_case must be lowercase letters, digits, and hyphens, e.g. "
                f"'learner-memory', not {use_case!r}"
            )
            raise ValueError(msg)
        return _Call(
            backend=self.backend,
            kinds=self.kinds,
            use_case=use_case,
            attribution=attribution,
            scope=scope,
            general_name=general_name,
        )

    async def learner(
        self,
        session_token: str,
        *,
        use_case: str,
        attribution: Attribution = NO_ATTRIBUTION,
    ) -> LearnerMemory:
        """Return the session's learner's memory, exchanging the token now.

        Call it at the start of each request: the exchanged token is short-lived.

        :param session_token: the learner's session access token, as the gateway
            forwards it. For a backend without authentication, whatever it takes
            (the learner id, for the in-memory backend).
        :param use_case: the call site, e.g. ``tutor-recall``, for the spans.
        :param attribution: the per-call fields for the spans.
        :returns: the learner's memory.
        :rtype: LearnerMemory
        :raises MemoryUnauthenticated: if the session token is refused.
        """
        call = self._call(use_case, attribution, "learner")
        token = session_token
        if self._exchange is not None:
            with call.span("exchange"):
                token = await self._exchange.exchange(session_token)
        credential = LearnerCredential(token)
        return LearnerMemory(self.backend.learner(credential), call, credential)

    def general(
        self,
        name: str,
        *,
        use_case: str,
        attribution: Attribution = NO_ATTRIBUTION,
    ) -> GeneralMemory:
        """Return the general memory ``name`` under the app's general grant.

        :param name: e.g. ``courses``: lowercase letters, digits and ``-``.
        :param use_case: the call site, for the spans.
        :param attribution: the per-call fields for the spans.
        :returns: the general memory.
        :rtype: GeneralMemory
        :raises MemoryUnsupported: if the backend has no general memory.
        :raises ValueError: if the backend needs a general client and none is
            configured.
        """
        check_general_name(name)
        call = self._call(use_case, attribution, "general", name)
        call.require("general", "general memory")
        store = self.backend.general(name, ServiceCredential(self._general_tokens))
        return GeneralMemory(store, call)

    def admin(
        self, *, use_case: str, attribution: Attribution = NO_ATTRIBUTION
    ) -> AdminMemory:
        """Return the forget path, as the platform admin client.

        :param use_case: the call site, e.g. ``account-deletion``, for the spans.
        :param attribution: the per-call fields for the spans.
        :returns: the forget path.
        :rtype: AdminMemory
        :raises MemoryUnsupported: if the backend cannot forget.
        :raises ValueError: if the backend needs an admin client and none is
            configured.
        """
        call = self._call(use_case, attribution, "admin")
        call.require("forget", "forget")
        return AdminMemory(
            self.backend.admin(ServiceCredential(self._admin_tokens)), call
        )


class _SyncNotes:
    """The note operations of an async handle, run on the thread's ol-llm loop."""

    def __init__(self, notes: _Notes) -> None:
        self._notes = notes

    @property
    def app(self) -> str:
        """The app this handle writes as."""
        return self._notes.app

    def put(  # noqa: PLR0913 - the note contract's fields
        self,
        kind: str,
        text: str,
        *,
        event_time: datetime,
        subject: str | None = None,
        course: str | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> None:
        """Store this app's note; see ``LearnerMemory.put``."""
        run_coroutine(
            self._notes.put(
                kind,
                text,
                event_time=event_time,
                subject=subject,
                course=course,
                metadata=metadata,
            )
        )

    def get(
        self, kind: str, *, subject: str | None = None, app: str | None = None
    ) -> Note:
        """Return one note; see ``LearnerMemory.get``."""
        return run_coroutine(self._notes.get(kind, subject=subject, app=app))

    def search(
        self,
        query: str,
        *,
        kinds: Collection[str] | None = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> builtins.list[Note]:
        """Return the notes most relevant to ``query``; see ``LearnerMemory.search``."""
        return run_coroutine(self._notes.search(query, kinds=kinds, limit=limit))

    def delete(self, kind: str, *, subject: str | None = None) -> None:
        """Delete this app's note; see ``LearnerMemory.delete``."""
        run_coroutine(self._notes.delete(kind, subject=subject))

    def list(self, *, kinds: Collection[str] | None = None) -> builtins.list[Note]:
        """Return every note of ``kinds``, every app's; see ``LearnerMemory.list``."""
        return run_coroutine(self._notes.list(kinds=kinds))


class SyncGeneralMemory(_SyncNotes):
    """``GeneralMemory`` for sync code."""


class SyncLearnerMemory(_SyncNotes):
    """``LearnerMemory`` for sync code. Get a new one for each request."""

    def __init__(self, notes: LearnerMemory) -> None:
        """Wrap the async handle."""
        super().__init__(notes)
        self._learner = notes

    def general(self, name: str) -> SyncGeneralMemory:
        """Return the general memory ``name``, read-only; see ``LearnerMemory``."""
        return SyncGeneralMemory(self._learner.general(name))


class SyncAdminMemory:
    """``AdminMemory`` for sync code."""

    def __init__(self, admin: AdminMemory) -> None:
        """Wrap the async forget path."""
        self._admin = admin

    def forget(self, learner_id: str) -> int:
        """Delete everything stored for one learner; see ``AdminMemory.forget``."""
        return run_coroutine(self._admin.forget(learner_id))


class SyncMemory:
    """``Memory`` for sync code (a Django view, a Celery task).

    Every call runs on the calling thread's ol-llm event loop
    (``ol_llm.run_coroutine``), so the backend's connections are built once per
    thread and reused, rather than per call as ``asyncio.run`` would. It shares
    the wrapped ``Memory``'s backend and token sources. Do not call it from inside
    a running event loop; ``await`` the ``Memory`` there instead.

    :param memory: the async client, e.g. from ``build_memory``.
    """

    def __init__(self, memory: Memory) -> None:
        """Wrap ``memory``."""
        self.memory = memory

    @property
    def app(self) -> str:
        """The app this client writes as."""
        return self.memory.app

    def learner(
        self,
        session_token: str,
        *,
        use_case: str,
        attribution: Attribution = NO_ATTRIBUTION,
    ) -> SyncLearnerMemory:
        """Return the session's learner's memory; see ``Memory.learner``."""
        return SyncLearnerMemory(
            run_coroutine(
                self.memory.learner(
                    session_token, use_case=use_case, attribution=attribution
                )
            )
        )

    def general(
        self,
        name: str,
        *,
        use_case: str,
        attribution: Attribution = NO_ATTRIBUTION,
    ) -> SyncGeneralMemory:
        """Return the general memory ``name``; see ``Memory.general``."""
        return SyncGeneralMemory(
            self.memory.general(name, use_case=use_case, attribution=attribution)
        )

    def admin(
        self, *, use_case: str, attribution: Attribution = NO_ATTRIBUTION
    ) -> SyncAdminMemory:
        """Return the forget path; see ``Memory.admin``."""
        return SyncAdminMemory(
            self.memory.admin(use_case=use_case, attribution=attribution)
        )
