"""What a memory backend implements, and the values that cross the interface.

A backend is one app's view of the memory service. It authorizes each call with
the credential it is handed and never takes the learner as an argument: the
learner is whoever the credential is for (spec §5.3 item 5). The library wraps
every backend in ``ol_llm.memory.Memory``, which does the token handling, the
tracing, and the capability checks, so a backend does none of them.

A backend that holds connections keeps them in an ``ol_llm.loops.LoopLocal`` with
a close function, so the runner closes them with their loop and a forked child
drops them. There is no close method on the interface.
"""

import builtins
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol

from ol_llm.memory.kinds import Source

Capability = Literal["search", "general", "forget"]
"""What a backend may lack. A backend without one raises ``MemoryUnsupported``
for it, through ``Memory``, rather than doing nothing."""

ALL_CAPABILITIES: frozenset[Capability] = frozenset({"search", "general", "forget"})

DEFAULT_SEARCH_LIMIT = 3
DEFAULT_TIMEOUT_SECONDS = 10.0
"""Bound on each request to the memory service."""

_SUBJECT = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
_GENERAL_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,61}")


def check_subject(subject: str) -> str:
    """Return ``subject`` if it is a valid note subject, e.g. ``recursion``.

    Lowercase letters, digits, ``_`` and ``-``, at most 63 characters. Subjects
    name notes in the service's document ids, which it does not redact, so a
    subject comes from the writer's own closed set (a bot, a topic in the
    course's outline) and never from learner content.

    :param subject: the subject.
    :returns: the subject.
    :rtype: str
    :raises ValueError: if it is not valid.
    """
    if not _SUBJECT.fullmatch(subject):
        msg = f"note subjects are lowercase letters, digits, _ and -, not {subject!r}"
        raise ValueError(msg)
    return subject


def note_id(app: str, kind: str, subject: str | None) -> str:
    """Return the id a note is stored under: ``<app>.<kind>[.<subject>]``.

    A put with the same app, kind and subject replaces the note, when its event
    is later. None of the parts holds a ``.``, so the id splits back unambiguously.

    :param app: the writing app.
    :param kind: the note's kind.
    :param subject: the note's subject, for a kind that holds many notes.
    :returns: the id.
    :rtype: str
    """
    return f"{app}.{kind}" if subject is None else f"{app}.{kind}.{subject}"


def check_general_name(name: str) -> str:
    """Return ``name`` if it is a valid general memory name, e.g. ``courses``.

    :param name: the name.
    :returns: the name.
    :rtype: str
    :raises ValueError: if it is not lowercase letters, digits and ``-``, at most
        62 characters.
    """
    if not _GENERAL_NAME.fullmatch(name):
        msg = f"general memory names are lowercase letters, digits and -, not {name!r}"
        raise ValueError(msg)
    return name


@dataclass(frozen=True, kw_only=True)
class NoteWrite:
    """A note to store, checked against the kind registry (spec §5.5).

    ``ol_llm.memory.Memory`` builds it; a backend stores it as given.

    :param kind: the note's kind, from the registry.
    :param source: the source the kind fixes.
    :param subject: what the note is about, for a kind that holds many notes.
    :param course: the course key, for a kind that takes one.
    :param event_time: when what the note describes happened; for an inferred
        note, the time of its oldest evidence. Timezone-aware.
    :param text: the note.
    :param metadata: stored with the note.
    """

    kind: str
    source: Source
    subject: str | None
    course: str | None
    event_time: datetime
    text: str
    metadata: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class Note:
    """One stored note.

    A reader reconciles notes by kind, source and time: a note of the same app,
    kind and subject replaces an older one, and notes of different kinds are all
    evidence, with no precedence between them.

    :param kind: the note's kind, from the registry.
    :param source: ``stated``, ``observed`` or ``inferred``, fixed by the kind.
    :param subject: what the note is about, for a kind that holds many notes.
    :param course: the course key, for a kind that takes one.
    :param event_time: when what the note describes happened.
    :param written_at: when the note was last stored.
    :param text: the note, as stored. The deployed service redacts emails, phone
        numbers and secrets before storing it.
    :param app: the app that wrote it.
    :param metadata: what the writer stored with it.
    :param score: the relevance score, on search results only.
    """

    kind: str
    source: Source
    subject: str | None
    course: str | None
    event_time: datetime
    written_at: datetime
    text: str
    app: str
    metadata: Mapping[str, str] = field(default_factory=dict)
    score: float | None = None

    @property
    def id(self) -> str:
        """The id the note is stored under; see ``note_id``."""
        return note_id(self.app, self.kind, self.subject)


class TokenSource(Protocol):
    """Where a service credential's bearer tokens come from."""

    async def token(self, *, refresh: bool = False) -> str:
        """Return a current token.

        :param refresh: fetch a new one even if the cached one has not expired;
            asked once after the service answers 401.
        :returns: the token.
        :rtype: str
        """
        ...


@dataclass(frozen=True)
class LearnerCredential:
    """A learner's credential: a token issued for the memory service.

    :param token: on the deployed service, a token exchanged from the learner's
        session (``ol_llm.memory.KeycloakTokenExchange``). A backend without
        authentication defines what it is, e.g. the in-memory backend's
        ``identify``.
    """

    token: str = field(repr=False)


@dataclass(frozen=True)
class ServiceCredential:
    """A client-credentials grant: the general writer's, or the platform admin's.

    :param tokens: where its tokens come from; ``None`` for a backend without
        authentication.
    """

    tokens: TokenSource | None


class NoteStore(Protocol):
    """One bank's notes, as one app sees them through one credential.

    Every app reads every app's notes; an app writes and deletes only its own.
    There is no update in place: ``put`` again with the same kind and subject
    replaces a note, when the new note's event is later.
    """

    async def put(self, note: NoteWrite) -> None:
        """Store this app's note, replacing one of the same kind and subject.

        A note whose event is not later than the stored one's is dropped, so a
        delayed retry cannot overwrite newer evidence.

        :raises MemoryFenced: while the learner's memory is being forgotten.
        :raises MemoryForbidden: if the credential may not write here.
        """
        ...

    async def get(
        self, kind: str, *, subject: str | None = None, app: str | None = None
    ) -> Note:
        """Return the note of ``kind`` and ``subject`` written by ``app``.

        :raises MemoryNotFound: if there is no such note.
        """
        ...

    async def search(
        self,
        query: str,
        *,
        kinds: Collection[str] | None = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> builtins.list[Note]:
        """Return up to ``limit`` notes of ``kinds`` most relevant to ``query``."""
        ...

    async def delete(self, kind: str, *, subject: str | None = None) -> None:
        """Delete this app's note. Deleting a missing note is not an error.

        Allowed while the learner's memory is being forgotten.
        """
        ...

    async def list(
        self, *, kinds: Collection[str] | None = None
    ) -> builtins.list[Note]:
        """Return every note of ``kinds`` in the bank, every app's; all with none."""
        ...


class ForgetStore(Protocol):
    """The platform's forget path. Only the platform admin client holds one."""

    async def forget(self, learner_id: str) -> int:
        """Delete everything stored for one learner, for every app, in one call.

        A write for the learner after this returns is refused for as long as the
        backend's fence lasts, so in-flight work cannot bring the memory back.
        Repeating a forget is safe.

        :param learner_id: the learner's platform user id (the Keycloak ``sub``).
        :returns: how many stored items were removed.
        :rtype: int
        """
        ...


class MemoryBackend(Protocol):
    """One app's client of a memory service.

    :param name: the name the backend is registered under, for traces.
    :param app: the app it writes as.
    :param capabilities: what it implements; see ``Capability``.
    """

    name: str
    app: str
    capabilities: frozenset[Capability]

    def learner(self, credential: LearnerCredential) -> NoteStore:
        """Return the credential's learner's notes."""
        ...

    def general(
        self, name: str, credential: LearnerCredential | ServiceCredential
    ) -> NoteStore:
        """Return the general memory ``name``.

        Any app credential reads it. Writes need the general grant, which only a
        ``ServiceCredential`` can carry; with a learner credential they raise
        ``MemoryForbidden``.
        """
        ...

    def admin(self, credential: ServiceCredential) -> ForgetStore:
        """Return the forget path, authorized by the platform admin's credential."""
        ...
