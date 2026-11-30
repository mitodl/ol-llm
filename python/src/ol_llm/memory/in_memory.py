"""A memory backend held in process, for tests and local development.

It enforces what the deployed service enforces, so code tested against it behaves
the same against Hindsight: one memory per learner shared by every app, writes
stamped with the writing app, a note never replaced by one with an older event,
general memory written only under a service credential, and a forget that fences
the learner's memory against later writes.

Search ranks by the words a note shares with the query. It is not semantic.

There is no authentication. The learner is ``identify(token)``, the token itself
by default, so a test hands the learner's id where a session token goes.
"""

import builtins
import dataclasses
import re
import threading
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import UTC, datetime

from ol_llm.memory.errors import MemoryFenced, MemoryForbidden, MemoryNotFound
from ol_llm.memory.interface import (
    ALL_CAPABILITIES,
    DEFAULT_SEARCH_LIMIT,
    Capability,
    ForgetStore,
    LearnerCredential,
    Note,
    NoteStore,
    NoteWrite,
    ServiceCredential,
    note_id,
)

DEFAULT_FENCE_SECONDS = 3600
"""How long a forgotten learner's memory refuses writes, as on the deployed service."""

_WORD = re.compile(r"\w+")


def _same(token: str) -> str:
    return token


@dataclass
class InMemoryStore:
    """The state every app's ``InMemoryBackend`` in a process shares.

    :param fence_seconds: how long a forget refuses writes for the learner.
    """

    fence_seconds: float = DEFAULT_FENCE_SECONDS
    _banks: dict[str, dict[str, Note]] = field(
        default_factory=dict, init=False, repr=False
    )
    _fences: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def clear(self) -> None:
        """Forget everything, fences included."""
        with self._lock:
            self._banks.clear()
            self._fences.clear()

    def write(self, bank: str, note: Note) -> None:
        """Store a note unless the bank is fenced or holds the note with a later event.

        The check and the write share one lock, as the service checks the event
        time in the write's transaction.

        :raises MemoryFenced: if the bank is fenced.
        """
        with self._lock:
            if time.monotonic() < self._fences.get(bank, 0.0):
                msg = "this learner's memory is being forgotten"
                raise MemoryFenced(msg, operation="put", status_code=409)
            notes = self._banks.setdefault(bank, {})
            stored = notes.get(note.id)
            if stored is not None and stored.event_time > note.event_time:
                return
            # Removed first, so a replaced note lists as the newest.
            notes.pop(note.id, None)
            notes[note.id] = note

    def remove(self, bank: str, stored_id: str) -> None:
        """Delete a note if it is there."""
        with self._lock:
            self._banks.get(bank, {}).pop(stored_id, None)

    def notes(self, bank: str) -> builtins.list[Note]:
        """Return copies of a bank's notes, oldest write first.

        Copies, so a caller changing a returned note's metadata does not change
        the stored note.
        """
        with self._lock:
            return [
                dataclasses.replace(note, metadata=dict(note.metadata))
                for note in self._banks.get(bank, {}).values()
            ]

    def forget(self, bank: str) -> int:
        """Delete a bank and fence it; return how many notes it held."""
        with self._lock:
            removed = len(self._banks.pop(bank, {}))
            self._fences[bank] = time.monotonic() + self.fence_seconds
        return removed


_default_store = InMemoryStore()


def default_store() -> InMemoryStore:
    """Return the store a configured in-memory backend uses, one per process.

    :returns: the store.
    :rtype: InMemoryStore
    """
    return _default_store


def _learner_bank(learner_id: str) -> str:
    return f"learner:{learner_id}"


def _of_kinds(
    notes: builtins.list[Note], kinds: Collection[str] | None
) -> builtins.list[Note]:
    return [note for note in notes if kinds is None or note.kind in kinds]


class _Notes:
    def __init__(
        self, store: InMemoryStore, *, app: str, bank: str, writable: bool
    ) -> None:
        self._store = store
        self._app = app
        self._bank = bank
        self._writable = writable

    def _check_write(self, operation: str) -> None:
        if not self._writable:
            msg = "writing general memory needs the general grant"
            raise MemoryForbidden(msg, operation=operation, status_code=403)

    async def put(self, note: NoteWrite) -> None:
        self._check_write("put")
        self._store.write(
            self._bank,
            Note(
                kind=note.kind,
                source=note.source,
                subject=note.subject,
                course=note.course,
                event_time=note.event_time,
                written_at=datetime.now(UTC),
                text=note.text,
                app=self._app,
                metadata=dict(note.metadata),
            ),
        )

    async def get(
        self, kind: str, *, subject: str | None = None, app: str | None = None
    ) -> Note:
        wanted = note_id(app or self._app, kind, subject)
        for note in self._store.notes(self._bank):
            if note.id == wanted:
                return note
        msg = f"no note {wanted!r}"
        raise MemoryNotFound(msg, operation="get", status_code=404)

    async def search(
        self,
        query: str,
        *,
        kinds: Collection[str] | None = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> builtins.list[Note]:
        words = set(_WORD.findall(query.lower()))
        scored = [
            dataclasses.replace(note, score=len(shared) / len(words))
            for note in _of_kinds(self._store.notes(self._bank), kinds)
            if (shared := words & set(_WORD.findall(note.text.lower())))
        ]
        scored.sort(key=lambda note: -(note.score or 0.0))
        return scored[:limit]

    async def delete(self, kind: str, *, subject: str | None = None) -> None:
        self._check_write("delete")
        self._store.remove(self._bank, note_id(self._app, kind, subject))

    async def list(
        self, *, kinds: Collection[str] | None = None
    ) -> builtins.list[Note]:
        return _of_kinds(self._store.notes(self._bank), kinds)


class _Admin:
    def __init__(self, store: InMemoryStore) -> None:
        self._store = store

    async def forget(self, learner_id: str) -> int:
        return self._store.forget(_learner_bank(learner_id))


class InMemoryBackend:
    """One app's view of an ``InMemoryStore``.

    :param app: the app it writes as.
    :param store: the shared state; the process's default store when omitted.
    :param identify: maps a learner credential's token to the learner id.
    :param capabilities: what it implements, to test a call site against a
        backend that lacks something.
    """

    name = "in-memory"

    def __init__(
        self,
        app: str,
        *,
        store: InMemoryStore | None = None,
        identify: Callable[[str], str] = _same,
        capabilities: frozenset[Capability] = ALL_CAPABILITIES,
    ) -> None:
        """Hold the store; nothing is connected."""
        self.app = app
        self.capabilities = capabilities
        self._store = store if store is not None else _default_store
        self._identify = identify

    def learner(self, credential: LearnerCredential) -> NoteStore:
        """Return the credential's learner's notes."""
        return _Notes(
            self._store,
            app=self.app,
            bank=_learner_bank(self._identify(credential.token)),
            writable=True,
        )

    def general(
        self, name: str, credential: LearnerCredential | ServiceCredential
    ) -> NoteStore:
        """Return a general memory; only a service credential writes it."""
        return _Notes(
            self._store,
            app=self.app,
            bank=f"general:{name}",
            writable=isinstance(credential, ServiceCredential),
        )

    def admin(self, credential: ServiceCredential) -> ForgetStore:  # noqa: ARG002
        """Return the forget path."""
        return _Admin(self._store)
