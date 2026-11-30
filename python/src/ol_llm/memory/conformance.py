"""The checks every memory backend must pass, through the ``Memory`` interface.

A backend's tests supply a ``ConformanceHarness`` and run each of ``CHECKS``, e.g.
as parametrized tests. Each check raises ``AssertionError`` on a failure. The
library runs them against the in-memory backend in its unit tests, and against a
live Hindsight in an opt-in integration test
(``python/tests/test_memory_hindsight.py``).

The checks write the kinds ``conformance_kinds`` returns, so the harness builds
each app's ``Memory`` with that registry, and a service that checks kinds itself
(the deployed Hindsight extension) must list them too.

The checks reach the service only through the interface, so they cover what a
call site can do. What the interface cannot express, such as a raw request that
writes under another app's document id or with a foreign kind, is the deployed
service's own suite's job (ol-infrastructure
``scripts/hindsight/test_isolation.py``).
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

from ol_llm.memory.errors import MemoryFenced, MemoryForbidden, MemoryNotFound
from ol_llm.memory.interface import Note
from ol_llm.memory.kinds import NoteKinds
from ol_llm.memory.service import LearnerMemory, Memory

USE_CASE = "memory-conformance"

PREFERENCE = "conformance-preference"
OBSERVATION = "conformance-observation"
FACT = "conformance-fact"
COURSE = "course-v1:OLx+CONF101+1T2026"

# Whole seconds, so a backend that stores coarser times still compares equal.
_NOW = datetime.now(UTC).replace(microsecond=0)
EARLIER = _NOW - timedelta(days=2)
LATER = _NOW - timedelta(days=1)


def conformance_kinds(apps: tuple[str, str], general_writer: str) -> NoteKinds:
    """Return the kinds the checks write.

    :param apps: the harness's two apps, which may write the learner kinds.
    :param general_writer: the app that may write the general kind.
    :returns: the registry.
    :rtype: NoteKinds
    """
    common = {"max_chars": 500, "model_check": False, "course": False}
    return NoteKinds.from_mapping(
        {
            PREFERENCE: {
                **common,
                "meaning": "A preference the learner stated.",
                "source": "stated",
                "apps": list(apps),
                "scope": "learner",
            },
            OBSERVATION: {
                **common,
                "meaning": "What an app saw in graded work.",
                "source": "observed",
                "apps": list(apps),
                "scope": "learner",
                "course": True,
                "open_subjects": True,
            },
            FACT: {
                **common,
                "meaning": "A fact that belongs to no learner.",
                "source": "observed",
                "apps": [general_writer],
                "scope": "general",
            },
        }
    )


@dataclass(frozen=True, kw_only=True)
class ConformanceLearner:
    """A learner with an empty memory.

    :param id: the learner's platform user id, which forget takes.
    :param session_tokens: by app, what that app's ``Memory.learner`` takes.
    """

    id: str
    session_tokens: Mapping[str, str]


class ConformanceHarness(Protocol):
    """What the checks need from the backend under test.

    :param apps: two app names. Each app's ``Memory`` shares one store.
    :param general_writer: the app whose ``Memory`` holds the general grant.
    :param search_attempts: how many times a search is tried before a check
        fails, for a backend that indexes after a write returns.
    :param search_wait_seconds: the wait between those tries.
    """

    apps: tuple[str, str]
    general_writer: str
    search_attempts: int
    search_wait_seconds: float

    def memory(self, app: str) -> Memory:
        """Return the app's client, built with ``conformance_kinds``.

        It has an admin client for forget.
        """
        ...

    async def new_learner(self) -> ConformanceLearner:
        """Return a learner nobody has written for."""
        ...

    def general_name(self) -> str:
        """Return the name of a general memory nobody has written."""
        ...


def _expect(condition: object, message: str) -> None:
    if not condition:
        raise AssertionError(message)


async def _raises(
    kind: type[Exception], call: Callable[[], Awaitable[object]], message: str
) -> None:
    try:
        await call()
    except kind:
        return
    raise AssertionError(message)


async def _learner(
    harness: ConformanceHarness, learner: ConformanceLearner, app: str
) -> LearnerMemory:
    return await harness.memory(app).learner(
        learner.session_tokens[app], use_case=USE_CASE
    )


def _ids(notes: list[Note]) -> set[str]:
    return {note.id for note in notes}


async def _prefer(notes: LearnerMemory, text: str, when: datetime = LATER) -> None:
    await notes.put(PREFERENCE, text, event_time=when)


async def _observe(
    notes: LearnerMemory, subject: str, text: str, when: datetime = LATER
) -> None:
    await notes.put(OBSERVATION, text, event_time=when, subject=subject, course=COURSE)


async def _search_until(
    harness: ConformanceHarness, notes: LearnerMemory, query: str, wanted: str
) -> list[Note]:
    found: list[Note] = []
    for attempt in range(harness.search_attempts):
        found = await notes.search(query, limit=5)
        if wanted in _ids(found):
            return found
        if attempt < harness.search_attempts - 1:
            await asyncio.sleep(harness.search_wait_seconds)
    return found


async def check_put_get_round_trip(harness: ConformanceHarness) -> None:
    """Check that a note comes back from get and list with every field it was put."""
    learner = await harness.new_learner()
    app = harness.apps[0]
    notes = await _learner(harness, learner, app)
    text = "Studies 30 minutes per weekday."
    before = datetime.now(UTC) - timedelta(minutes=5)
    await notes.put(PREFERENCE, text, event_time=EARLIER, metadata={"via": "chat"})
    note = await notes.get(PREFERENCE)
    _expect(
        (note.kind, note.source, note.subject, note.course, note.app, note.text)
        == (PREFERENCE, "stated", None, None, app, text),
        f"got {note}",
    )
    _expect(note.event_time == EARLIER, f"event_time is {note.event_time}")
    _expect(note.written_at >= before, f"written_at is {note.written_at}")
    _expect(note.metadata == {"via": "chat"}, f"metadata is {note.metadata}")
    _expect(_ids(await notes.list()) == {f"{app}.{PREFERENCE}"}, "list does not match")


async def check_course_and_subject_round_trip(harness: ConformanceHarness) -> None:
    """Check that a course-tagged note keeps its subject, course and source."""
    learner = await harness.new_learner()
    notes = await _learner(harness, learner, harness.apps[0])
    await _observe(notes, "recursion", "Misses base cases on recursion problems.")
    note = await notes.get(OBSERVATION, subject="recursion")
    _expect(
        (note.source, note.subject, note.course) == ("observed", "recursion", COURSE),
        f"got {note}",
    )


async def check_an_older_event_is_dropped(
    harness: ConformanceHarness,
) -> None:
    """Check that a later or equal event replaces a note, and an older one does not."""
    learner = await harness.new_learner()
    notes = await _learner(harness, learner, harness.apps[0])
    await _prefer(notes, "Studies on weekends.", EARLIER)
    await _prefer(notes, "Studies before work.", LATER)
    note = await notes.get(PREFERENCE)
    _expect(note.text == "Studies before work.", f"get returned {note.text!r}")
    await _prefer(notes, "A delayed retry from before.", EARLIER)
    note = await notes.get(PREFERENCE)
    _expect(note.text == "Studies before work.", "an older event replaced the note")
    await _prefer(notes, "Recomputed from the same evidence.", LATER)
    note = await notes.get(PREFERENCE)
    _expect(
        note.text == "Recomputed from the same evidence.",
        "an equal event time did not replace the note",
    )
    listed = [n for n in await notes.list() if n.kind == PREFERENCE]
    _expect(len(listed) == 1, f"list holds {len(listed)} notes for one kind")


async def check_subjects_accumulate(harness: ConformanceHarness) -> None:
    """Check that notes of one kind with different subjects are kept side by side."""
    learner = await harness.new_learner()
    app = harness.apps[0]
    notes = await _learner(harness, learner, app)
    await _observe(notes, "recursion", "Misses base cases on recursion problems.")
    await _observe(notes, "loops", "Writes loops correctly.")
    await _prefer(notes, "Wants examples in Python.")
    observed = await notes.list(kinds=[OBSERVATION])
    _expect(
        _ids(observed)
        == {f"{app}.{OBSERVATION}.recursion", f"{app}.{OBSERVATION}.loops"},
        f"list(kinds=...) returned {_ids(observed)}",
    )
    _expect(len(await notes.list()) == 3, "list without kinds missed notes")  # noqa: PLR2004


async def check_get_missing_is_not_found(harness: ConformanceHarness) -> None:
    """Check that get of a note nobody wrote raises, and a new memory is empty."""
    learner = await harness.new_learner()
    notes = await _learner(harness, learner, harness.apps[0])
    await _raises(
        MemoryNotFound, lambda: notes.get(PREFERENCE), "get found a missing note"
    )
    _expect(await notes.list() == [], "a new learner's memory is not empty")
    _expect(await notes.search("anything") == [], "a new learner's search found notes")


async def check_search_finds_the_note(harness: ConformanceHarness) -> None:
    """Check that search returns a relevant note, with a score, within its kinds."""
    learner = await harness.new_learner()
    app = harness.apps[0]
    notes = await _learner(harness, learner, app)
    await _prefer(notes, "The learner has 30 minutes per weekday.")
    await _observe(notes, "recursion", "The learner misses base cases in recursion.")
    wanted = f"{app}.{PREFERENCE}"
    found = await _search_until(
        harness, notes, "how much time does the learner have each weekday?", wanted
    )
    hits = [note for note in found if note.id == wanted]
    _expect(hits, f"search did not find the note: {found}")
    _expect(hits[0].score is not None, "a search result has no score")
    only = await notes.search("the learner", kinds=[OBSERVATION], limit=5)
    _expect(
        all(note.kind == OBSERVATION for note in only),
        f"search(kinds=...) returned other kinds: {_ids(only)}",
    )


async def check_delete(harness: ConformanceHarness) -> None:
    """Check that delete removes the note, and deleting it again is no error."""
    learner = await harness.new_learner()
    app = harness.apps[0]
    notes = await _learner(harness, learner, app)
    await _observe(notes, "recursion", "Misses base cases.")
    await _observe(notes, "loops", "Writes loops correctly.")
    await notes.delete(OBSERVATION, subject="recursion")
    await notes.delete(OBSERVATION, subject="recursion")
    await notes.delete(PREFERENCE)
    _expect(
        _ids(await notes.list()) == {f"{app}.{OBSERVATION}.loops"},
        "delete removed others",
    )


async def check_learner_isolation(harness: ConformanceHarness) -> None:
    """Check that one learner's notes are invisible to another's."""
    a, b = await harness.new_learner(), await harness.new_learner()
    app = harness.apps[0]
    a_notes = await _learner(harness, a, app)
    b_notes = await _learner(harness, b, app)
    await _prefer(a_notes, "Learner A studies 30 minutes per weekday.")
    await _observe(b_notes, "loops", "Learner B writes loops correctly.")
    _expect(
        _ids(await b_notes.list()) == {f"{app}.{OBSERVATION}.loops"},
        "B lists A's notes",
    )
    await _raises(MemoryNotFound, lambda: b_notes.get(PREFERENCE), "B read A's note")
    found = await b_notes.search("Learner A studies 30 minutes per weekday", limit=5)
    _expect(all(note.kind != PREFERENCE for note in found), "B's search found A's")
    await b_notes.delete(PREFERENCE)
    _expect(
        (await a_notes.get(PREFERENCE)).text.startswith("Learner A"),
        "B deleted A's note",
    )


async def check_every_app_reads_every_apps_notes(harness: ConformanceHarness) -> None:
    """Check that each app lists, gets and searches the other app's notes."""
    learner = await harness.new_learner()
    first, second = harness.apps
    first_notes = await _learner(harness, learner, first)
    second_notes = await _learner(harness, learner, second)
    await _prefer(first_notes, "The learner has 30 minutes per weekday.")
    await _observe(second_notes, "recursion", "The learner misses base cases.")
    expected = {f"{first}.{PREFERENCE}", f"{second}.{OBSERVATION}.recursion"}
    for notes in (first_notes, second_notes):
        _expect(_ids(await notes.list()) == expected, f"{notes.app} lists less")
    other = await second_notes.get(PREFERENCE, app=first)
    _expect(other.app == first, f"get returned {other}")
    found = await _search_until(
        harness, second_notes, "how much time each weekday?", f"{first}.{PREFERENCE}"
    )
    _expect(any(n.app == first for n in found), f"search missed {first}'s: {found}")


async def check_an_app_cannot_change_another_apps_note(
    harness: ConformanceHarness,
) -> None:
    """Check that an app's put and delete leave another app's note intact."""
    learner = await harness.new_learner()
    first, second = harness.apps
    first_notes = await _learner(harness, learner, first)
    second_notes = await _learner(harness, learner, second)
    await _prefer(first_notes, "Written by the first app.", EARLIER)
    await _prefer(second_notes, "Written by the second app.", LATER)
    await second_notes.delete(PREFERENCE)
    note = await first_notes.get(PREFERENCE)
    _expect(note.text == "Written by the first app.", f"it became {note.text!r}")
    _expect(
        _ids(await first_notes.list()) == {f"{first}.{PREFERENCE}"},
        "the second app's put or delete reached the first app's note",
    )


async def check_general_memory(harness: ConformanceHarness) -> None:
    """Check general memory: written under the grant, read with a learner token."""
    name = harness.general_name()
    writer_app = harness.general_writer
    reader_app = next(app for app in harness.apps if app != writer_app)
    writer = harness.memory(writer_app).general(name, use_case=USE_CASE)
    text = "The course runs every spring term."
    await writer.put(FACT, text, event_time=LATER)
    learner = await harness.new_learner()
    reader = (await _learner(harness, learner, reader_app)).general(name)
    _expect(
        f"{writer_app}.{FACT}" in _ids(await reader.list()),
        "a learner token cannot list general memory",
    )
    general_note = await reader.get(FACT, app=writer_app)
    _expect(general_note.text == text, f"got {general_note}")
    writer_reader = (await _learner(harness, learner, writer_app)).general(name)
    await _raises(
        MemoryForbidden,
        lambda: writer_reader.put(FACT, "Something a learner said.", event_time=LATER),
        "a learner token wrote general memory",
    )
    await writer.delete(FACT)
    _expect(
        f"{writer_app}.{FACT}" not in _ids(await writer.list()),
        "the general writer could not delete its note",
    )


async def check_forget_removes_everything_and_fences(
    harness: ConformanceHarness,
) -> None:
    """Check that forget removes every app's notes and refuses later writes."""
    a, b = await harness.new_learner(), await harness.new_learner()
    first, second = harness.apps
    await _prefer(await _learner(harness, a, first), "Studies on weekends.")
    await _observe(await _learner(harness, a, second), "loops", "Writes loops.")
    b_notes = await _learner(harness, b, first)
    await _prefer(b_notes, "Learner B studies before work.")
    admin = harness.memory(first).admin(use_case=USE_CASE)
    removed = await admin.forget(a.id)
    _expect(removed > 0, f"forget removed {removed} items")
    for app in harness.apps:
        notes = await _learner(harness, a, app)
        _expect(await notes.list() == [], f"{app} still lists notes after forget")
    late = await _learner(harness, a, first)
    await _raises(
        MemoryFenced,
        lambda: _prefer(late, "A late write.", _NOW),
        "a write after forget was accepted",
    )
    _expect(_ids(await b_notes.list()) == {f"{first}.{PREFERENCE}"}, "forget reached B")
    await admin.forget(a.id)


Check = Callable[[ConformanceHarness], Awaitable[None]]

CHECKS: tuple[Check, ...] = (
    check_put_get_round_trip,
    check_course_and_subject_round_trip,
    check_an_older_event_is_dropped,
    check_subjects_accumulate,
    check_get_missing_is_not_found,
    check_search_finds_the_note,
    check_delete,
    check_learner_isolation,
    check_every_app_reads_every_apps_notes,
    check_an_app_cannot_change_another_apps_note,
    check_general_memory,
    check_forget_removes_everything_and_fences,
)
