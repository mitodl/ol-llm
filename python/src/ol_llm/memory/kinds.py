"""The registry of note kinds: what a note may be, and which apps may write it.

The registry is ``kinds.toml``, released with the library (spec §5.5). Every
``put`` is checked against it, and the Hindsight extension checks the same file
on the server, so a note's kind, source and course tag always come from a closed
set. Those values become tags and document ids, which the service does not
redact, so nothing in them may come from a learner.

``load_note_kinds().to_json()`` is the form the Hindsight extension reads.
"""

import json
import re
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError,
    field_validator,
    model_validator,
)

KINDS_RESOURCE = "memory/kinds.toml"

Source = Literal["stated", "observed", "inferred"]
"""Where a note comes from: the learner said it, an app saw it happen, or a model
concluded it from other notes or evidence."""

KindScope = Literal["learner", "general"]

_KIND_NAME = re.compile(r"[a-z][a-z0-9-]{0,62}")
_APP_NAME = re.compile(r"[a-z][a-z0-9-]{0,62}")

SUBJECT = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
"""The shape of a note subject. A kind either lists its subjects or, with
``open_subjects``, takes any subject of this shape."""

COURSE_ID = re.compile(r"course-v1:[A-Za-z0-9_.-]+\+[A-Za-z0-9_.-]+\+[A-Za-z0-9_.-]+")
"""The platform's course-key pattern, e.g. ``course-v1:MITx+6.00.1x+2T2026``."""


def check_kind_name(name: str) -> str:
    """Return ``name`` if it can name a note kind, e.g. ``stated-preference``.

    :param name: the kind's name.
    :returns: the name.
    :rtype: str
    :raises ValueError: if it is not a lowercase letter followed by lowercase
        letters, digits and ``-``, at most 63 characters.
    """
    if not _KIND_NAME.fullmatch(name):
        msg = f"kind names are lowercase letters, digits and -, not {name!r}"
        raise ValueError(msg)
    return name


def check_course(course: str) -> str:
    """Return ``course`` if it is a course key, e.g. ``course-v1:MITx+6.00x+1T2026``.

    :param course: the course key.
    :returns: the course key.
    :rtype: str
    :raises ValueError: if it does not match ``COURSE_ID``.
    """
    if not COURSE_ID.fullmatch(course):
        msg = (
            f"courses are course keys such as course-v1:ORG+COURSE+RUN, not {course!r}"
        )
        raise ValueError(msg)
    return course


class NoteKind(BaseModel):
    """One kind of note. The fields are described in ``kinds.toml``.

    :raises ValueError: on an unknown field, a malformed name or app, an unknown
        source or scope, or a limit or retention that is not positive.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    name: str
    meaning: str
    source: Source
    apps: tuple[str, ...]
    scope: KindScope
    course: bool
    max_chars: int
    model_check: bool
    subjects: tuple[str, ...] = ()
    open_subjects: bool = False
    retention_days: int | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        return check_kind_name(value)

    @field_validator("subjects", mode="before")
    @classmethod
    def _subjects(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, Sequence) or isinstance(value, str):
            msg = "subjects is a list of subjects"
            raise ValueError(msg)  # noqa: TRY004 - pydantic reports ValueError
        for subject in value:
            if not isinstance(subject, str) or not SUBJECT.fullmatch(subject):
                msg = (
                    f"subjects are lowercase letters, digits, _ and -, not {subject!r}"
                )
                raise ValueError(msg)
        return tuple(value)

    @model_validator(mode="after")
    def _one_subject_rule(self) -> "NoteKind":
        if self.open_subjects and self.subjects:
            msg = "a kind with open_subjects lists no subjects"
            raise ValueError(msg)
        return self

    def check_subject(self, subject: str | None) -> str | None:
        """Return ``subject`` if notes of this kind may have it.

        :param subject: the subject, or ``None`` for none.
        :returns: the subject.
        :rtype: str | None
        :raises ValueError: if the kind takes no subject, the subject is not one
            the kind lists, or, for a kind with open subjects, it is not a slug.
        """
        if subject is None:
            return None
        if self.open_subjects:
            if not SUBJECT.fullmatch(subject):
                msg = (
                    f"note subjects are lowercase letters, digits, _ and -, "
                    f"not {subject!r}"
                )
                raise ValueError(msg)
            return subject
        if not self.subjects:
            msg = f"{self.name!r} notes take no subject"
            raise ValueError(msg)
        if subject not in self.subjects:
            msg = (
                f"{subject!r} is not a subject of {self.name!r} notes; "
                f"those are {', '.join(self.subjects)}"
            )
            raise ValueError(msg)
        return subject

    @field_validator("apps", mode="before")
    @classmethod
    def _apps(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, Sequence) or isinstance(value, str):
            msg = "apps is a list of app names"
            raise ValueError(msg)  # noqa: TRY004 - pydantic reports ValueError
        for app in value:
            if not isinstance(app, str) or not _APP_NAME.fullmatch(app):
                msg = f"app names are lowercase letters, digits and -, not {app!r}"
                raise ValueError(msg)
        return tuple(value)

    @field_validator("max_chars", "retention_days")
    @classmethod
    def _positive(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            msg = f"must be positive, not {value}"
            raise ValueError(msg)
        return value


@dataclass(frozen=True)
class NoteKinds:
    """The registry: note kinds by name."""

    kinds: Mapping[str, NoteKind]

    @classmethod
    def from_toml(cls, text: str) -> "NoteKinds":
        """Parse a registry in the ``kinds.toml`` format.

        :param text: the TOML document.
        :returns: the registry.
        :rtype: NoteKinds
        :raises ValueError: on an invalid entry.
        """
        return cls.from_mapping(tomllib.loads(text)["kinds"])

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Mapping[str, Any]]) -> "NoteKinds":
        """Build a registry from entries by name, e.g. for a test's own kinds.

        :param raw: each kind's fields, by the kind's name.
        :returns: the registry.
        :rtype: NoteKinds
        :raises ValueError: on an invalid entry.
        """
        kinds = {}
        for name, fields in raw.items():
            try:
                kinds[name] = NoteKind.model_validate({**fields, "name": name})
            except ValidationError as exc:
                msg = f"Note kind {name!r}: {exc}"
                raise ValueError(msg) from exc
        return cls(kinds)

    def __iter__(self) -> Iterator[NoteKind]:
        """Iterate over the kinds, in the order the registry lists them."""
        return iter(self.kinds.values())

    def get(self, name: str) -> NoteKind | None:
        """Return the kind ``name``, or ``None`` when the registry does not list it.

        :param name: the kind's name.
        :returns: the kind, or ``None``.
        :rtype: NoteKind | None
        """
        return self.kinds.get(name)

    def writable(self, name: str, *, app: str, scope: KindScope) -> NoteKind:
        """Return the kind ``name`` if ``app`` may write it in ``scope``.

        :param name: the kind's name.
        :param app: the writing app.
        :param scope: where the note goes.
        :returns: the kind.
        :rtype: NoteKind
        :raises ValueError: if the registry does not list the kind, lists it for
            another scope, or does not list ``app`` as a writer of it.
        """
        if (kind := self.get(name)) is None:
            msg = f"{name!r} is not a registered note kind"
            raise ValueError(msg)
        if kind.scope != scope:
            msg = f"{name!r} notes belong in {kind.scope} memory, not {scope} memory"
            raise ValueError(msg)
        if app not in kind.apps:
            msg = f"{app!r} is not registered to write {name!r} notes"
            raise ValueError(msg)
        return kind

    def to_json(self) -> str:
        """Return the registry as JSON, for the Hindsight extension.

        :returns: ``{"kinds": {name: fields}}``.
        :rtype: str
        """
        return json.dumps(
            {
                "kinds": {
                    kind.name: kind.model_dump(mode="json", exclude={"name"})
                    for kind in self
                }
            },
            indent=2,
            sort_keys=True,
        )


@cache
def load_note_kinds() -> NoteKinds:
    """Return the registry released with this version of the library.

    :returns: the registry.
    :rtype: NoteKinds
    """
    text = files("ol_llm").joinpath(KINDS_RESOURCE).read_text(encoding="utf-8")
    return NoteKinds.from_toml(text)
