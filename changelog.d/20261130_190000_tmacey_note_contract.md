### Added

- A registry of note kinds, `python/src/ol_llm/memory/kinds.toml`, read with `ol_llm.memory.load_note_kinds()` (spec §5.5, "The note contract"). Each kind names the apps that may write it, its source (`stated`, `observed` or `inferred`), whether it carries a course key, a length limit, and whether the content gate's model check applies. `NoteKinds.to_json()` gives the JSON the Hindsight extension reads.
- Each kind fixes its subjects: a listed set (`subjects`), none, or `open_subjects` for any lowercase slug. `put`, `get` and `delete` refuse a subject the kind does not allow.
- `Note` carries `kind`, `source`, `subject`, `course`, `event_time` and `written_at`, and `Note.id` is its stored id, `<app>.<kind>[.<subject>]`.
- `list(kinds=...)` and `search(..., kinds=...)` read only the kinds asked for.
- `Memory(..., kinds=...)` and `build_memory(config, kinds=...)` take a registry, for tests of apps or kinds the released one does not list.

### Changed

- Breaking: notes are addressed by kind and optional subject instead of a free key. `put(kind, text, *, event_time, subject=None, course=None, metadata=None)` refuses a kind the registry does not list for the writing app, a missing or extra course, text over the kind's limit, and an event time that is naive or in the future. `get(kind, *, subject=None, app=None)` and `delete(kind, *, subject=None)` replace the key-based calls.
- A `put` replaces the stored note of the same app, kind and subject unless its event is older; an older one is dropped.
- The Hindsight backend tags each note `kind:`, `source:` and, for a course kind, `course:`, sends the event time as the retain timestamp, and skips stored units without those tags, which includes every note written before this release. Deploy the Hindsight extension that accepts these tags before upgrading an app.
- Memory spans record `ol.memory.kind`, `ol.memory.subject`, `ol.memory.course`, `ol.memory.kinds` and `ol.memory.result_ids` in place of `ol.memory.key` and `ol.memory.result_keys`.
