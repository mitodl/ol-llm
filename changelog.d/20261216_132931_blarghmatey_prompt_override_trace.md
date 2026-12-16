### Added

- `ManagedPrompt.with_override()` marks a prompt that a call replaced with other text, e.g. a staff-only instructions field. Passed as `prompt=` (first, when there are several), it puts `prompt_override: true` in the trace metadata and the tag `prompt_override:true` on the trace, keeps `prompt_name` and `prompt_version` naming the replaced version, and leaves the trace unlinked from that version in Opik, so scoring rules and datasets can leave overridden traces out (lifecycle spec §3 item 7). A call that marks a prompt other than the first raises `ValueError`.
- `traced_chat` takes `prompt=`, as `run` does: each managed prompt's version is linked to the chat's trace and the first is named in its metadata.
