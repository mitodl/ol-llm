### Added

- `anonymous_user_id(session_identifier)` returns the `user_id` for an anonymous user: `anon-` and the HMAC-SHA256 of the identifier under the platform-wide key in `OL_LLM_ANONYMOUS_ID_KEY` (`Settings.anonymous_id_key`), so every app derives anonymous ids the same way. It raises `ValueError` when the key is unset. learn-ai's `anonymize_ident` uses the same construction keyed on its `SECRET_KEY`, so ids change when it switches to this.
