### Added

- `anonymous_user_id(session_identifier)` returns the `user_id` for an anonymous user: `anon-` and the HMAC-SHA256 of the identifier under the platform-wide key, so every app derives anonymous ids the same way. The key is `Settings.anonymous_id_key`, read from `OL_LLM_ANONYMOUS_ID_KEY` when settings come from the environment; a host that builds its own `Settings` passes it. It raises `ValueError` when the key is unset. learn-ai's `anonymize_ident` uses the same construction keyed on its `SECRET_KEY`, so its anonymous ids change when it switches to this (#141).
