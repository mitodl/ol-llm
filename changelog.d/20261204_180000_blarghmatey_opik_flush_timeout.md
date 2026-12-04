### Fixed

- `ol_llm.tracing.flush(timeout_millis)` now bounds how long it waits for the Opik SDK to send what it buffered (call traces, feedback scores, experiments). Before, the Opik destination ignored the timeout and the SDK waited with none, so with Opik unreachable a Celery task that flushed after `log_feedback` held its worker for as long as the SDK kept retrying. The SDK counts whole seconds, so the wait rounds up to the next second. `flush` also returns `False` when the SDK did not send everything in time, where it returned `True` for the Opik destination regardless.
