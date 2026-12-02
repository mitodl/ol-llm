### Added

- `ChatTrace.trace` names the Opik trace a `traced_chat` turn is recorded in, as a
  `TraceRef` (trace id, project, and whether the turn recorded content) that a caller can
  store with the turn, and `ol_llm.tracing.log_feedback(trace, name, value, reason=...)`
  records a score on it, e.g. a learner's rating of the reply. The reason is dropped when
  the turn kept content out of its trace or the recording process keeps content out, and
  nothing is recorded when calls are not traced. A trace destination takes part by
  implementing `TraceDestination.trace_ref` and `log_feedback`.
