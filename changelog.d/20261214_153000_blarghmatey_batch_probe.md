### Added

- `process_batch` takes an optional `probe`, a row shaped like the real ones that the request is known to be accepted for. When the batch's row rejections (400, 413 or 422) read as rejections of the request, it calls the probe once after the last chunk. If that succeeds, `BatchReport.request_rejections` is empty, so a run whose only row is rejected for its input can record it as a row failure instead of retrying it every run. A probe that raises an `LLMError` leaves `request_rejections` as it was. (#142)
