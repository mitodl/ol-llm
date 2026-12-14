### Added

- `process_batch` takes an optional `probe`, a row the request is known to be accepted for. When the batch's row rejections (400, 413 or 422) read as rejections of the request, `process_batch` calls it once after the last chunk; if that succeeds, the rejections are the rows' own and `BatchReport.request_rejections` is empty, so a run whose only row is rejected for its input can record it as a row failure instead of retrying it every run. A probe that fails in any way leaves `request_rejections` as it was.
