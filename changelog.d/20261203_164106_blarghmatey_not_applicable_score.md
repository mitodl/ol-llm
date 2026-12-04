### Added

- A metric can say it does not apply to an item by returning
  `Score(name=..., value=0.0, not_applicable=True, reason=...)`, e.g. a retrieval metric
  for an answer that retrieved nothing. The threshold report leaves the item out of the
  mean and out of the unscored count, and counts it apart ("2 scored, 1 not applicable"),
  as does the gate's Markdown report. A metric that applied to no item misses its threshold
  ("applied to no item"), which fails a blocking gate and is reported by an advisory one;
  unlike a metric that failed on every item it applied to, it does not stop the gate from
  running. A score cannot be both failed and not applicable, and a not-applicable score
  needs a reason. `MetricOutcome.not_applicable` holds the count, and
  `MetricOutcome.applied_to_no_item` says whether it covers every item.
- On Opik, a not-applicable score is recorded as a feedback score named
  `<metric>.not_applicable`, valued 1.0 with the reason, instead of a value under the
  metric's name, so Opik's mean for the metric leaves the item out. `check_experiment`
  reads the marker back as not applicable, and a baseline's means leave it out. Any other
  score named with the `.not_applicable` suffix is refused when it is written.
