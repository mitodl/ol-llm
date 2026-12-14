### Added

- `geval` builds Opik's GEval on the judge with evaluation steps the app writes, so every run
  scores on the same steps instead of ones the judge writes per process. It shows the judge
  the item's inputs under the labels the app gives them.
- `answer_relevance` takes `require_context=False` to score an item with no context on its
  input and output alone.
