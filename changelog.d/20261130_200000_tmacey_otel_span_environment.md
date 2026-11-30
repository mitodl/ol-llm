### Fixed

- Every span ol-llm exports over OTLP carries `Settings.environment` as the `deployment.environment.name` resource attribute, so PydanticAI's `invoke_agent` and `chat` spans, and embedding and memory spans, can show the same environment in Opik as the call's trace. Opik reads it as a span's environment only from comet-ml/opik#9905, which is not in Opik 2.3.9; an Opik backend before it still shows those spans in no environment. An agent or embedder keeps the environment it was built under.
