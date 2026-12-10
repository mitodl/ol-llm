### Fixed

- A run of an agent built with `settings=` now traces the environment of those settings on its root trace, as its model spans already did. Before, the root trace read the configured settings: with none configured, a traced run raised `ValueError: OL_LLM_ENVIRONMENT must be set`, and with a different environment configured, the trace and the spans under it showed different environments in Opik.
