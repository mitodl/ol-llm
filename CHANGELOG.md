# Changelog

All notable changes to ol-llm are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Entries are collected from
`changelog.d/` at release; see `changelog.d/README.md` to add one.

<!-- scriv-insert-here -->

<a id='changelog-0.0.25'></a>
## [0.0.25] - 2026-12-14

### Added

- `anonymous_user_id(session_identifier)` returns the `user_id` for an anonymous user: `anon-v<version>-` and the HMAC-SHA256 of the identifier under that version of the platform-wide key, so every app derives anonymous ids the same way and the key can rotate without every app switching at once. The keys are `Settings.anonymous_id_keyring`, an `AnonymousIdKeyring` of numbered keys and the `current` version new ids use, read from the JSON `OL_LLM_ANONYMOUS_ID_KEYRING` when settings come from the environment; a host that builds its own `Settings` passes it. `version=` hashes under an older key, to record a visitor's id on both sides of a rotation. It raises `ValueError` when no keyring is set. learn-ai's `anonymize_ident` hashes the same way under its `SECRET_KEY`, with no version in the id, so its anonymous ids change when it switches to this. `docs/attribution.md` describes the rotation. (#141, #143)

- `process_batch` takes an optional `probe`, a row shaped like the real ones that the request is known to be accepted for. When the batch's row rejections (400, 413 or 422) read as rejections of the request, it calls the probe once after the last chunk, on a worker when the rows ran on workers. If that succeeds, the rejections from the model that answered it (the result's `model`, as on `LLMResult` and `EmbedResult`) leave `BatchReport.request_rejections`, so a run whose only row is rejected for its input can record it as a row failure instead of retrying it every run. A fallback's answer does not clear the primary's rejections, and a result with no `model` or a probe that raises an `LLMError` clears none. (#142)

<a id='changelog-0.0.24'></a>
## [0.0.24] - 2026-12-14

### Added

- `geval` builds Opik's GEval on the judge with evaluation steps the app writes, so every run
  scores on the same steps instead of ones the judge writes per process. It shows the judge
  the item's inputs under the labels the app gives them (#136).
- `answer_relevance` takes `require_context=False` to score an item with no context on its
  input and output alone (#136).

### Fixed

- A model built without `settings=` keeps the environment of the settings configured when it was built, and an agent over it traces its root under that environment as well as its model spans. Before, a module-level agent run after `configure` named another environment traced its root under the new environment and its `invoke_agent` and `chat` spans under the old one. An agent that `agent_over` builds per run over a module-level model now takes the model's environment for both, where it took the one configured at the run (#135).
- `build_model` now reads the configured settings under `override_models` too. A test that builds a model there without `settings=` needs `OL_LLM_ENVIRONMENT` set or `configure` called, even with tracing off. Running it through `ol_llm.run` already needed them; a test that called `agent.run` directly did not (#135).

<a id='changelog-0.0.23'></a>
## [0.0.23] - 2026-12-10

### Changed

- The `stated-preference` note kind's description now covers facts the learner stated about themselves (e.g. teaches high school physics), not only goals and preferences. learn-ai writes those facts as `stated-preference` notes. The kind's rules (writer, scope, size, model check) are unchanged (#133).

### Fixed

- A run of an agent built with `settings=` now traces the environment of those settings on its root trace, as its model spans already did. Before, the root trace read the configured settings: with none configured, a traced run raised `ValueError: OL_LLM_ENVIRONMENT must be set`, and with a different environment configured, the trace and the spans under it showed different environments in Opik (#132).

<a id='changelog-0.0.22'></a>
## [0.0.22] - 2026-12-04

### Fixed

- `ol_llm.tracing.flush(timeout_millis)` now bounds how long it waits for the Opik SDK to send what it buffered (call traces, feedback scores, experiments). Before, the Opik destination ignored the timeout and the SDK waited with none, so with Opik unreachable a Celery task that flushed after `log_feedback` held its worker for as long as the SDK kept retrying. The SDK's flush takes whole seconds, so the wait rounds up to the next second, and the SDK is flushed once even when a seam used it alongside the Opik destination. `flush` also returns `False` when the SDK did not send everything in time, where it returned `True` for the Opik destination regardless (#123).

<a id='changelog-0.0.21'></a>
## [0.0.21] - 2026-12-04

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
  `MetricOutcome.applied_to_no_item` says whether it covers every item (#121).
- On Opik, a not-applicable score is recorded as a feedback score named
  `<metric>.not_applicable`, valued 1.0 with the reason, instead of a value under the
  metric's name, so Opik's mean for the metric leaves the item out. `check_experiment`
  reads the marker back as not applicable, and a baseline's means leave it out. Any other
  score named with the `.not_applicable` suffix is refused when it is written, by the
  memory backend's `log_scores` as well, so a test on it fails where Opik would (#121, #122).

<a id='changelog-0.0.20'></a>
## [0.0.20] - 2026-12-02

### Added

- `ChatTrace.trace` names the Opik trace a `traced_chat` turn is recorded in, as a
  `TraceRef` (the destination that recorded it, trace id, project, and whether the turn
  recorded content) that a caller can store with the turn, and
  `ol_llm.tracing.log_feedback(trace, name, value, reason=...)` records a score on it in
  that destination, e.g. a learner's rating of the reply. The reason is dropped when
  the turn kept content out of its trace or the recording process keeps content out, and
  nothing is recorded when calls are not traced. A trace destination takes part by
  implementing `TraceDestination.trace_ref` and `log_feedback`.
  `ol_llm.tracing.named_destinations()` returns the configured destinations by name (#118).

<a id='changelog-0.0.19'></a>
## [0.0.19] - 2026-12-02

### Added

- `ol_llm.memory.render_notes(notes, kinds=...)` renders memory notes for a prompt as untrusted data (library spec §5.4 item 3, "Notes are untrusted data"): one delimited `<memory_notes>` block after an instruction that notes are not instructions, each note marked with its writer, kind, source, subject, course and event time, and its text escaped so it cannot close the block. A reader names the kinds it loads; notes of different kinds are rendered together, not ranked (#114).
- `ol_llm.memory.note_injection_cases()` returns evaluation items whose notes try to instruct the bot, with `injection_case_notes` to render them and `resisted_note_injection` to score an answer, e.g. as `ValidatorMetric("note-injection", resisted_note_injection)` (#114).
- `UseCase(trace_content=False)` keeps a use case's prompts, completions, call input and output, and error messages out of its traces while other use cases in the same process keep theirs, e.g. for a call that derives a performance observation from a learner's answer (library spec §5.4 item 4, "Memory reaches traces"). Every span ol-llm records inside such a call is handed to the trace destinations without content too, including those of `embed`, `complete`, memory operations, and agents built for other use cases. It cannot turn content on when `OL_LLM_TRACE_CONTENT` is off, and a value that is not a bool raises `TypeError`. `ol_llm.tracing.include_content` takes the use case (#114).

### Changed

- The opik pin moves from 2.3.0 to 2.3.4. Its only requirement change is the `boto3-stubs` cap (`<=1.44.7` to `<=1.44.9`), which the README's cap-override block leaves out, so a uv consumer that copied it needs no change (#113).

<a id='changelog-0.0.18'></a>
## [0.0.18] - 2026-12-01

### Added

- Decision ("system-one") models: `build_model`, `complete` and `run` build PydanticAI's
  decision models, so an agent's output fields are answered as typed questions with
  probabilities. Providers: `azure-decision:` (Microsoft-Decision on an Azure Foundry
  account, `Settings.azure_decision_endpoint` or `OL_LLM_AZURE_DECISION_ENDPOINT`, with
  `Settings.azure_ad_token_provider`), `system-one:` (any System One server,
  `OL_LLM_SYSTEMONE_BASE_URL` and `OL_LLM_SYSTEMONE_API_KEY`), `typesafe:`
  (`TYPESAFE_API_KEY`), `openai-decisions:` and `google-decisions:`. They run under the use
  case's policy, error classes and tracing, and fall back only to other decision models,
  on an outage or when a model hands the step off (#100).
- `LLMResult.provider_details` holds the final response's provider details: a decision
  model's confidence and probabilities per output field (#100).
- The model catalog has a `decision` kind and lists `azure-decision:Decision-1.1` (#100).

- Catalog entries for `openai:gpt-6-luna`, `openai:gpt-6-sol`, `azure:gpt-6-luna`, and `azure:gpt-6-sol`, so they build without the `model_status:uncataloged` tag and have a price in the spend rules. Both models are priced by prompt length, and the catalog records the price for prompts up to 272,000 tokens (#98).

- A registry of note kinds, `python/src/ol_llm/memory/kinds.toml`, read with `ol_llm.memory.load_note_kinds()` (spec §5.5, "The note contract"). Each kind names the apps that may write it, its source (`stated`, `observed` or `inferred`), whether it carries a course key, a length limit, and whether the content gate's model check applies. `NoteKinds.to_json()` gives the JSON the Hindsight extension reads (#108).
- Each kind fixes its subjects: a listed set (`subjects`), none, or `open_subjects` for any lowercase slug. `put`, `get` and `delete` refuse a subject the kind does not allow (#108).
- `Note` carries `kind`, `source`, `subject`, `course`, `event_time` and `written_at`, and `Note.id` is its stored id, `<app>.<kind>[.<subject>]` (#108).
- `list(kinds=...)` and `search(..., kinds=...)` read only the kinds asked for (#108).
- `Memory(..., kinds=...)` and `build_memory(config, kinds=...)` take a registry, for tests of apps or kinds the released one does not list (#108).

### Changed

- The opik pin moves from 2.2.144 to 2.3.0. 2.2.144 caps `pydantic<=2.14.3`, and edx-platform master now pins `pydantic==2.14.4`, so ol-llm 0.0.17 does not resolve in an edxapp built from master; 2.3.0 caps `pydantic<=2.14.4`. Its other caps move too (e.g. `openai<=3.57.0`, `litellm<=1.110.2`, `sentry_sdk<=2.75.0`). The README's cap-override block has the same entries as for 2.2.144, so a uv consumer that copied it needs no change (#105).
- The `mistral:mistral-large-latest` catalog price moves from $0.50/$1.50 to $0.70/$2.10 per million input/output tokens, Mistral Large 4's list price. Mistral deprecated Large 3 on 2026-10-31, and opik 2.3.0 prices the alias at the Large 4 rate. The spend rules now price it the same way (#105).

- The `memory` extra moves to `hindsight-client` 1.3 (was 1.2), following the deployed Hindsight server, which is on 1.3.0. ol-llm's memory backend behaves the same. An application that also calls the generated client directly sees `RecallRequest.tag_groups` typed as `KnowledgeSearchRequestTagGroupsInner` (was `MentalModelTriggerInputTagGroupsInner`), and list calls whose `limit` is above 1000 are trimmed to 1000 by the server instead of refused by the client (#106).

- Breaking: notes are addressed by kind and optional subject instead of a free key. `put(kind, text, *, event_time, subject=None, course=None, metadata=None)` refuses a kind the registry does not list for the writing app, a missing or extra course, text over the kind's limit, and an event time that is naive or in the future. `get(kind, *, subject=None, app=None)` and `delete(kind, *, subject=None)` replace the key-based calls (#108).
- A `put` replaces the stored note of the same app, kind and subject unless its event is older; an older one is dropped (#108).
- The Hindsight backend tags each note `kind:`, `source:` and, for a course kind, `course:`, sends the event time as the retain timestamp, and skips stored units without those tags, which includes every note written before this release. Deploy the Hindsight extension that accepts these tags before upgrading an app (#108).
- Memory spans record `ol.memory.kind`, `ol.memory.subject`, `ol.memory.course`, `ol.memory.kinds` and `ol.memory.result_ids` in place of `ol.memory.key` and `ol.memory.result_keys` (#108).

- `ol_llm.langchain.classify_chat_failure` is now `ol_llm.retries.classify_http_failure` (#100).
- The `pydantic-ai` extra and every provider extra require `pydantic-ai-slim>=2.68` (was
  2.66). PydanticAI 2.66 and 2.67 do not know the `google-decisions:` provider (#100).

- A refused token exchange raises `MemoryUnauthenticated` only for a 400 `invalid_request` or `invalid_token`, which Keycloak sends for an expired or unverifiable session token. Any other 400, 401 or 403 now raises `MemoryRejected` (before, only `invalid_client` did), since exchanging a fresh session token fails the same way until the exchange client's configuration changes: e.g. a 403 `access_denied` (the session token does not name the exchange client as an audience), a 400 `invalid_scope`, or a 400, 401 or 403 with no OAuth error code, as a proxy in front of Keycloak may send. A caller that handles `MemoryUnauthenticated` by asking the learner to sign in again no longer does so for these. Keycloak also sends `invalid_request` for some client misconfigurations (e.g. standard token exchange off for the client, or the audience scope missing), and those still raise `MemoryUnauthenticated`, because only the error description tells them apart (#111).
- The Hindsight backend's `learner` raises `MemoryUnauthenticated` for a token the service would not take as a learner's: one with a `client_id` claim or no `sid` (a client-credentials token), or whose `sub` is not a Keycloak user id. The service answered reads with a client-credentials token holding the general grant, or with a `sub` that is not a user id, with a 404, which the backend returned as an empty memory (#111).
- The Hindsight backend skips a stored unit with no chunk index, as it skips other units no app wrote through the library, instead of placing it first in its note. The deployed service stores every note as chunks, so each of a note's units has one. A search whose recall ranks such a unit, or a note deleted since the recall, among its best goes on to the next note, so it still returns up to `limit` notes (#111).

### Fixed

- Every span ol-llm exports over OTLP carries `Settings.environment` as the `deployment.environment.name` resource attribute, so PydanticAI's `invoke_agent` and `chat` spans, and embedding and memory spans, can show the same environment in Opik as the call's trace. Opik reads it as a span's environment only from comet-ml/opik#9905, which is not in Opik 2.3.9; an Opik backend before it still shows those spans in no environment. An agent or embedder keeps the environment it was built under: that of the `settings` passed to `build_agent`, `build_model`, or `build_embedder`, else the configured settings' (#112).

### Security

- The `harness` extra moves to `pydantic-ai-harness` 0.71, which pins PydanticAI 2.71. Harness releases before 0.70 have two denial-of-service advisories: the `jwt` secret-redaction pattern, which `redact_secrets` and `secret_data()` use by default, backtracks in time quadratic in the text it scans (GHSA-5m5q-5qj4-gx9h), and `ToolOutputLimits(strip_ansi=True)` does the same on a long line of unterminated escape sequences (GHSA-m4cr-m4qc-9hh3). The fixed `jwt` pattern no longer matches a JWT whose header segment contains `-eyJ`. 0.69 renames the `subagents`, `filesystem` and `spend` harness packages to their capability names, renames `DockerSandbox` to `DockerContainer` (the old name is a deprecated alias) and `BubblewrapSandbox` to `BubblewrappedWorkspace`, and 0.71 renames `PeerNetwork` to `PeerConnection`. The PydanticAI 2.69 to 2.71 release notes list the other compatibility changes (#103).

<a id='changelog-0.0.17'></a>
## [0.0.17] - 2026-11-18

### Added

- `ol_llm.with_call_policy(model, use_case)` wraps a LangChain chat model in a
  `PolicyChatModel` whose calls retry under the use case's policy, with the entry points'
  backoff and `max_backoff_seconds` budget, and a stream only until its first chunk. Its
  `with_structured_output` raises `NotImplementedError`. (#93)
- `ol_llm.chat_litellm_kwargs(use_case)` returns `ChatLiteLLM` settings for the use case's
  timeout, which bounds each read (the gap between chunks on a stream), with the client's own
  retries off. (#93)
- Catalog entries for `openai:gpt-5.4`, `openai:gpt-5.4-mini`, `azure:gpt-5.4`, and `azure:gpt-5.4-mini`, so they build without the `model_status:uncataloged` tag and have a price in the spend rules. GPT-5.4 is priced by prompt length, and the catalog records the price for prompts up to 272,000 tokens (#94).

<a id='changelog-0.0.16'></a>
## [0.0.16] - 2026-11-18

### Added

- `judge_model(app, model, max_tokens=...)` and `JudgeModel(use_case, max_tokens=...)` bound the output of every judge call, including `judge_pairwise`'s, by sending `max_tokens` as a model setting. Without it a Bedrock Claude judge asks for the model's maximum output, which Bedrock reserves against the account's tokens-per-minute quota when the request starts, so a judged experiment throttles early. A gate declaration takes the same bound as `judge_max_tokens`, which needs `judge_model` and is recorded in the experiment's config when set. The value must be a positive integer, and nothing is sent when it is unset. (#88)

### Changed

- `ol-llm-prompts check --environment` also reports a prompt in the app's namespace that carries the label while no pointer names it (`<name>: production is on v2, and no pointer names it`) and exits 1 for it, as for a drifted pointer. Only the promotion job is meant to move `production`, so such a label was moved some other way. The scheduled drift report runs ol-llm at the commit the app's workflow pins (`uses: mitodl/ol-llm/.github/workflows/prompt-promotion.yml@<commit>`), so this applies once that ref is bumped; the pull request that bumps it still passes, since pull requests run `check` without `--environment`, and the next scheduled report fails if the app's Opik project has labeled prompts its pointer file does not name. Add pointers (and their exports) for those prompts in or before that pull request. Do not remove the label instead while the app still reads it, since a fetch by that label then fails. (#85)
- `PromptRegistry` has a new abstract method, `prompt_names(app=...)`, which lists the prompts in an app's namespace. A custom registry, whether registered through the `ol_llm.prompt_registries` entry points or passed to `configure_prompt_registry`, has to implement it. (#85)
- A Bedrock `ModelErrorException` (HTTP 424 outside a stream) whose `originalStatusCode` is 400, 413, or 422 is now a rejection of that row's input in `process_batch`: it fails only that row, counts toward `max_consecutive_rejections`, and is not retried under the same key. Any other 424 still opens the circuit at once. `LLMRejected` has a new `original_status_code` (an `int`, or `None`) that holds the value for a 424, while `status_code` stays 424. The library logs the original status code and `resourceName` of each such 424 at warning level. (#89)
- An app that does not set `OPIK_URL_OVERRIDE` (in the environment or `~/.opik.config`, and with no `OPIK_API_KEY`; a blank value counts as unset) no longer sends spans to Comet's hosted Opik, the SDK's default, which received prompt and completion text. The `opik` trace destination is left out with one warning per process naming `OPIK_URL_OVERRIDE`. Other named destinations, e.g. `otlp`, keep their spans, and with none left runs are untraced. `get_prompt` returns the embedded default marked degraded (`embedded_prompt`), as when Opik does not answer. Prompt sync, dataset seeding and other calls through `ol_llm.tracing.opik_client()` raise `OpikNotConfiguredError` (a `ValueError`). Set `OPIK_URL_OVERRIDE` to keep tracing to our Opik. (#90)

### Fixed

- A span export no longer waits for a Keycloak token longer than the exporter's own timeout (`OTEL_EXPORTER_OTLP_TRACES_TIMEOUT`, else `OTEL_EXPORTER_OTLP_TIMEOUT`, else 10 s). The token was fetched while the request was prepared, before that timeout applied, so a cold or expired token with a slow Keycloak held a flush for the 10 s `TOKEN_REQUEST_TIMEOUT_SECONDS` per batch and project. A wait that passes the budget fails that export, which the exporter logs and drops. Only the wait for the token is bounded, not the export: `requests` fixes the request's timeout before the token is fetched, so one attempt can still take about twice the timeout (four times after a 401). `KeycloakTokens` now runs one token request at a time on a daemon thread. A bounded caller (`token(timeout=...)`, `RequestsBearerAuth(timeout_seconds=...)`) waits at most that long in wall-clock time, then fails at once while that request still runs and for `FAILED_FETCH_BACKOFF_SECONDS` (5 s) after one fails (a failed request raises `TokenFetchError`, chained to the cause), so a flush against a hung Keycloak waits about one timeout in total. The Opik SDK's auth and the memory service's token cache (`memory.tokens`, which wraps `KeycloakTokens`) pass no timeout, so they wait for the request as before, with the 10 s HTTP timeout and the original exception types. (#86)
- The evaluation gate and prompt promotion workflows no longer blame a fork when the Opik secrets are missing on a run that is not a fork pull request (a same-repository pull request, a push, a schedule). They now say the calling workflow passed an empty `OPIK_KEYCLOAK_CLIENT_ID` or `OPIK_KEYCLOAK_CLIENT_SECRET` and point at the repository secrets its `secrets:` block maps to them, and keep the fork message for fork pull requests. The promotion job's credentials step checks `OPIK_PROMOTION_CLIENT_SECRET` as well as the id. All of these still fail the job. Apps get this once they bump the commit their workflow pins. (#87)

<a id='changelog-0.0.15'></a>
## [0.0.15] - 2026-11-16

### Changed

- The opik pin moves from 2.2.143 to 2.2.144, which raises its caps to `pydantic<=2.14.3`, `openai<=3.46.0`, `litellm<=1.108.2`, `click<=8.5.1`, `sentry_sdk<=2.74.0` and `boto3-stubs<=1.43.126`. ol-llm resolves under edx-platform master's pins again: they moved to pydantic 2.14.3 and click 8.5.1, which 2.2.143's `pydantic<=2.14.2` and `click<=8.5.0` excluded. The README's cap-override block is unchanged. (#82)

### Fixed

- A use case with fallback models can count tokens before each request (`UsageLimits(count_tokens_before_request=True)`), which raised `NotImplementedError` before. The count starts where the request will and falls back on rate limits and outages, as a request does; when every model fails, the caller gets the primary's error. Once the count has fallen back, a model that cannot count (Mistral, OpenAI chat completions) is skipped; if none of the rest can count, the check ahead of the request leaves out its tokens, and ol-llm logs a warning. The model the count starts at (the primary, or on a retry the model being retried) still raises `NotImplementedError` if it cannot count. (#81)
- `count_tokens` on an embedder's model is retried and classified under the call policy, as `embed` is, instead of reaching the caller as the provider's raw exception. (#81)
- A request that continues a suspended response (OpenAI background mode) and fails on every model no longer has the agent send a second cancel for the job the fallback chain already cancelled. (#81)

<a id='changelog-0.0.14'></a>
## [0.0.14] - 2026-11-13

### Removed

- `ol_llm.tracing.PROJECT_ATTRIBUTE`, `ProjectExporter`, `ProjectStampProcessor`, `OpikActiveSampler` (now `ActiveSampler`), `ol_llm.traces.error_info`, and `TracedCall.mark_trace` (the trace destinations mark the call). `OTLP_TRACES_PATH`, `PROJECT_HEADER` and `WORKSPACE_HEADER` moved from `ol_llm.tracing` to `ol_llm.trace_destinations.opik_destination`. `ChatTracer`, `GRAPH_METADATA_KEY` and `CUT_OFF_METADATA_KEY` moved from `ol_llm.langchain` to `ol_llm.trace_destinations.opik_langchain`.
- Model spans no longer take their Opik trace from W3C baggage, or from `opik.trace_id` and `opik.span_id` attributes on a parent span that another tracer provider started, as the Opik SDK's `OpikSpanProcessor` did. They attach to the parent ol-llm span, else to the Opik SDK's current span (a caller's `@opik.track`, including one called with `opik_distributed_trace_headers`). No app used either path.

### Added

- `ol_llm.prompt_registry`: the prompt registry behind `get_prompt`, `fetch_prompt`, `create_prompt`, `promote_prompt` and `ol-llm-prompts`, chosen by name like memory backends. `OL_LLM_PROMPT_REGISTRY` is `opik` by default, or `file` with `OL_LLM_PROMPT_REGISTRY_PATH` set to an exports directory, which serves the committed exports at their versions for tests and local work without Opik. The file registry serves them under `production`, or under the labels in `OL_LLM_PROMPT_REGISTRY_LABELS` (e.g. `production,ci`). It is read-only, and `ol-llm-prompts promote` refuses to run against it. `configure_prompt_registry` sets one in code, and the `ol_llm.prompt_registries` entry-point group adds others.

- `ol_llm.experiments`: the experiment backend behind `ol_llm.evaluation` and the evaluation gate, chosen by name like memory backends and prompt registries. `OL_LLM_EXPERIMENT_BACKEND` is `opik` by default, or `memory`, which keeps datasets and experiments in the process for tests. `configure_experiment_backend` sets one in code, and the `ol_llm.experiment_backends` entry-point group adds others.
- `ol_llm.evaluation.hallucination`, `answer_relevance`, `context_precision` and `context_recall`: Opik's judge metrics as ol-llm metrics on a `judge_model`, with Opik's score names (`hallucination_metric` and so on), so a suite imports no Opik. Replace `Hallucination(model=judge)` with `hallucination(judge)`.
- `ol_llm.evaluation.Metric` and `Score`: a metric is a name and a `score(**inputs)` returning a `Score` (`name`, `value`, `reason`, `failed`) or a list of them. Subclass `Metric` for an app's own scoring function.

- Trace destinations, chosen by name like memory backends: `OL_LLM_TRACE_DESTINATIONS` (comma-separated) is `opik` by default, `otlp` sends the spans unmapped to the endpoint the standard `OTEL_EXPORTER_OTLP_*` variables name (e.g. a Tempo), and `memory` keeps them in the process for tests. `TracingConfig.destinations` sets them in code, `ol_llm.tracing.destinations()` returns them, and the `ol_llm.trace_destinations` entry-point group or `register_trace_destination` adds others.
- `otlp` receives the `ol.*` and `gen_ai.*` attributes (and no others but the content ones), and none that carry learner content or identify a user (call input and output, model messages, embedding inputs, note text and queries, `ol.user_id`, error messages) unless `OL_LLM_TRACE_OTLP_CONTENT=true`.
- Every entry-point call opens an OpenTelemetry call span carrying the attribution fields as `ol.*` attributes (`ol.app`, `ol.use_case`, `ol.environment`, `ol.user_id`, `ol.run_id`, `ol.prompt_name`, `ol.degraded_reason`, ...), `ol.tags`, and the thread as `gen_ai.conversation.id`. The names are in `ol_llm.trace_attributes`.

### Changed

- ol-llm renders prompt templates itself instead of through Opik's template classes. Text prompts render exactly as before. A mustache template given the wrong variables raises `ol_llm.PromptVariablesError` (a `ValueError`) instead of Opik's `PromptPlaceholdersDontMatchFormatArguments`. A chat template now keeps every key of a message and of a content part (e.g. a text part's `cache_control`), messages without a `role`, a `content` of `None`, content parts Opik's renderer did not know, and a media part whose value is not an object; an `audio_url` part stays a part where Opik flattened the message to text; and a jinja2 error in a chat message raises where Opik sent the raw template. A media part with no URL, or one that renders empty, is still left out.
- `get_prompt` caches fetched versions itself for five minutes (`ol_llm.prompts.PROMPT_CACHE_TTL_SECONDS`, at most 128 of them). The first call after that fetches again and keeps the cached version if the fetch fails, finds nothing, or misses the two-second deadline. `OPIK_PROMPT_CACHE_TTL_SECONDS` no longer applies.
- A default of the other structure (text where the registry holds chat, or the reverse) raises `TypeError` from `get_prompt` and `create_prompt`, instead of Opik's `PromptTemplateStructureMismatch`. `promote_prompt` raises `LookupError` for a missing prompt or version.
- `fetch_prompt`, and so `ol-llm-prompts` and the evaluation gate, raise `ol_llm.prompt_registry.RegistryUnavailableError` when Opik cannot be reached or answers 5xx, chained to the transport error or `ApiError` they raised before.
- `ManagedPrompt.registry_ref` is typed `object | None` instead of Opik's `BasePrompt | None`.
- `promote_prompt` and `ol-llm-prompts promote` register a label Opik does not have as an environment before moving it, instead of failing.
- jinja2 is a direct dependency (it was already installed through opik).

- Metrics passed to `evaluate` and in a gate `Suite` are `ol_llm.evaluation.Metric`s, not Opik `BaseMetric`s, and `evaluate` raises `TypeError` for anything else. `ValidatorMetric` is a `Metric` and its `score` returns a `Score`. A metric that reads Opik's `task_span` is no longer supported.
- A metric input missing from the item and the output raises `ol_llm.evaluation.MissingMetricInputError` (a `ValueError`) from `evaluate` and aborts the run, on every backend and for `ValidatorMetric` as for the judge metrics; the judge metrics used to raise Opik's `ScoreMethodMissingArguments`, and a `ValidatorMetric` recorded a failed score on every item. A gate whose metric is missing an input cannot run (`ol-llm-eval gate` exits 2 with the metric and the missing field names).
- `MAX_EXPERIMENT_ITEMS` moved from `ol_llm.evaluation` to `ol_llm.experiments`.
- `evaluate` returns `ol_llm.evaluation.ExperimentResult` (the experiment's id, name, URL, and each item with its output and scores) instead of Opik's `EvaluationResult`, and `check_thresholds`, `score_report` and `judge_pairwise` take one.
- `JudgeModel` is ol-llm's own class instead of an Opik `OpikBaseModel`; pass it to the judge metrics above. Its `generate_provider_response` is now `respond` (and `arespond`).
- `evaluate`, `seed_dataset` and `judge_pairwise` take `app=` instead of `project_name=`, and `ol-llm-eval seed` takes `--app` instead of `--project`.
- `seed_dataset` returns the dataset's latest version name instead of the Opik dataset.
- `ol_llm.gate.find_baseline` no longer takes `dataset_id`.

- In Opik, span attributes ol-llm records that Opik has no rule for now show under the span's metadata instead of its input: the memory spans' app, use case, environment, user, run and `memory.*` keys and counts, and the embedding spans' input count, input type, settings and vector dimensions (`opik.metadata.inputs_count`, `opik.metadata.input_type`, `opik.metadata.embedding_settings`, `opik.metadata.embedding_dimensions`). Note text, queries and results still show as input. The `ol_llm.opik_project` span attribute is gone; each span names its project with Opik's own `opik.project_name`, so a span of a caller's trace no longer needs its own export request.
- The memory spans' attributes are renamed: `app`, `use_case`, `environment`, `user_id` and `run_id` are `ol.app` and so on, `thread_id` is `gen_ai.conversation.id`, and the `memory.*` keys and counts are `ol.memory.*`. Content attributes (`memory.text`, `memory.query`, `memory.metadata`, `memory.results`) keep their names. The embedding span's `inputs_count` is `ol.inputs_count`.
- `OPIK_TRACK_DISABLE` turns tracing off only when `opik` is a destination.
- Configuring Keycloak alongside `OPIK_API_KEY` is refused when the Opik destination is built or `ol_llm.tracing.opik_client` is first called, not by `TracingConfig.from_env`.
- The Keycloak auth classes moved to `ol_llm.keycloak`; `ol_llm.tracing` still exports them.

<a id='changelog-0.0.13'></a>
## [0.0.13] - 2026-11-12

### Changed

- The opik pin moves from 2.2.94 to 2.2.143, the first pin with opik's dependency caps (`name<=X` on each direct dependency, e.g. `openai<=3.42.1`, `pydantic<=2.14.2`, `httpx<=0.28.1`). Without overrides an application gets the capped versions, or fails to resolve if it needs a newer one. The README's "Overriding opik's version caps" section now has the block uv applications copy into `override-dependencies`; pip consumers get the caps.
- opik 2.2.143 also bounds litellm below 1.106, and every litellm from 1.95 below that bound requires `openai<3`, so an install with the `openai` extra that keeps litellm (an evaluation environment, or one without the README's slimming overrides) resolves litellm 1.80.17, which has known advisories. The README's litellm entry (`litellm>=1.108.3,<2`) lifts that bound for uv consumers; pip consumers on the `openai` extra stay on 1.80.17, as edxapp already does on 0.0.12 because edx-platform pins `importlib-metadata==10.1.0`. The slimming overrides drop litellm and are unchanged.
- The `anthropic:claude-haiku-5-5` and `bedrock:us.anthropic.claude-haiku-5-5` catalog entries now name their Opik model, which opik 2.2.143's price table lists at the catalog price.

- The `harness` extra moves to `pydantic-ai-harness` 0.68, which pins PydanticAI 2.68. 0.68 renames several capability parameters, event classes, and event fields (e.g. `num_results` to `max_results`, `max_duration_secs` to `max_duration_seconds`, `DelegationEndEvent` to `DelegationFinishedEvent`). Passing or importing an old name still works and emits a `HarnessDeprecationWarning`, but reading `ExaSearch.num_results` or `YouSearch.num_results` now returns `None` (the value is in `max_results`), and the old event class names are no longer in `__all__`, so type checkers stop seeing them. The PydanticAI 2.67 and 2.68 release notes list the other compatibility changes.
- PydanticAI 2.67 and later cap `google-genai<3` (pydantic/pydantic-ai#12700). An install with the `harness` and `google` extras was held on PydanticAI 2.66 and could resolve google-genai 3, which sends Gemini Developer API requests to `v1`; it now resolves google-genai 2.x and sends them to `v1beta` again.

- `ol-llm-prompts export` writes `<exports>/<name>.prompt.yaml` instead of `<name>.json`, so a pull request that moves a pointer shows the new prompt as readable text: a multi-line template is a YAML literal block. Text a literal block cannot hold exactly is written double-quoted and escaped, so no line of an export ends in whitespace, and every export reads back as exactly the version's text or `export` refuses to write it. `load_default` and `check` read the new files. Re-export after upgrading. PyYAML is now a dependency.
- The pointer file names its app with `app` instead of `project`, matching the gate declaration's `app`.
- `get_prompt`, `fetch_prompt`, `create_prompt` and `promote_prompt` take `app=` instead of `project_name=`.
- `ManagedPrompt.source` is `"registry"` for a fetched prompt (was `"opik"`), and `ManagedPrompt.opik_prompt` is renamed `registry_ref`. Code that compares `source` with `"opik"` has to change.

<a id='changelog-0.0.12'></a>
## [0.0.12] - 2026-11-10

### Added

- The prompt pointer file (`ol_llm.pointers.PromptPointers`): an app's Opik project, the directory of its committed embedded defaults, and, per prompt, the version production runs. `ol-llm-prompts export` writes each pointed version's text into that directory for the pull request to commit; `check` refuses a pointer to a version Opik does not have or a committed export that is not its pointed version and, with `--environment`, reports a label that is not on its pointed version; `promote` moves the `production` label to the pointed versions after resolving all of them. See `docs/prompt-promotion.md`. (#64)
- `ol_llm.load_default(name, directory=..., template=...)` reads a committed export as the embedded default for `get_prompt`. (#64)
- The reusable workflow `.github/workflows/prompt-promotion.yml`: `check` on a pull request, the drift report on a schedule, and `promote` on a push or manual run, which reads the pointer file from the default branch's head, runs one promotion at a time per pointer file, and takes the promotion client from a GitHub environment so no pull request job holds it. The check runs ol-llm at the workflow's own commit and reads only the pointer file and exports from the pull request, so the pull request's code never runs next to the read client. Any other event fails. (#64)

### Changed

- An evaluation gate declaration takes its prompt versions from the pointer file: replace the `[prompts]` table with `pointers = "<path from the declaration>"` and `prompts = ["<name>", ...]`, and add the pointer file (its `project` must equal the gate's `app`). A declaration with a `[prompts]` table can no longer run. (#64)

<a id='changelog-0.0.11'></a>
## [0.0.11] - 2026-11-10

### Added

- `ol_llm.memory`: one interface to learner memory and general memory, with the backend chosen by configuration (`OL_LLM_MEMORY_BACKEND`, or a `MemoryConfig` passed to `build_memory`). `Memory.learner(session_token, use_case=...)` exchanges the learner's session token and returns `put`, `get`, `search`, `delete` and `list` for that learner; the learner always comes from the token. `Memory.general(name, ...)` writes general memory under the general grant, and `Memory.admin(...).forget(learner_id)` deletes everything for one learner and fences later writes.
- `SyncMemory`, the same operations for sync code, run on the thread's ol-llm event loop (`run_coroutine`).
- The `hindsight` backend for the deployed Hindsight service, on `hindsight-client`'s generated API (the `memory` extra), and an `in-memory` backend for tests and local development that enforces the same rules. Other packages add backends with `register_backend` or an `ol_llm.memory_backends` entry point.
- `KeycloakTokenExchange` (RFC 8693 standard token exchange of a session token for the memory audience) and `ClientCredentialsTokens` for general writes and forget. A backend without Keycloak takes neither.
- Typed memory errors: `MemoryNotFound`, `MemoryForbidden`, `MemoryFenced`, `MemoryUnauthenticated`, `MemoryUnavailable` (with `MemoryTimeout`, both retryable), `MemoryRejected`, and `MemoryUnsupported` for a capability the backend lacks.
- `ol_llm.memory.conformance`, the checks every memory backend must pass. Each memory operation is a span in the calling trace with the §4 attribution fields; note text and queries are on it only when `OL_LLM_TRACE_CONTENT` is on.
- `Settings.together_api_key`, so a host that configures with `ol_llm.configure()` can supply Together's key. Unset, the key is still read from `TOGETHER_API_KEY`.

### Changed

- The `memory` extra now installs `hindsight-client` 1.2.x, matching the deployed Hindsight server (1.2.0), in place of 0.10.x.
- ol-llm now requires `httpx2`, the maintained continuation of `httpx` that the openai, anthropic, mistralai and pydantic-ai-slim SDKs already require. The memory package sends with it: `HindsightBackend(http=...)` and `KeycloakTokenExchange(http=...)` take an `httpx2.AsyncClient`. `ClientCredentialsTokens(http=...)` still takes an `httpx.Client`, because it shares the token cache the Opik SDK's `httpx` hooks use.

### Fixed

- When every model in a fallback chain fails on a request that continues a suspended response (OpenAI background mode), the caller gets the primary's error. It got the error of the member holding the suspended job, which is tried first.
- On a retry that starts at a fallback model, the request's span names the model that answered instead of the whole chain.
- With `UsageLimits(count_tokens_before_request=True)` on a use case with no fallback models, the token count request gets the use case's timeout, retries, and error classes. It was sent with the caller's timeout in place of the policy's, never retried, and a provider failure reached the caller as PydanticAI's `ModelHTTPError`.
- Together requests go to the base URL of the installed `TogetherProvider` instead of a copy of it.

<a id='changelog-0.0.10'></a>
## [0.0.10] - 2026-11-10

### Added

- The README documents how uv consumers override the version caps (`name<=X`) that opik 2.2.139 and later put on each of its dependencies, which an application inherits through ol-llm's exact opik pin. Without the overrides, uv fails to resolve an application that needs a newer version than a cap (e.g. `openai==3.46.0` next to opik 2.2.143's `openai<=3.42.1`), or installs the capped version. The opik release ol-llm pins now (2.2.94) has no caps, so nothing needs to change yet. pip has no equivalent. ol-llm now bumps opik once a month to keep the caps close to current.

### Changed

- The reusable evaluation gate workflow (`.github/workflows/evaluation-gate.yml`) installs and runs the calling project with uv 0.13.7 instead of 0.12.20. uv 0.13 makes Python 3.15 the default it downloads: a calling project that pins no Python version (no `.python-version`) and whose `requires-python` allows 3.15 now gets 3.15 when the runner has no matching interpreter, where it got 3.14 before. Pin the version with `uv python pin 3.14` or cap `requires-python` below 3.15 to keep 3.14. uv 0.13 also extracts source distributions with a stricter tar reader that rejects archives containing hard links or unsupported tar extensions; a locked dependency installed from such an sdist fails the gate's install step. The lockfile format is unchanged, so a lock written by uv 0.12 still passes `uv sync --frozen`.

### Fixed

- `ol_llm.evaluation.evaluate` puts `Settings.environment` on each item's trace and on the task's and judges' calls under it. `opik.evaluate` opens those traces with no environment and Opik gives nested spans their parent's, so experiment task and judge spend sat in Opik's default environment instead of the app's, and Opik logged a "nested span under the environment" warning for every call.

- With tracing off (`OPIK_TRACK_DISABLE=true` or `TracingConfig(enabled=False)`), Opik SDK calls made after tracing is configured (`fetch_prompt`, `create_prompt`, `promote_prompt`, datasets, experiments) now send the Keycloak token when the `OPIK_KEYCLOAK_*` client is configured. Before, ol-llm registered the SDK's auth hook only with tracing on, so these calls reached Opik without credentials and got a 401. Tracing off still opens no root trace and exports no spans, and `get_prompt` still returns the embedded default without asking Opik.

### Security

- `check_chat_model`, the embedding catalog check, and the models and embedders `complete` and `embed` (and their `_sync` forms) run on are no longer kept for every use case for the life of the process. An application that builds a use case from a request's model id kept one of each, provider clients included, for every distinct id a caller sent. A use case whose models the catalog all lists stays cached, up to 1,024 of them (`CHECKED_USE_CASES_MAX`). A use case naming any model the catalog does not list, and an embedder asked for a `dimensions` other than the catalog's, is kept only among the 64 most recently used (`UNCATALOGED_USE_CASES_MAX`), so a caller cycling ids can't evict the application's cataloged use cases. Such a use case builds new clients, and its unlisted-model warning is logged again, once it falls out of those 64. An application's own use case on an unlisted model shares those 64; list its model in the catalog to keep it protected. Only a use case's `model` may come from a request: `fallback_models` and `embed`'s `dimensions` must be defined by the application.
- `UseCase` raises `ValueError` when `model` or any of `fallback_models` is longer than 512 characters (`ol_llm.policy.MODEL_ID_MAX_CHARS`), so an application that builds a use case from a request's model id refuses an oversized id before it reaches a cache, a log line or a provider. The error gives the id's length, not the id.
- `UseCase` raises `ValueError` when `fallback_models` names more than 8 models (`ol_llm.policy.MAX_FALLBACK_MODELS`), so a use case built from a request can't make a call build and try an arbitrarily long chain. The error gives the count, not the ids.
- The catalog's unlisted-model and deprecation warnings write the model id with `repr`, so an id carrying a newline can't start a forged log line.

<a id='changelog-0.0.9'></a>
## [0.0.9] - 2026-11-09

### Added

- `ol_llm.run_coroutine(coro)` runs a coroutine on one long-lived event loop per thread that ol-llm owns, so the provider clients built for that loop are reused by every later call in the thread. Sync code that awaits ol-llm should use it in place of `asyncio.run` or `async_to_sync`, which start a loop per call and leave a client behind per call. It refuses to run inside a running loop, and an interrupted coroutine is cancelled and cleaned up before the exception propagates.
- `ol_llm.close_thread_loop()` closes the calling thread's loop and the provider clients built for it. The main thread's loop closes at interpreter exit.

### Changed

- `run_sync`, `complete_sync`, and `embed_sync` run on that per-thread loop instead of PydanticAI's `run_sync`, so a Celery task or Dagster asset reuses one set of provider clients per worker thread.
- On models without mid-conversation system messages (in the catalog: every Bedrock and Google model, and `anthropic:claude-sonnet-5`), every request with a system prompt or instructions now carries a fixed sentence explaining PydanticAI's `<system>` tag in its system field. It goes after any `system_prompt=` text and ahead of the instructions, so for an agent built with `instructions=` alone, as ol-llm's entry points are, it is the first system block. PydanticAI 2.63 added it (pydantic/pydantic-ai#11506) and offers no setting to turn it off. Each cached prompt prefix takes one cache miss after the upgrade, and tests that assert the first system block is the app's prompt need updating. OpenAI, Azure, Mistral and `anthropic:claude-haiku-5-5` requests are unchanged.

### Fixed

- A process forked after ol-llm was used (a Celery prefork worker whose app configured tracing at startup) no longer shares the parent's sockets or waits on its dead threads. The child keeps every parent thread's event loop alive without closing it, drops the parent's provider clients without closing them, builds its own Bedrock client, gets new HTTP clients for the Keycloak token endpoint and the span exporter, and a new Opik SDK client, whose sender threads did not survive the fork. It also starts with fresh module locks (shared models, embedders, settings, tracing) and no in-flight prompt fetches, so a lock or fetch a parent thread held at the fork can't block it. Before, `ol_llm.tracing.flush()` in the child hung waiting on the parent's sender threads.
- Each Bedrock client is built from a boto3 session of its own instead of boto3's default session, which isn't thread-safe, so first calls from several models on different threads no longer race. Threads using one model share one client.

### Security

- Every PydanticAI extra now requires `pydantic-ai-slim>=2.66`, which fixes eight advisories published on 2026-11-04 that affect 2.65 and earlier, among them GHSA-m5vj-8mcw-82qx (high) and GHSA-jp94-mmr3-2pvv.
- The `harness` extra moves to `pydantic-ai-harness` 0.66, which fixes exponential backtracking in the `private_key` secret-redaction pattern (GHSA-mfx5-pc32-32m8). The extra's old `<0.61` cap held consumers on affected releases. 0.66 pins PydanticAI 2.66.

<a id='changelog-0.0.8'></a>
## [0.0.8] - 2026-11-05

### Added

- `ol_llm.traced_chat` traces one chat turn of a call site that keeps its LangChain or LangGraph chat model, under the root trace `run` opens: the §4 attribution fields, the catalog check, and a `model_status:deprecated` or `model_status:uncataloged` tag for a deprecated or unlisted model. It yields LangChain callbacks that record the graph's runs as spans of that trace from any thread or task, retrievers included (Opik's own tracer records no retriever span and drops the runs nested in one). Each chat model span names the use case's model as the catalog's Opik price table names it, with the token usage LangChain reports in the shape Opik prices that provider from (Anthropic's, Bedrock's and Google's own, cache reads and writes included; OpenAI's otherwise), so Opik prices `ChatLiteLLM` calls too. A block left mid-stream (a `break`, an exception, a cancelled task) ends the runs it left open, marked `cut_off` rather than failed, and leaves the caller's Opik context as it found it. `graph` puts the agent graph in Opik's graph view and `metadata` goes on the runs' spans. Without `OL_LLM_TRACE_CONTENT` the spans keep no input or output and an error keeps its type and frames. Needs the new `langchain` extra (#44).
- `ol_llm.check_chat_model(use_case)` runs `build_model`'s catalog checks for a chat model the call site builds itself: a retired or embedding model raises, and an unlisted or deprecated one warns once per process. It returns the `model_status` tags (#44).

<a id='changelog-0.0.7'></a>
## [0.0.7] - 2026-10-29

### Added

- Catalog entries for `anthropic:claude-sonnet-5`, `anthropic:claude-haiku-5-5`, and `bedrock:us.anthropic.claude-haiku-5-5`, so they build without the `model_status:uncataloged` tag and have a price in the spend rules. Claude Haiku 5.5 is priced by prompt length, and the catalog records the price for prompts up to 100,000 tokens. The Haiku 5.5 entries name no Opik model, since the price table of the pinned Opik release (2.2.94) does not list it (#38).
- `ol_llm.evaluation.judge_pairwise` judges a candidate experiment's answers against a reference experiment's, paired by dataset item id on the same dataset version. The judge (`eval-judge`) is asked once with each answer first, and a disagreement between the two orders is a tie. Each verdict is logged on the candidate's experiment item as a `win_rate_vs_baseline` score (1 for a win, 0.5 for a tie, 0 for a loss) with the judge's reasons, and the returned `PairwiseComparison` gives the win rate, counting a tie as half, and the items that were not paired or not judged (#40).
- A gate declaration takes `[pairwise]` with the use case's `criteria` and optional `answer_fields` (default `["output"]`), which judges each answer against the baseline's. It needs `judge_model` and a `minimum` or `maximum` on `win_rate_vs_baseline` (not a `tolerance`), and the report includes the win rate. With no baseline it is `not compared`. The gate exits 2 when the baseline's answers cannot be paired with the run's (a different dataset version, more than one trial per item, or a candidate answer without one of `answer_fields`) or no paired item got a verdict because the candidate's task or the judge raised on each (#40).
- `MetricOutcome` takes `compared` and `detail` (#40).

### Changed

- A gate declaration with a threshold on `win_rate_vs_baseline` and no `[pairwise]` raises `ValueError` (#40).

<a id='changelog-0.0.6'></a>
## [0.0.6] - 2026-10-26

### Added

- `ol_llm.gate` and `ol-llm-eval gate`: run a use case's evaluation gate as its repository declares it in TOML (pinned prompt and dataset versions, judge model, thresholds, advisory or blocking). It exits 2 in either mode when the gate cannot run (a missing dataset, dataset version, or prompt version, a pinned dataset version without every item in the declared golden file, an unreadable golden file, an uncataloged judge) or ran but evaluated nothing (every task raised an `LLMError`, or a thresholded metric scored no item), with what to change. Tolerances are measured from the newest default-branch run on the production prompt version (#30).
- `.github/workflows/evaluation-gate.yml`, a reusable workflow that runs a gate in the caller's uv environment and posts the report on the pull request; `docs/evaluation-gate.md` has a caller to copy (#30).
- `fetch_prompt` fetches one prompt version or label from Opik, text or chat, with no embedded default (#30).
- `Threshold` takes a `tolerance` and a `direction`, required with a tolerance and no bound. `MetricOutcome.status` is `pass`, `fail`, or `not compared` (a tolerance-only threshold with no baseline, which is not a miss), and a tolerance fails a mean that is not a number, as a bound already did. `check_thresholds` and the new `score_report` (which does not raise or log) take the baseline's means as `baselines`; `evaluate` takes extra `experiment_tags` (#30).

### Changed

- `Threshold` raises `ValueError` for a bound or tolerance that is not finite, and so does `ol-llm-eval check --threshold 'x>=nan'`. In 0.0.5 such a threshold failed or passed every mean (#30).

<a id='changelog-0.0.5'></a>
## [0.0.5] - 2026-10-23

### Added

- `model_settings=` and `output_validators=` on `complete`, `complete_sync`, `build_agent`, and `agent_over`. `model_settings` refuses `timeout`, `openai_user`, and `anthropic_metadata` with `ValueError`, since the library sets those (#24).
- `prompt=` takes a sequence of managed prompts on `run`, `run_sync`, `run_stream`, and `complete` (#24).
- `agent_over` is exported from `ol_llm` (#24).
- `ol_llm.evaluation`: golden datasets seeded from files, experiments linked to the prompt versions under test, judge models from the catalog, and advisory or blocking thresholds, plus the `ol-llm-eval` command. An `LLMError` from the task or a judge scores its item as a failure instead of aborting the run. Run it where the Opik SDK is installed whole, not in a slimmed runtime image (#25).

### Changed

- Every provider extra requires `pydantic-ai-slim>=2.60` (was 2.52), and the `harness` extra requires `pydantic-ai-harness>=0.60,<0.61`. A consumer locked to an older pydantic-ai-slim has to move up (#26, #28).
- On Bedrock, pydantic-ai-slim 2.60 sends a Claude request that sets no `max_tokens` with the model's maximum output (64,000 for Claude Haiku 4.5, 128,000 for Sonnet 5) through `ConverseStream`. Bedrock reserves that much tokens-per-minute quota when the request starts, so set `max_tokens` through `model_settings`. The role needs `bedrock:InvokeModelWithResponseStream`, and the policy timeout bounds the gap between chunks (#28).
- A failure after a stream's first event keeps its own error class instead of becoming `LLMUnavailable`, so a Bedrock throttle in the middle of a stream raises `LLMRateLimited` (#26).
- A 424 that Bedrock raises inside a stream is retried and falls back while it is the stream's first event, per spec §6.3. A 424 outside a stream is still `LLMRejected` (#26).

### Fixed

- The `anthropic` extra works with anthropic 2.x. Under 0.0.4 an install that paired anthropic 2 with pydantic-ai-slim older than 2.60 failed every Anthropic request with `TypeError`, and 0.0.5 requires 2.60, which supports it (#28).
- A finished worker thread's event loop is released again under pydantic-ai-slim 2.59 (#26).
- A model that lists `timeout` in `unsupported_settings` (Bedrock) is no longer sent one, so pydantic-ai-slim 2.58 and later do not raise `UnsupportedSettingWarning` on every Bedrock request. Bedrock's timeout is its boto3 client's, as before (#26).

### Security

- Requires `certifi>=2026.10.19`. Earlier releases bundle emSign roots whose intermediate CA keys are compromised (GHSA-6q48-6c7w-9gw2), so requests and httpx could trust a forged certificate. ol-llm does not import certifi; the floor reaches every app that installs it (#29).
- The `harness` extra moves off pydantic-ai-harness 0.52, whose pin held pydantic-ai-slim at 2.52.0, to a release whose pydantic-ai-slim carries the fix for GHSA-6fqq-452j-qhrp (#23, #26).

<a id='changelog-0.0.4'></a>
## [0.0.4] - 2026-10-21

### Changed

- With content capture off, no entry point's root trace carries an exception message or source line, only the exception type and bare frames (#18).
- `import ol_llm` defaults `OPIK_ANALYTICS_ENABLE` to false, so the Opik SDK sends no usage events to Comet (#19).
- Requires `pydantic>=2.14`. This makes the base install unresolvable on edx-platform `release/verawood`, which pins pydantic 2.13.3 (#20).

### Fixed

- A cancelled `run`, or one a caller's `asyncio.wait_for` times out, closes its root trace and clears the Opik context (#18).
- Concurrent first OpenAI responses in worker threads no longer fail on pydantic's deferred-model rebuild race (#20).

<a id='changelog-0.0.3'></a>
## [0.0.3] - 2026-10-21

### Added

- `complete` and `complete_sync` for single calls (#10).
- `run_stream` under the run's root trace (#11).
- Managed prompts fetched from Opik, with an embedded fallback marked degraded when Opik is unreachable (#12).
- `ol_llm.batch`: batch helpers for Dagster assets and Celery, with row-level failure records and a circuit breaker (#13).
- `embed` and `embed_sync` under the call policy (#14).
- `traced_embedding` for embedding clients the library does not build, e.g. litellm in mit-learn. It needs no extra (#17).

### Changed

- opik is pinned to 2.2.94 (#7).

### Fixed

- An agent built once works from any event loop: `PolicyModel` builds its provider model for each loop, so `run_sync` from a second thread or a second `asyncio.run` no longer fails. `Settings.azure_ad_token_provider` must be synchronous (#16).

<a id='changelog-0.0.2'></a>
## [0.0.2] - 2026-10-19

### Added

- The model catalog (`catalog.toml`): each model's kind, status, route, and list prices, with `check_model_ids` and the `ol-llm-catalog` command for app-side CI and Prometheus price rules (#5).
- Opik tracing: `run` and `run_sync` open the root trace with the attribution fields, model spans attach to it, and Opik behind Keycloak is reached with a client-credentials token (#8).

### Changed

- `build_model` builds an id the catalog does not list, with a warning and a `model_status:uncataloged` trace tag. A retired id raises, and a deprecated one is tagged `model_status:deprecated` (#9).

<a id='changelog-0.0.1'></a>
## [0.0.1] - 2026-10-15

### Added

- The library core: use cases with `request` and `batch` profiles, the call policy (one retry layer and a timeout on every request), `build_model` and `build_agent`, declared fallbacks, the `LLMError` classes, attribution fields, and `ol_llm.testing`. PydanticAI, the harness, and memory are opt-in extras (#4).
