# Attribution schema

The fields every LLM call carries, so cost, quality, and traffic join across Opik traces,
gateway logs, and metrics. Decided 2026-10-01; the reasoning is in
[`shared-llm-library-spec.md`](https://github.com/mitodl/ol-infrastructure/blob/main/docs/plans/shared-llm-library-spec.md)
§4. The library applies the fields; call sites supply the values.

| Field | When | Source | On the call span | On the Opik trace | Elsewhere |
| --- | --- | --- | --- | --- | --- |
| `app` | always | the use case | `ol.app`, tag `app:<app>` in `ol.tags` | project name, tag `app:<app>`, metadata | gateway consumer |
| `use_case` | always | the use case | `ol.use_case`, the span's name | tag `use_case:<name>`, metadata | `X-OL-LLM-Use-Case` header on gateway requests |
| `environment` | always | deployment configuration | `ol.environment` | native environment field, tag `env:<environment>`, metadata | |
| `model`, `provider` | always | the model that answered | `gen_ai.request.model`, `gen_ai.provider.name` on the model spans | the same, on spans | |
| `prompt_name`, `prompt_version` | a managed prompt is used | the prompt helper | `ol.prompt_name`, `ol.prompt_version` | the native prompt link, plus metadata | |
| `user_id` | request-time with a user | the call | `ol.user_id` | metadata | OpenAI `user`, Anthropic `metadata.user_id` |
| `thread_id` | conversations | the call | `gen_ai.conversation.id` | native thread field | |
| `run_id` | batch | the call | `ol.run_id` | metadata | |
| `model_status` | a model in the use case's chain is deprecated or not in the catalog | the model catalog | tag in `ol.tags` | tag `model_status:deprecated` or `model_status:uncataloged` | |
| `degraded` | when true | the library, or the call site for partial output | `ol.degraded`, `ol.degraded_reason` | `degraded`, `degraded_reason` metadata | |

The call span's attributes are what every trace destination gets
(`ol_llm.trace_attributes` names them); the Opik column is what the Opik destination makes
of them.

Tags carry only `app`, `use_case`, `environment`, and `model_status`. User, thread, and run
identifiers go in metadata and never in tags or metric labels.

`user_id` is pseudonymous and stable: the platform's global user id for a signed-in user, and
for an anonymous one `anon-v<version>-` followed by an HMAC-SHA256 of the session identifier
under that version of the platform-wide key. Emails, usernames, and raw session keys never
leave the application.

`anonymous_user_id(session_identifier)` builds the anonymous id from the settings'
`anonymous_id_keyring` and raises `ValueError` when it is unset. Settings read from the
environment take it from `OL_LLM_ANONYMOUS_ID_KEYRING`, a JSON object such as
`{"current": "1", "keys": {"1": "..."}}`; a host that builds its own `Settings` for `configure`
passes an `AnonymousIdKeyring` itself. Each environment's keyring goes in that environment's
Vault at `secret-global/llm_anonymous_id`, with the same two fields, and the app's stack in
ol-infrastructure delivers it as `OL_LLM_ANONYMOUS_ID_KEYRING` (learn-ai first).

### Rotating the key

New ids are hashed under `current`, and each names its version, so a rotation does not need
every app to switch at once. Versions are whole numbers from 1 to 999999, and in the sops file
both `current` and each key are quoted strings (`current: "2"`): an unquoted number fails every
app at startup.

1. Add the new key under the next version, leaving `current` alone. Ids don't change, though an
   app whose secret sync restarts its pods on a change (learn-ai's does) restarts.
2. Once every app has the new keyring, move `current` to the new version. Each app picks it up
   on its next refresh and restart (up to about an hour for a Vault static secret), so apps
   switch at different times within that hour.
3. Once nothing passes the old version any more, remove its key. `anonymous_user_id` then
   raises `ValueError` for that version, and removing the key `current` still names fails every
   app at startup.

Every anonymous visitor's id changes at step 2, wherever the id goes (Opik, PostHog, the LLM
proxy). An app that wants a visitor's history to join across the switch can also record the
id under the old version, `anonymous_user_id(identifier, version="1")`, until step 3. While
apps pick up step 2, two apps can mint ids under different versions for the same identifier;
the version in the id shows which. HMAC is one way, so a leaked key lets its holder compute the
id for a session identifier they already have, not recover one from an id. Rotate after a leak,
not on a schedule, and finish with step 3.

The shared key lets the same identifier hash to the same id in every app. It is not enough for
anonymous activity to join across apps: each app hashes its own session key, and two apps'
session keys for one visitor are unrelated. Ids join only once the apps hash an identifier
they share, which none does yet.

## Configuration

`environment` comes from `OL_LLM_ENVIRONMENT`, or from a `Settings` object the host passes to
`configure` at startup (Django settings, a Dagster resource). Gateway routes are configured
the same way, per API shape:

| Variable | Meaning |
| --- | --- |
| `OL_LLM_ENVIRONMENT` | required; e.g. `ci`, `qa`, `production` |
| `OL_LLM_ANONYMOUS_ID_KEYRING` | the platform-wide versioned keys for anonymous user ids, as JSON `{"current": "1", "keys": {"1": "..."}}`; required by `anonymous_user_id` |
| `OL_LLM_GATEWAY_OPENAI_BASE_URL`, `OL_LLM_GATEWAY_OPENAI_API_KEY` | send `openai`, `openai-chat`, and `openai-responses` models through this OpenAI-format route |
| `OL_LLM_GATEWAY_ANTHROPIC_BASE_URL`, `OL_LLM_GATEWAY_ANTHROPIC_API_KEY` | send `anthropic` models through this Anthropic-format route |

A family with no route is called directly with the provider SDK's own credentials. The gateway
is optional in phase one, and which routes exist is the gateway PoCs' to decide. The model
catalog records whether each model it lists is reached through a gateway route, but the
routing itself comes from these settings.
