# ol-llm

The library every LLM call site at MIT Open Learning goes through. It owns the Opik
integration (tracing, prompt management, evaluation), a single timeout and retry policy, and
the attribution fields that let cost, quality, and traffic join across applications.

Importing `ol_llm` sets `OPIK_SENTRY_ENABLE=false` before anything imports the Opik SDK, which
otherwise replaces the host application's Sentry client with its own, so import it first. It
also sets `OPIK_ANALYTICS_ENABLE=false`, which stops the SDK reporting which of its features
get used to Comet. Either one set explicitly in the environment is left alone.

The design is in [mitodl/ol-infrastructure `docs/plans/shared-llm-library-spec.md`](https://github.com/mitodl/ol-infrastructure/blob/main/docs/plans/shared-llm-library-spec.md).
The rules the code follows are in [`docs/`](https://github.com/mitodl/ol-llm/tree/main/docs):
the [error contract](https://github.com/mitodl/ol-llm/blob/main/docs/error-contract.md) and the
[attribution schema](https://github.com/mitodl/ol-llm/blob/main/docs/attribution.md).

## Usage

Declare each call site once, as a module-level constant, and build its agent from it:

```python
from pydantic import BaseModel

import ol_llm

SUMMARY = ol_llm.UseCase(
    app="mit-learn",
    name="content-summary",
    profile="batch",
    model="openai:gpt-4o-mini",
    fallback_models=("bedrock:global.anthropic.claude-haiku-4-5-20251001-v1:0",),
)


class Summary(BaseModel):
    text: str


summarizer = ol_llm.build_agent(SUMMARY, output_type=Summary, instructions="Summarize.")
```

The agent's model has a timeout on every request, retries rate limits and outages and
nothing else, falls back once the primary has spent its retries, and raises `LLMError`
subclasses (`LLMRateLimited`, `LLMUnavailable`, `LLMRejected`, ...) with the provider's
exception as the cause. Build agents once, not per request: each build creates new provider
clients. An agent built once can run on any thread or event loop; its model keeps one set of
provider clients per event loop. The `*_sync` entry points run on one long-lived event loop per
thread that ol-llm owns, so a thread builds its clients once and reuses them on every call. Sync
code that awaits ol-llm itself uses `ol_llm.run_coroutine(coro)` for the same reason, not
`asyncio.run` or `async_to_sync`: those start a loop per call, and the clients built for a loop
ol-llm does not own are dropped, not closed, once it has closed. `ol_llm.close_thread_loop()` closes
the calling thread's loop and its clients, for a worker thread about to finish; the main
thread's closes at exit. A forked child (a Celery prefork worker) sets the parent's loops and
clients aside without closing them and builds its own, and gets new tracing clients too. A call site that needs a new agent per run (per-run
instructions, output schema, or validators) builds the model once with `ol_llm.build_model` and
each agent over it with `ol_llm.agent_over(model, ...)`, which takes the agent arguments
`build_agent` does (`settings` belongs to `build_model`). Agents over one model share its
provider clients.

Set `OL_LLM_ENVIRONMENT`, or call `ol_llm.configure(ol_llm.Settings(environment=...))` at
startup. Provider credentials are each SDK's own (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, the AWS
and Google default credential chains, and so on), except that a host configuring in code can
pass Together's key as `Settings(together_api_key=...)`. Operators can change a use case's limits
without a release, e.g. `OL_LLM_CONTENT_SUMMARY_TIMEOUT_SECONDS=120`.

Call sites not built on PydanticAI (LangGraph, a plain SDK) apply the same numbers with
`ol_llm.resolve_policy(use_case)`, which needs no extra. Their chat calls are traced with
`ol_llm.traced_chat` (see Chat calls on LangChain) and their embedding requests with
`ol_llm.traced_embedding` (see Embeddings).

Run the agent with `ol_llm.run`, or `ol_llm.run_sync` in a Celery task or Dagster asset:

```python
result = ol_llm.run_sync(
    summarizer,
    text,
    attribution=ol_llm.Attribution(user_id=user.global_id, run_id=task_id),
)
result.output  # a Summary
result.degraded  # True when a fallback model answered
```

Each run is one Opik trace in the app's project, tagged with the use case and environment,
with the model calls, token usage, and cost inside it. Model failures raise `LLMError`
subclasses, and invalid output after its retries raises `LLMInvalidOutput`.

A run inside the application's own `@opik.track` function becomes a span of that function's
trace, in that function's project: Opik files a span under its trace's project, and the model
spans follow. The use case's tags go on the outer trace so tag filters still find it; the
attribution metadata stays on the run's span.

A single model call needs no agent. `ol_llm.complete` (or `ol_llm.complete_sync`) takes the use
case and the prompt, or the conversation so far as a list of PydanticAI messages ending in the
request to send:

```python
from pydantic_ai import ToolOutput

# Plain text.
result = await ol_llm.complete(SUMMARY, text, instructions="Summarize in one sentence.")
result.output  # a str

# Structured output, validated into the schema and retried on the same model when invalid.
result = ol_llm.complete_sync(
    SUMMARY, text, output_type=Summary, instructions="Summarize."
)
result.output  # a Summary


# A tool call: the model gets one tool and no text output (see below for forcing it).
class Rubric(BaseModel):
    score: int
    rationale: str


result = ol_llm.complete_sync(
    GRADING,
    submission,
    output_type=ToolOutput(
        Rubric, name="record_grade", description="Record the grade."
    ),
    attribution=ol_llm.Attribution(user_id=user.global_id),
)
result.output  # a Rubric
```

`model_settings` apply to every request, e.g. `max_tokens`. The timeout and the provider user id
fields are the library's, and setting them raises `ValueError`. PydanticAI leaves a
`ToolOutput`'s tool unforced on a request that would think, since forcing a tool turns thinking
off (Claude models that think by default); naming the tool in `tool_choice` forces it. PydanticAI
raises `UserError` for a forced `tool_choice` where the model cannot take one: with extended
thinking turned on, and on the models whose profile rejects forcing (Claude Opus 5.5, Sonnet
5.5, and the 5.1 generation in PydanticAI 2.52).

Set `max_tokens` on a Bedrock Claude model, through `model_settings` here or on the agent.
Without it PydanticAI sends the model's maximum output as `maxTokens` (64,000 for Claude Haiku
4.5, 128,000 for Sonnet 5), and Bedrock takes that much of the account's tokens-per-minute
quota when each request starts, settling to the real usage only as the request runs
([token burndown](https://docs.aws.amazon.com/bedrock/latest/userguide/quotas-token-burndown.html)),
so concurrent requests are throttled long before their real usage reaches the quota.
PydanticAI also sends such a request through `ConverseStream`, so the role needs
`bedrock:InvokeModelWithResponseStream` (without it the call is an `LLMRejected` 403 and does
not fall back), and the policy timeout bounds the gap between chunks rather than the whole
request.

`output_validators` run on the output once it matches the type, and one that raises PydanticAI's
`ModelRetry` sends the output back to the model with its message, within the use case's
`output_retries`:

```python
from pydantic_ai import ModelRetry


def score_in_range(rubric: Rubric) -> Rubric:
    if not 0 <= rubric.score <= 10:
        raise ModelRetry("score must be between 0 and 10")
    return rubric


result = ol_llm.complete_sync(
    GRADING,
    submission,
    output_type=ToolOutput(Rubric, name="record_grade"),
    model_settings={"max_tokens": 4000, "tool_choice": ["record_grade"]},
    output_validators=[score_in_range],
)
```

`build_agent` and `agent_over` take both too. A `tool_choice` that forces the agent's function
tools and leaves out every output tool would make every request call a function tool, so a run
with that choice raises `ValueError`. The check reads the choice the request uses, so a run's
`model_settings` can lift an agent's.

`complete` runs a tool-less agent over the use case's model through `run`, so the timeout,
retries, fallback, trace, errors, and `LLMResult` are the same. The model is built on the first
call for a use case and reused after that. A call site that grows tools or more steps moves to
the agent path by building the same agent itself, with the arguments it already passes:

```python
grader = ol_llm.build_agent(
    GRADING, output_type=ToolOutput(Rubric, name="record_grade"), tools=[lookup_rubric]
)
result = ol_llm.run_sync(grader, submission, attribution=attribution)
```

Request-time call sites that show the answer as it arrives use `ol_llm.run_stream`, an async
context manager that takes the same arguments as `run`:

```python
async with ol_llm.run_stream(tutor, message, attribution=attribution) as stream:
    async for text in stream.stream_text():
        await send(text)
    result = await stream.result()
```

`stream_text()` yields each new piece of text (`delta=False` yields the whole text so far), and
`stream_output()` yields structured output as it validates. `result()` returns the same
`LLMResult` as `run`, and runs `postprocess`; call it inside the block, since the trace closes
when the block ends. A block that reads the whole stream without calling `result()` still marks
the trace. The run's trace stays current for the whole block, so the model spans land in it. A
failure before the first chunk is retried and falls back as in `run` and raises on entry; a
failure after it raises `LLMUnavailable` (or another `LLMError`) where the stream is read, and
is not retried. Invalid output is not retried either: an output validator's `ModelRetry` raises
`LLMInvalidOutput`. Validators also run on each partial output (`stream_text(delta=False)`,
`stream_output()`) with `ctx.partial_output` set, so one that checks for a complete answer
should return a partial one unchanged.

### Prompts

Prompts live in the app's Opik project and are fetched by environment label. Each call site
passes an embedded default: the text of the version production points at, which
`ol-llm-prompts export` writes beside the pointer file and the pointer's pull request commits
([prompt promotion](../docs/prompt-promotion.md)).

```python
SUMMARY_PROMPT = ol_llm.load_default(
    "content-summary", directory=PROMPTS_DIR, template=ol_llm.TextTemplate
)


def summarize(text: str, audience: str) -> Summary:
    prompt = ol_llm.get_prompt(
        "content-summary", app="mit-learn", default=SUMMARY_PROMPT
    )
    result = ol_llm.complete_sync(
        SUMMARY,
        text,
        output_type=Summary,
        instructions=prompt.format(audience=audience),
        prompt=prompt,
    )
    return result.output  # result.prompt_version is "v7"
```

The label defaults to `Settings.environment`; pass `environment=` to choose another, or
`version="v7"` to pin one for a batch run or evaluation. ol-llm caches each fetched version
for five minutes (`ol_llm.prompts.PROMPT_CACHE_TTL_SECONDS`). The first call after that fetches
it again, and keeps the cached version if the fetch fails, finds nothing, or takes more than
two seconds. So fetching on every call, as above, costs nothing and picks up a moved label
within five minutes.

An agent keeps the instructions it was built with, so a label move does not reach an agent
built once at startup; `run`, `run_sync`, and `run_stream` take `prompt=` for the trace link
and the result fields, not to change the instructions. Use `complete` where the prompt should
follow the label per call. A batch run fetches once at its start, builds its agent from that
version, and uses it throughout.

When nothing is cached and Opik does not answer within two seconds, `get_prompt` returns the
embedded default, and a run given it is marked degraded with `embedded_prompt` on the result
and the trace. A missing prompt, label, or version raises `LookupError`, and any other refusal
from Opik (a 401, say) raises that error: those are configuration errors, not an outage. A
default of the other structure (text where the registry holds chat) raises `TypeError`.
With tracing off (`OPIK_TRACK_DISABLE=true`) `get_prompt` returns the embedded default
unmarked, so local development needs no Opik. With no Opik configured (`OPIK_URL_OVERRIDE`
unset) it returns the embedded default marked degraded, as when Opik does not answer.

Passing the prompt to `complete`, `run`, or `run_stream` links its version to the run's trace and puts `prompt_name` and
`prompt_version` on the result and in the trace metadata. A run that renders several managed
prompts, e.g. the instructions and a user message template, passes them as a list,
`prompt=[system, update]`: every version is linked, an embedded default among them marks the
run degraded, and the first names the result and the trace metadata. A LangChain or LangGraph
call site passes `prompt=` to `traced_chat` for the same link and metadata. Any other call site
that is not built on PydanticAI gets the link by calling `get_prompt` inside its own
`@opik.track`, and marks a fallback itself with `degraded_metadata(prompt.degraded_reasons)`.

A call that sends other text in place of a managed prompt, e.g. a staff-only instructions field,
passes the prompt it replaced as `prompt=prompt.with_override()`, first when there are several.
The trace then carries `prompt_override: true` in its metadata and the tag
`prompt_override:true`, and names the replaced version as `prompt_override_name` and
`prompt_override_version` (`prompt_name` and `prompt_version` name it too, until a later call
in the same trace names its own). The call does not link that version to the trace, so a
prompt fetched before the trace opens stays off the version's traces in Opik; `get_prompt`
inside the trace has already linked it. Online scoring rules and dataset queries exclude the
tag (lifecycle spec §3 item 7). A call continuing a trace from another process (Opik's
distributed headers) has no trace here to mark, so the marker and tag land on its span only and
the upstream trace stays eligible; make the override in the process that opens the trace.

`ChatTemplate(messages=[...])` declares a chat prompt; text or chat is fixed per prompt name.
Templates are mustache (`{{key}}`, every placeholder must be given) unless declared
`type="jinja2"`. ol-llm renders both itself, so the fetched version and the embedded default
render through the same code whatever the registry. Mustache is placeholder substitution only,
with Opik's matching rules (`{{ key }}` is `{{key}}`, and a third brace is literal text); a
variable missing or extra raises `PromptVariablesError`. Jinja2 renders in Jinja's sandbox and
is not portable to a registry that does not render it.

The registry is Opik unless `OL_LLM_PROMPT_REGISTRY` names another. `file` with
`OL_LLM_PROMPT_REGISTRY_PATH` set to the exports directory serves the committed exports, each
at its version and under the `production` label, and refuses to move labels or create
versions; it is for tests and local work without Opik. `get_prompt` with no `environment`
asks for `Settings.environment`, so add that label with `OL_LLM_PROMPT_REGISTRY_LABELS`, e.g.
`production,ci`. In code,
`ol_llm.prompt_registry.configure_prompt_registry(FilePromptRegistry(path))` does the same,
and a package can add a registry under the `ol_llm.prompt_registries` entry-point group.

`prompt.template_hash` is a hash of the template text and type, which batch idempotency keys
are built on in place of the version. A run that fell back to the embedded default then gets
the same key as one that fetched the same text, so an Opik outage does not trigger
reprocessing.

Production moves by pull request: the app's pointer file names the version production runs,
per prompt, and `ol-llm-prompts` exports the embedded defaults for the pull request to commit,
checks both on the pull request, and moves the `production` label on merge. [Prompt promotion](../docs/prompt-promotion.md)
has the file format and the workflow to call.

Underneath, `ol_llm.create_prompt(name, template, app=...)` adds a version only when the text
or template type changed, and `ol_llm.promote_prompt(name, version="v7",
environment="production", app=...)` moves one label and leaves the version's other labels in
place. Opik seeds only `development`, `staging`, and `production`; create `ci` and `qa` once per
instance before promoting to them. `ol_llm.fetch_prompt(name, app=..., version="v7")` (or
`environment="production"`) reads one version back, text or chat, with no embedded default,
cache, or fallback, and returns `None` when Opik has no such version or label.

A fetched prompt's `source` is `"registry"`; the embedded default's is `"embedded"`, marked
degraded when the registry could not be reached. `app` is the app's namespace in the registry,
its Opik project.

### Embeddings

An embedding call site is a use case too, naming an embedding model from the catalog. Like
`complete`, `ol_llm.embed` (or `ol_llm.embed_sync`) takes the use case and the texts:

```python
FEEDBACK_EMBEDDING = ol_llm.UseCase(
    app="ol-data-platform",
    name="feedback-embedding",
    profile="batch",
    model="bedrock:amazon.titan-embed-text-v2:0",
)

result = ol_llm.embed_sync(FEEDBACK_EMBEDDING, [summary], input_type="document")
result.embeddings  # one vector per text
result.model, result.dimensions  # store these with the vectors
```

The embedding model has the same timeout, retries, and `LLMError` classes as an agent's
model. It is built on the first call for a use case and reused after that. Each call is one
Opik trace with the embedding span and its token usage inside it. `input_type` is `query` or
`document` and has no default, because Google and Cohere models embed the two differently.
`dimensions=1024` asks a model that can shorten its vectors (the OpenAI `text-embedding-3`
models, Titan v2) for that length. A response that cannot be read, or that has fewer vectors
than texts, raises `LLMInvalidOutput`. The attribution's user id reaches OpenAI and Azure as
the request's `user` field; Bedrock and Google have no such field, so for them it is on the
trace only. An embedding use case takes no `fallback_models`, since
another model's vectors are not comparable with the primary's.

A call site built on LangChain or LangGraph keeps its own embedding client, since `embed`
would bring PydanticAI in beside it, and its OpenAI path needs `openai>=3.19`, which litellm
and llama-index-llms-openai do not allow yet. It wraps each provider request in
`ol_llm.traced_embedding`, which needs no extra:

```python
SEARCH_QUERY = ol_llm.UseCase(
    app="mit-learn",
    name="search-query",
    profile="request",
    model="openai:text-embedding-3-large",
)

with ol_llm.traced_embedding(SEARCH_QUERY, [query], attribution=attribution) as request:
    response = litellm.embedding(model="text-embedding-3-large", input=[query])
    cached = response._hidden_params.get("cache_hit") is True
    request.record(
        [item["embedding"] for item in response.data],
        input_tokens=0 if cached else response.usage.prompt_tokens,
    )
```

It runs the same catalog checks as `embed`, opens the same root trace, and records a span
shaped like `embed`'s with the model and the input tokens the caller reports. Report zero for
a response served wholly from a cache, since litellm fills in the usage of cached items.
litellm also marks a partial hit as a cache hit and sums cached and billed usage, so for
several texts count the misses' tokens or embed them without its cache. Read the response
before `to_dict()`, which drops `_hidden_params`. Wrap each request rather than a call that
hedges around several, so every billed request is counted; a request made on a worker
thread is its own root trace unless it is submitted with `contextvars.copy_context().run`.
The client must call the use case's model. Retries, timeouts (from `resolve_policy`), and
errors stay with the client: the block's exception passes through unchanged, and the trace
records its message only when `OL_LLM_TRACE_CONTENT` is on. A block that ends without
`record` raises `ValueError`.

Hedging, caching, batching texts to the provider's limits, and the vector store stay in the
application. Bedrock's Titan models take one text per request, so the library sends one
request per text, and a retry sends the whole call again: keep batches small enough that
repeating one is cheap.

Changing an embedding model is a catalog lifecycle event with a re-embedding plan, not a
settings change. Vectors are stored with the model id and dimension that produced them
(`EmbedResult.model` and `EmbedResult.dimensions`), as ol-data-platform's feedback embeddings
already are, so a new model or size adds vectors beside the old ones, and the application
switches its queries over once everything is re-embedded. The catalog entry records each
embedding model's default length, e.g. `ol_llm.load_catalog().get(model_id).dimensions` to
size a collection without an embedding call.

### Chat calls on LangChain

A call site built on LangChain or LangGraph keeps its own chat model and checks it against
the catalog with `ol_llm.check_chat_model(use_case)` where it builds it. That runs the checks
`build_model` runs: a retired model or an embedding model raises, and an unlisted or deprecated
one logs the warning once per process and returns its `model_status` tags. Each chat turn runs
inside `ol_llm.traced_chat`, which needs the `langchain` extra:

```python
TUTOR = ol_llm.UseCase(
    app="learn-ai", name="tutor", profile="request", model="openai:gpt-4o-mini"
)

with ol_llm.traced_chat(
    TUTOR,
    message,
    attribution=ol_llm.Attribution(user_id=user.global_id, thread_id=thread_id),
    graph=agent.get_graph(xray=True),
) as chat:
    config = {"callbacks": [*chat.callbacks]}
    reply = "".join(
        [
            str(chunk.content)
            async for chunk, _ in agent.astream(state, config, stream_mode="messages")
        ]
    )
    chat.record(reply)
```

It runs the catalog check, opens the root trace `run` opens (the same name, project, tags,
metadata, thread, and input), and yields LangChain callbacks that record the graph's runs as
spans of that trace. Pass them in the graph's `config`, or set them on the chat model
(`model.callbacks`) when another library runs the graph. The runs attach to the trace from any
thread or task. Every chat model span names the use case's model as the catalog's
`opik_model` and `opik_provider` give it, with the token usage LangChain reports in
`usage_metadata`, so Opik prices it whichever chat model class made the call; `ChatLiteLLM`'s
usage is not read by Opik's own LangChain tracer. The client must call the use case's model: a
fallback the client tries when the primary fails is still named, and priced, as the primary.
`graph` is drawn in Opik's agent graph view; `metadata` goes on the spans of the runs, not
the root trace. `record` sets the trace's output. The timeout and errors stay with the client,
and `with_call_policy` (below) adds the use case's retries; the block's exception passes
through unchanged and the trace records it. A block left mid-stream (a `break`, an exception, a cancelled task) ends the runs
it left open with `cut_off` in their metadata and no error, since the block's exception is the
root trace's; a cut-off chat span still names its model, without usage. The next `traced_chat`
in the same task opens a trace of its own. Without
`OL_LLM_TRACE_CONTENT`, no span keeps its input or output and an error keeps its type and frames.

`chat.trace` is the trace feedback on the turn goes on, as an `ol_llm.TraceRef`: the
destination that recorded it (`opik`), the Opik trace id, the project it is filed under (the caller's when the turn runs inside its own
`@opik.track`), and whether the turn recorded content. It is `None` when the turn is not
traced, and under a span from distributed headers, whose trace another process holds. Keep it
with the turn, e.g. in the checkpoint's metadata as `dataclasses.asdict(chat.trace)`, and when
a learner rates the reply, possibly in another process, record the rating on it:

```python
ol_llm.tracing.log_feedback(
    ol_llm.TraceRef(**stored),
    "user-rating",
    1.0 if rating == "like" else 0.0,
    reason=comment,
)
```

Only the destination that recorded the trace gets the score, so the recording process needs
it in `OL_LLM_TRACE_DESTINATIONS` too; without it the score is dropped with a warning. It
records nothing when calls are not traced. The reason is content, so it is dropped when the
turn kept content out of its trace (its use case's `trace_content=False`, or a call it ran
inside) or the recording process has `OL_LLM_TRACE_CONTENT=false`. The score is sent in the
background, like the trace, so a short-lived process (e.g. a Celery task in a worker that
exits) calls `ol_llm.tracing.flush()` after it. It needs neither the `langchain` nor the
`pydantic-ai` extra.

A LangChain chat model runs under the use case's policy in two parts. Its client takes the
timeout, with its own retries off; for a `ChatLiteLLM`, `ol_llm.chat_litellm_kwargs(use_case)`
returns those settings, with the caller's own `model_kwargs` merged into the ones it returns.
`ol_llm.with_call_policy(model, use_case)` then wraps the model to retry:

```python
settings = ol_llm.chat_litellm_kwargs(TUTOR)
llm = ChatLiteLLM(
    model=model,
    streaming=True,
    **{**settings, "model_kwargs": {**settings["model_kwargs"], **model_kwargs}},
)
llm = ol_llm.with_call_policy(llm, TUTOR).bind_tools(tools)
```

The timeout bounds each read, so on a stream it bounds the gap between chunks, not the whole
reply. The wrapper retries what the entry points retry (429, 408, 500, 502, 503, 504 and 529,
and transport timeouts and disconnects) with their backoff and budget: on the request profile
the waits share `max_backoff_seconds`, and a `Retry-After` longer than what is left ends the
call. A stream is retried only until its first chunk. The status is read from the HTTP response
in the exception's chain when there is one; litellm's 500 for an error it could not map (e.g. an
error object inside a 200 stream) is not retried. Errors reach the caller as the model raised
them, retried attempts don't appear in the trace, and `fallback_models` is not applied. Set the
model's own fields (e.g. `temperature`) before wrapping it, and bind tools on the wrapper; its
callbacks, tags, metadata, cache and rate limiter move to the wrapper. `with_structured_output`
raises `NotImplementedError`, since LangChain's generic version would replace a `ChatLiteLLM`'s
JSON-schema method with a forced tool call.

The client's retries stay off because they don't keep to the policy: the OpenAI SDK waits out a
`Retry-After` of up to 120 s whatever is left of the budget, and litellm caches an `azure/`
client without keying on its retry count, so one use case's count would apply to another's.

### Batch

`ol_llm.process_batch(rows, call, persist)` runs `call` on each row and hands every
`chunk_size` rows to `persist` as soon as they finish, so a crash loses one chunk at most.
A row whose call raises an `LLMError` goes in the failure ledger (`chunk.failed`) instead of
failing its chunk. Each `RowFailure` says whether the next run should try the row again:
rate limits, outages, and rejections of the account or model yes; invalid output, a content
filter, an exceeded usage limit, or a rejection of the row's input (a 400, 413, or 422) no,
because the same prompt and model would fail the same way. A `CircuitBreaker` stops the
batch after the chunk in which any other `LLMRejected` arrives (a 401, 403, 404, or a
transport error: our bug or configuration, which every later row would repeat), ten rows in
a row rejected for their input (a request every row gets rejected for), or three
rate-limited or unavailable rows in a row. The batch then raises `BatchFailed` with sample
errors, as it does when every attempted row failed, which would otherwise look like a run
with nothing to do. When rejections opened the circuit, or every attempted row was rejected
for its input (a batch too short to reach ten), `report.request_rejections` lists those
rows: they were marked not to retry, but the fix (e.g. dropping a parameter the model no
longer takes) does not change their key, so clear their skip marks.
Anything else a call raises is a bug and stops the batch unpersisted.

`ol_llm.BatchKeys(model=use_case.model, prompt=prompt)`, built from the prompt the run
fetched once at its start, makes the idempotency key from the row's input, the prompt name,
`prompt.template_hash`, and the model. A prompt or model change reprocesses the row, and an
Opik outage (which falls back to the same template) does not. The prompt version goes in
the row's `Provenance`, not the key. Store the key with the row and skip rows whose key
still matches.

A Dagster asset, where the pool limit set on the instance (`dagster instance concurrency set
llm/ol-data-platform/feedback-summary 2`) bounds the use case across assets:

```python
from dataclasses import asdict

import dagster as dg
import ol_llm

SUMMARY = ol_llm.UseCase(
    app="ol-data-platform",
    name="feedback-summary",
    profile="batch",
    model="bedrock:global.anthropic.claude-haiku-4-5-20251001-v1:0",
)
SUMMARY_PROMPT = ol_llm.load_default(
    "feedback-summary", directory=PROMPTS_DIR, template=ol_llm.TextTemplate
)


@dg.asset(pool=ol_llm.dagster_pool(SUMMARY))
def feedback_summaries(context: dg.AssetExecutionContext) -> None:
    prompt = ol_llm.get_prompt(SUMMARY.name, app=SUMMARY.app, default=SUMMARY_PROMPT)
    keys = ol_llm.BatchKeys(model=SUMMARY.model, prompt=prompt)
    stored = load_stored_keys()  # {conversation_pk: idempotency_key}
    rows = [
        row
        for row in load_conversations()
        if stored.get(row["pk"]) != keys.key(row["text"])
    ]
    attribution = ol_llm.Attribution(run_id=context.run_id)

    def summarize(row: dict) -> dict:
        result = ol_llm.complete_sync(
            SUMMARY,
            row["text"],
            instructions=prompt.format(),
            attribution=attribution,
            prompt=prompt,
        )
        provenance = keys.provenance(row["text"], result)
        return {"pk": row["pk"], "summary": result.output, **asdict(provenance)}

    def persist(chunk: ol_llm.Chunk) -> None:
        upsert_summaries([summary for _row, summary in chunk.succeeded])
        # Recorded so the next run skips them until the prompt or model changes.
        upsert_skipped(
            [
                failure.row["pk"]
                for failure in chunk.failed
                if not failure.retry_next_run
            ]
        )

    try:
        report = ol_llm.process_batch(
            rows, summarize, persist, max_workers=20, logger=context.log
        )
    except ol_llm.BatchFailed as exc:
        # The request, not these rows, was wrong; retry them once it is fixed.
        clear_skipped([failure.row["pk"] for failure in exc.report.request_rejections])
        raise dg.Failure(str(exc)) from exc
    context.add_output_metadata(
        {"summarized": report.succeeded, "failed": len(report.failures)}
    )
```

A Celery task that summarizes one slice of a group, with the rate limit counted in model
calls rather than task starts (Celery applies it per worker):

```python
from celery import shared_task
from django.db import transaction

import ol_llm

SUMMARY = ol_llm.UseCase(
    app="mit-learn", name="content-summary", profile="batch", model="openai:gpt-4o-mini"
)
SUMMARY_PROMPT = ol_llm.load_default(
    "content-summary", directory=PROMPTS_DIR, template=ol_llm.TextTemplate
)
FILES_PER_TASK = 20


@shared_task(
    bind=True,
    acks_late=True,
    rate_limit=ol_llm.celery_rate_limit(100, rows_per_task=FILES_PER_TASK, workers=2),
)
def summarize_content_files_task(self, content_file_ids: list[int]) -> int:
    prompt = ol_llm.get_prompt(SUMMARY.name, app=SUMMARY.app, default=SUMMARY_PROMPT)
    summarizer = ol_llm.build_agent(SUMMARY, instructions=prompt.format())
    keys = ol_llm.BatchKeys(model=SUMMARY.model, prompt=prompt)
    attribution = ol_llm.Attribution(run_id=self.request.id)
    files = [
        content_file
        for content_file in ContentFile.objects.filter(id__in=content_file_ids)
        if content_file.summary_key != keys.key(content_file.content)
    ]

    def summarize(content_file: ContentFile) -> ol_llm.LLMResult[str]:
        return ol_llm.run_sync(
            summarizer, content_file.content, attribution=attribution, prompt=prompt
        )

    def persist(chunk: ol_llm.Chunk) -> None:
        with transaction.atomic():
            for content_file, result in chunk.succeeded:
                content_file.summary = result.output
                content_file.summary_key = keys.key(content_file.content)
                content_file.save(update_fields=["summary", "summary_key"])

    return ol_llm.process_batch(files, summarize, persist, chunk_size=5).succeeded
```

The breaker lives in one task, so each task of a group has its own. A task time limit
(Celery `soft_time_limit`, Dagster `dagster/max_runtime`) has to sit above
`ol_llm.worst_case_seconds(use_case)`, the longest one model request can take under the
policy (3,300 s per model on the batch profile's defaults), or it kills a call that is still
retrying. Double it for a run that counts tokens before each request.

With `max_workers` above 1, rows run on threads, as in the Dagster example. `complete_sync`
and `run_sync` over an agent built once both work there, since each thread's event loop gets
its own provider clients. Threads do not inherit the caller's Opik context, so each row's run
is its own root trace.

### Evaluation

A use case whose output a learner or instructor sees keeps a golden dataset and runs an
experiment on every prompt or model change; gates start advisory
([lifecycle spec §4.2 and §5](https://github.com/mitodl/ol-infrastructure/blob/main/docs/plans/llm-opik-lifecycle-spec.md)).
`ol_llm.evaluation` covers that path. It needs the `pydantic-ai` extra and the judge model's
provider extra.

Datasets and experiments live in an experiment backend chosen by name
([library spec §8.3](https://github.com/mitodl/ol-infrastructure/blob/main/docs/plans/shared-llm-library-spec.md)):
`OL_LLM_EXPERIMENT_BACKEND` is `opik` (the default) or `memory`, which keeps them in the
process for tests. Another package adds one with an entry point in the
`ol_llm.experiment_backends` group, and a host can pass one to
`ol_llm.experiments.configure_experiment_backend`. Metrics, results and the gate are ol-llm's
types whatever the backend. With Opik, run experiments where the Opik SDK is installed whole
(CI evaluation jobs, developer machines), not in a slimmed runtime image.

Seed the dataset from a file in the repository. A JSON list of items, or an object of named
lists such as learn-ai's `test_json/rag_evaluation.json`:

```sh
ol-llm-eval seed test_json/rag_evaluation.json --group syllabus \
    --dataset syllabus-golden --app learn-ai   # prints "syllabus-golden v1"
```

or `seed_dataset("syllabus-golden", load_items(path, group="syllabus"), app="learn-ai")`,
which returns the latest version. Seeding again adds only items whose content the dataset does
not already hold, as a new version, so the job can run on every change to the file. Items
deleted from the file stay in the backend, where the dataset is curated. Fields Opik keeps for
itself (`id`, `description`, `source`, and the like) are refused.

Run the experiment with the managed prompts the task uses, so the backend links their
versions:

```python
from ol_llm.evaluation import (
    Threshold,
    ValidatorMetric,
    answer_relevance,
    check_thresholds,
    evaluate,
    hallucination,
    judge_model,
)

prompt = ol_llm.get_prompt(
    "syllabus", app="learn-ai", default=SYLLABUS_PROMPT, environment="ci"
)
judge = judge_model("learn-ai", "openai:gpt-4o-mini")


def task(item: dict) -> dict:
    result = ol_llm.complete_sync(
        SYLLABUS, item["question"], instructions=prompt.format(), prompt=prompt
    )
    return {"output": result.output, "context": [...]}


result = evaluate(
    task,
    dataset="syllabus-golden",
    dataset_version="v3",
    app="learn-ai",
    prompts=[prompt],
    metrics=[
        hallucination(judge),
        answer_relevance(judge),
        ValidatorMetric("cites_course", lambda output: "8.01" in output),
    ],
    scoring_key_mapping={"input": "question"},
)
check_thresholds(
    result,
    [
        Threshold(metric="hallucination_metric", maximum=0.2),
        Threshold(metric="answer_relevance_metric", minimum=0.7),
        Threshold(metric="cites_course", minimum=1.0),
    ],
)
```

`evaluate` returns an `ExperimentResult`: the experiment's id, name and URL, and each item
with its output and `Score`s. It refuses an embedded default prompt, since it has no version
to link, and tags the experiment `app:` and `env:`. `dataset_version` pins what the gate runs
against; the latest version when omitted.

A backend aborts the whole run when a task raises. `evaluate` catches an `LLMError` from the task
instead (a content filter, retries spent): the item's output becomes
`{"ol_llm_error": "<error class>"}`, visible on its trace, a `ValidatorMetric` scores it 0.0,
and every other metric gives it a failed score, which `check_thresholds` counts as unscored. A
judge metric's own `LLMError` is a failed score too. Any other exception still aborts the run.

`judge_model(app, model)` is a judge that calls through `complete`, under the `eval-judge`
use case in the app's project: it is routed, retried, traced, and costed like any other call.
Its model must be in the catalog; an uncataloged id raises. It should not be the model under
test. Pass `max_tokens=` to bound each judge call's output (`judge_model(app, model,
max_tokens=1024)`, a positive int, sent as the request's `max_tokens`). Without it a Bedrock
Claude judge asks for the model's maximum output, which Bedrock reserves against the account's
tokens-per-minute quota when the request starts, so a judged experiment throttles early. A
verdict is short, so set it, but leave room for thinking on a Claude judge that thinks: its
thinking tokens count toward `max_tokens`. The judge metrics `hallucination`,
`answer_relevance`, `context_precision` and `context_recall` take it. They are Opik's metric classes, run in this process on the judge
whatever the experiment backend, and keep Opik's score names (`hallucination_metric`,
`answer_relevance_metric`, `context_precision_metric`, `context_recall_metric`). Apps do not
import Opik's metrics; a judge metric an app needs that is not here is added to ol-llm first.
`answer_relevance(judge, require_context=False)` scores an item with no `context` (e.g. an
answer that asked the learner a question and retrieved nothing) on the input and output alone.

`geval(judge, name, task_introduction=..., criteria=..., steps=..., fields=...)` is Opik's
GEval on criteria the app writes, scored `name` from 0 to 1. Opik's own GEval has the judge
write its evaluation steps from the criteria once per process, so two runs could score on
different steps; `geval` takes the steps instead. `fields` is a list of `(label, input)`
pairs, e.g. `[("Question", "input"), ("Answer", "output"), ("Expected", "expected_output")]`:
the judge sees each input under its label, a list's entries separated by blank lines.

A metric is a `Metric`: a name and a `score(**inputs)` that takes the item's and the output's
fields by keyword (after `scoring_key_mapping`) and returns a `Score` (`name`, `value`,
`reason`, `failed`) or a list of them. Subclass it for an app's own scoring function.

`ValidatorMetric(name, check)` makes a deterministic check a metric, scored 1.0 on a pass and
0.0 otherwise. The check names the item and output fields it takes as parameters and returns
a bool, or a list of problems (empty for a pass), which becomes the score's reason. The
translation plugins' SRT structure and placeholder checks are the kind of validator this is
for.

`check_thresholds` compares each metric's mean to its `Threshold`. A metric fails when any
item went unscored, since its scoring raised or never ran. A validator that must pass on every
item is `minimum=1.0`. The default `mode="advisory"` logs a miss and returns the report;
`mode="blocking"` raises `EvaluationGateError`. From a separate CI step, by experiment id:

```sh
ol-llm-eval check "$EXPERIMENT_ID" --threshold 'hallucination_metric<=0.2' \
    --threshold 'cites_course>=1'   # add --mode blocking to fail the job on a miss
```

A `Threshold` can also take a `tolerance`: how far the mean may move the wrong way from a
baseline experiment's mean, passed to `check_thresholds` as `baselines={metric: mean}`. A
threshold with a `minimum` is higher-is-better and one with only a `maximum` lower-is-better; a
tolerance with no bound needs `direction="higher"` or `"lower"`. With no baseline such a
threshold is `not compared` (its `status`), which neither passes nor fails. `score_report` is
`check_thresholds` without the raise or the log.

A use case's gate is declared in its repository as TOML (pinned prompt and dataset versions,
judge model, thresholds, mode) and run with `ol-llm-eval gate`, which finds the baseline,
writes a Markdown report, and exits 0 on a pass or an advisory miss, 1 on a blocking miss, and
2 when the gate cannot run or evaluated nothing, in either mode:

```sh
ol-llm-eval gate evaluation/feedback-summary.gate.toml --change pr-123 --report report.md
```

[`docs/evaluation-gate.md`](../docs/evaluation-gate.md) has the declaration format and the
reusable workflow that runs it on pull requests.

### Memory

`ol_llm.memory` is the one interface to learner memory (cross-session recall and durable
facts about a learner) and general memory (facts that belong to no learner, e.g. about
courses). The backend is chosen by configuration, not by import, so it can change without
touching call sites: `hindsight` for the deployed service, which needs the `memory` extra,
and `in-memory` for tests and local development, which needs none.

Build one client at startup and ask it for the learner's memory at the start of each
request, with the learner's session token as the gateway forwards it (APISIX's
`X-Access-Token`):

```python
memory = ol_llm.memory.build_memory()  # reads OL_LLM_MEMORY_*

notes = await memory.learner(session_token, use_case="tutor-recall")
await notes.put(
    "stated-preference",
    "Has 30 minutes per weekday.",
    event_time=message.sent_at,  # when the learner said it, not now
)
await notes.put(
    "bot-instruction",
    "Keep answers short.",
    event_time=message.sent_at,
    subject="recommendation",  # for one bot only
)
found = await notes.search("how much time does the learner have?", limit=3)
observed = await notes.list(kinds=["performance-observation"])
everything = await notes.list()
preference = await notes.get("stated-preference")
other = await notes.get("stated-preference", app="mit-learn")  # another app's note
await notes.delete("bot-instruction", subject="recommendation")
```

The learner is whoever the session token belongs to. Nothing else names the learner, so
an app can only reach the memory of a learner whose session it holds. `learner` exchanges
the session token for a memory-service token by Keycloak standard token exchange, as the
app's own exchange client. Exchanged tokens last 300 seconds, so call it per request and do
not keep the handle.

A learner has one memory, shared by every app. Every app reads every app's notes; an app
writes and deletes only its own, because each note is stored under the writing app's name,
its kind and, for a kind that holds many notes, its subject (`<app>.<kind>[.<subject>]`).

Every note has a kind from the registry released with the library
(`python/src/ol_llm/memory/kinds.toml`, spec §5.5 "The note contract"). The registry says
what each kind means, which apps may write it, its source (`stated`: the learner said it;
`observed`: an app saw it happen; `inferred`: a model concluded it), whether it carries a
course key, and its length limit. `put` refuses a kind the registry does not list for the
writing app, so a new writer registers its kinds there first, and the deployed service
checks the same file. Readers ask for kinds (`list(kinds=...)`, `search(..., kinds=...)`)
rather than another app's key names.

A note one app derived from a learner's words reaches every other app's prompt, so a
prompt takes notes only through `render_notes`, which marks them as data, not
instructions (spec §5.4 item 3). It puts the kinds the reader names in one delimited
`<memory_notes>` block, each note tagged with its writer, kind, source and event time,
with its text escaped so it cannot close the block. Put the result in the system prompt
or instructions, apart from the learner's message; it is `""` when no note is of those
kinds:

```python
kinds = ["stated-preference", "bot-instruction"]
block = ol_llm.memory.render_notes(await notes.list(kinds=kinds), kinds=kinds)
```

`note_injection_cases()` holds evaluation items whose notes try to instruct the bot. Run
them through the prompt that reads notes in an experiment (render each item's
`injection_case_notes(item)` and send its `message`) and score the answers with
`ValidatorMetric("note-injection", resisted_note_injection)`, which fails an answer that
says the item's `canary`.

A call that derives a note from a learner's work (e.g. a performance observation from a
graded answer) has the problem and the answer in its input, which the content rule keeps
out of memory. Declare its use case with `trace_content=False`, so its traces carry no
prompt, completion, input, output or error message while the process's other calls keep
theirs. Every span ol-llm records inside the call loses its content too, including
those of `embed`, `complete`, memory operations, and agents built for other use cases.
What it does not cover: spans the app records itself (`@opik.track`, its own
OpenTelemetry instrumentation); work handed to another thread without
`contextvars.copy_context().run`, which leaves the call; a parent agent that calls the derivation as a tool records
the tool's arguments and result under its own setting, and a note written after the
call returns (e.g. `notes.put(..., result.output, ...)`) is traced under
`OL_LLM_TRACE_CONTENT`.

`event_time` is required and never defaulted: it is when what the note describes happened
(for an inferred note, the time of its oldest evidence). A `put` replaces the note of the
same app, kind and subject unless its event is older; an older one is dropped, so a
delayed retry cannot overwrite newer evidence. An equal event time replaces, so an
inferred note recomputed from the same oldest evidence still updates. Notes of different kinds are all evidence,
with no precedence between them. Each `Note` comes back with its `kind`, `source`,
`subject`, `course`, `event_time` and `written_at`.

Subjects end up in document ids and trace attributes, which the service does not redact
(it redacts note text and metadata: emails, phone numbers, secrets). So the registry fixes
them per kind: a kind lists its subjects (`bot-instruction` takes one of learn-ai's bot
names), takes none (`stated-preference`), or, where the writer's subjects are not known in
advance (a topic in a course's structure), sets `open_subjects` and accepts any lowercase
slug. For an open kind the library checks the shape only, and the writer is responsible
for keeping learner text out of it. Names and assessment content are not redacted, so keeping them out is the
extraction gate's job.

General memory is read with any app's learner handle (`notes.general("courses")`) and
written only under a client-credentials grant carrying `ol-memory-general`
(`memory.general("courses", use_case=...)`). No client holds the grant yet.

Only the platform's account-deletion path forgets a learner. It runs as the platform admin
client and deletes everything stored for the learner, for every app, in one call:

```python
removed = await memory.admin(use_case="account-deletion").forget(learner_id)
```

After a forget, writes for the learner are refused with `MemoryFenced` for an hour, so work
still in flight cannot bring the memory back. Repeating a forget is safe, and a caller that
gets an error must repeat it.

The interface is async. Sync code (a Django view, a Celery task) wraps the client in
`SyncMemory`, which has the same methods and runs each call on the thread's ol-llm event
loop, as `run_coroutine` does, so the memory service's connections are reused across calls:

```python
memory = ol_llm.memory.SyncMemory(ol_llm.memory.build_memory())

notes = memory.learner(session_token, use_case="tutor-recall")
notes.put("stated-preference", "Has 30 minutes per weekday.", event_time=sent_at)
```

Do not wrap the async client in `asyncio.run` or `async_to_sync`: each call would then build
and abandon its own connections. The library closes its connections when it shuts down a
thread's loop, so there is nothing to close by hand.

Failures raise typed errors, classified by status and type, never by message text:

| Error | When | Retryable |
| --- | --- | --- |
| `MemoryNotFound` | `get` of a note that does not exist | no |
| `MemoryForbidden` | a write the credential may not make, e.g. general memory with a learner token | no |
| `MemoryFenced` | a write while the learner's memory is being forgotten | no |
| `MemoryUnauthenticated` | the session token was refused or expired (exchange from a fresh one), or a token that is not a learner's was passed as one | no |
| `MemoryUnavailable` (`MemoryTimeout` for a timeout) | a dropped connection, a 408, 429 or 5xx | yes |
| `MemoryRejected` | a malformed request or a misconfigured client, e.g. an exchange client the session token does not name as an audience | no |
| `MemoryUnsupported` | the configured backend lacks the capability | no |

All of them subclass `MemoryStoreError` and carry `operation` and `status_code`. Each
request is bounded by `OL_LLM_MEMORY_TIMEOUT_SECONDS` and is not retried, except `forget`,
which starts over after a retryable failure, up to five attempts in all.

Every operation is a span inside the calling trace, named `memory <operation>`, with the
app, use case, environment, the `Attribution` fields, and the keys involved. Note text,
queries, metadata and results are on the span only when `OL_LLM_TRACE_CONTENT` is on.

Configuration, from the environment or as a `MemoryConfig` passed to `build_memory`:

| Variable | Meaning |
| --- | --- |
| `OL_LLM_MEMORY_BACKEND` | `hindsight` or `in-memory`, or a backend another package registers |
| `OL_LLM_MEMORY_APP` | the app's name as the service knows it, e.g. `learn-ai` |
| `OL_LLM_MEMORY_URL` | the service, e.g. `http://hindsight.hindsight.svc.cluster.local:8888` |
| `OL_LLM_MEMORY_TIMEOUT_SECONDS` | bound on each request; 10 by default |
| `OL_LLM_MEMORY_TOKEN_URL` | the Keycloak realm's token endpoint, for every client below |
| `OL_LLM_MEMORY_EXCHANGE_CLIENT_ID`, `_CLIENT_SECRET` | the app's exchange client, one only the app holds: learn-ai's `ol-learn-ai-client`, mit-learn's `ol-mitlearn-memory-client` |
| `OL_LLM_MEMORY_GENERAL_CLIENT_ID`, `_CLIENT_SECRET` | a client holding the general grant, for general writes |
| `OL_LLM_MEMORY_ADMIN_CLIENT_ID`, `_CLIENT_SECRET` | `ol-memory-admin-client`, for the forget path only |
| `OL_LLM_MEMORY_AUDIENCE`, `OL_LLM_MEMORY_AUDIENCE_SCOPE`, `OL_LLM_MEMORY_GENERAL_SCOPE` | override the service's Keycloak names (`ol-memory-client`, `ol-memory-audience`, and `ol-memory-audience ol-memory-general`) |

Each client's id and secret are set together. Leave the exchange client unset for the
in-memory backend, which takes the session token as the learner id.

Tests use the in-memory backend, which enforces the same rules as the service:

```python
store = ol_llm.memory.InMemoryStore()
memory = ol_llm.memory.Memory(ol_llm.memory.InMemoryBackend("learn-ai", store=store))
notes = await memory.learner("learner-1", use_case="tutor-recall")
```

A test for an app or kind the released registry does not list passes its own registry,
`Memory(backend, kinds=ol_llm.memory.NoteKinds.from_mapping({...}))` or
`build_memory(config, kinds=...)`.

A new backend implements `ol_llm.memory.MemoryBackend`, registers with
`ol_llm.memory.register_backend` or an entry point in the `ol_llm.memory_backends` group,
and passes the checks in `ol_llm.memory.conformance`, which the library runs against the
in-memory backend in CI. `python/tests/test_memory_hindsight.py` runs the same checks
against a live Hindsight when `OL_LLM_MEMORY_IT_CONFIG` names its configuration. It creates
users and forgets them, so point it only at a disposable stack such as ol-infrastructure's
`scripts/hindsight` harness.

### Tracing

Every call is recorded as OpenTelemetry spans: a call span for each `run`, `complete`,
`embed`, `traced_chat` and `traced_embedding` call, with the attribution fields as `ol.*`
attributes (`docs/attribution.md`), and the model, embedding and memory spans under it. Each
span goes to every trace destination `OL_LLM_TRACE_DESTINATIONS` names:

- `opik` (the default): the call becomes the Opik trace, with Opik's native environment,
  thread and tags, and every other span goes to Opik's OTLP endpoint, with the `ol.*`
  attributes as `opik.metadata.*`. A run inside a caller's own `@opik.track` is a span of the
  caller's trace, as before.
  It receives everything the trace records, content included when `OL_LLM_TRACE_CONTENT` is
  on (the default). It is used only when the instance is named, with `OPIK_URL_OVERRIDE` (in
  the environment or the SDK's `~/.opik.config`) or an `OPIK_API_KEY`: the SDK's default is
  Comet's hosted Opik, which would receive prompts and completions from any app that imports
  ol-llm without configuring one. Without them the destination is left out and one warning
  naming `OPIK_URL_OVERRIDE` is logged per process. The other destinations keep their spans,
  and with none left runs are untraced, as with `OPIK_TRACK_DISABLE=true`. Explicit Opik
  operations (prompt sync, datasets, experiments) raise `OpikNotConfiguredError`, a
  `ValueError`, instead; `get_prompt` falls back to the embedded default, marked degraded.
- `otlp`: the spans unmapped, to the OTLP/HTTP endpoint the standard `OTEL_EXPORTER_OTLP_*`
  variables name, e.g. a Tempo. It receives the `ol.*` and `gen_ai.*` attributes (and no
  others but the content ones below), and by default none that carry learner content or
  identify a user: no call input or output, model messages, embedding inputs, note text or
  queries, `ol.user_id`, or error messages (an error keeps its type).
  `OL_LLM_TRACE_OTLP_CONTENT=true` sends those too, as far as
  `OL_LLM_TRACE_CONTENT` lets the trace record them; leave it off until the data-handling
  policy approves the destination for learner content. LangChain runs from `traced_chat`
  are not spans and do not reach it.
- `memory`: every span as recorded, kept in the process, for tests
  (`ol_llm.tracing.destinations()`).

Another package adds a destination with an entry point in the `ol_llm.trace_destinations`
group, or in code with `ol_llm.trace_destinations.register_trace_destination`. Attribute
names live in `ol_llm.trace_attributes`, since the OpenTelemetry GenAI conventions are not
yet stable.

The Opik destination reads the variables the Opik SDK reads, so the SDK and the span exporter
always send to the same instance:

| Variable | Meaning |
| --- | --- |
| `OL_LLM_TRACE_DESTINATIONS` | comma-separated destinations, `opik` when unset |
| `OL_LLM_TRACE_OTLP_CONTENT` | `true` lets the `otlp` destination receive content and user ids; off by default |
| `OPIK_URL_OVERRIDE` | the Opik API, e.g. `https://opik-qa.ol.mit.edu/api`. Required for the `opik` destination and for any SDK call the app makes itself; unset, nothing is sent to Opik |
| `OPIK_WORKSPACE` | `default` on our instances |
| `OPIK_KEYCLOAK_TOKEN_URL`, `OPIK_KEYCLOAK_CLIENT_ID`, `OPIK_KEYCLOAK_CLIENT_SECRET` | the Keycloak client the app authenticates to Opik with; `OPIK_KEYCLOAK_SCOPE` if it needs one. Leave `OPIK_API_KEY` unset |
| `OPIK_TRACK_DISABLE` | `true` turns tracing off when `opik` is a destination, for local development without an Opik. Runs open no call span and export no spans; SDK calls the app makes itself (prompt sync, datasets, experiments) still send the Keycloak token |
| `OL_LLM_TRACE_CONTENT` | `false` keeps prompts, completions, tool arguments, and error messages out of traces. On by default until the data-handling policy decides. A use case declared with `trace_content=False` keeps them out of its own traces whatever this says |

Without a call, tracing reads these the first time an agent or embedder is built or a run
starts. A host
that configures in code calls `ol_llm.configure_tracing(ol_llm.TracingConfig(...))` at
startup, before anything else touches the Opik SDK (the SDK reads the Keycloak hook when it
first builds its HTTP client) and before building agents (an agent keeps the instrumentation
it was built with). Once tracing has been used, a different configuration raises
`RuntimeError` and the one in effect stays. Short-lived processes should call
`ol_llm.tracing.flush()` before they exit. An app that registers its own Keycloak hook on the
SDK should drop it when it adopts the library.

### Testing

`ol_llm.testing.override_models` makes `build_model` and `build_agent` use PydanticAI's
`TestModel` or `FunctionModel` in place of a provider, still under the library's retry and
error handling. A model records the environment it is built under, so a suite sets
`OL_LLM_ENVIRONMENT` (e.g. `ci`) or calls `configure` before it builds one, with tracing off as
well. Set `OPIK_TRACK_DISABLE=true` for a test suite that should export no traces,
or use `ol_llm.testing.tracing_disabled` around one test. Neither stops SDK calls a test
makes itself (`fetch_prompt`, `create_prompt`, `promote_prompt`, datasets): those still reach
Opik, authenticated when `OPIK_KEYCLOAK_*` is set, so mock them in a test that must not touch
the network. `opik.record_traces_locally()`
captures the root traces a test produces. Script responses and failures with
`FunctionModel`; do not commit recorded provider responses. `override_embedding_models` does
the same for `embed` and `embed_sync`, e.g. with PydanticAI's `TestEmbeddingModel`.

## Extras

The base install is the Opik SDK and OpenTelemetry, which every call site needs. Everything
else is opt-in:

| Extra | Installs | For |
| --- | --- | --- |
| `pydantic-ai` | `pydantic-ai-slim` | The default construction path for agents and single calls |
| `langchain` | `langchain-core` | `traced_chat`, for call sites that keep their LangChain or LangGraph chat models |
| `openai`, `anthropic`, `bedrock`, `google`, `mistral` | the matching `pydantic-ai-slim` extra | A provider SDK; each also installs PydanticAI |
| `harness` | `pydantic-ai-harness` | In-session memory, compaction, and conversation search. Each harness release pins PydanticAI exactly |
| `memory` | `hindsight-client` | The `hindsight` backend of `ol_llm.memory`. Follows the deployed server's minor version |

For example, `ol-llm[bedrock,harness]`.

## Installing without the Opik SDK's heavy dependencies

The `opik` package hard-requires litellm, openai, pytest, and several other packages the
tracing and prompt paths never import. uv consumers can drop them:

```toml
[tool.uv]
override-dependencies = [
    "boto3-stubs; sys_platform == 'never'",
    "click; sys_platform == 'never'",
    "litellm; sys_platform == 'never'",
    "openai; sys_platform == 'never'",
    "pytest; sys_platform == 'never'",
    "rapidfuzz; sys_platform == 'never'",
    "tree-sitter; sys_platform == 'never'",
    "tree-sitter-javascript; sys_platform == 'never'",
    "tree-sitter-typescript; sys_platform == 'never'",
    "watchfiles; sys_platform == 'never'",
]
```

Drop `openai` from that list if the application uses the `openai` extra. The overrides belong
in runtime images, not in an environment that runs evaluations: `opik.evaluate` imports
litellm and openai whenever a task or metric raises something other than the `LLMError`
that `ol_llm.evaluation.evaluate` catches. The judge metrics on
`ol_llm.evaluation.judge_model` do not need litellm, and the smoke test scores one, and an
item whose task raised an `LLMError`, in the slimmed install. CI checks this exact list on every change (`python/smoke/`).

Applications that cap how new a dependency may be (`exclude-newer` in uv) should exempt this
package so releases are usable the day they ship:

```toml
[tool.uv.exclude-newer-package]
ol-llm = "0d"
```

## Installing in edxapp

edxapp installs with pip under edx-platform's own pins, so neither the slimming list nor the
overrides above apply there. edx-platform master pins importlib-metadata 10 (`10.2.0` on
2026-11-30), and current litellm releases require `importlib-metadata<9` (checked 1.94.0
through 1.110.2), so pip falls back to an old litellm. Resolving `ol-llm[openai]` with opik
2.3.0 against edx-platform master's `requirements/edx/base.txt` (Python 3.12, 2026-11-30)
picks litellm 1.80.17, which has known advisories (e.g. GHSA-g5ff-637f-6q2m, fixed in
1.95.0).

We accept that exposure (decided 2026-11-30). ol-llm never imports litellm; opik imports it only
in its litellm and crewai integrations and inside its evaluation metrics. With ol-llm installed
under edx-platform's pins, importing opik and every `ol_llm` module leaves litellm out of
`sys.modules` (checked 2026-11-12). The advisories reviewed against 1.80.17 affect the LiteLLM
proxy server (auth bypass, template injection in `/prompts/test`, MCP and SSO endpoints),
which an installed but unused package does not run.

Dismiss a scanner finding on litellm in edxapp as "vulnerable code not in execute path" only
after confirming that the advisory affects proxy-only code and that the edxapp image does not
run the LiteLLM proxy. Review each new advisory on its own rather than dismissing litellm
findings as a class. The basis holds only while nothing in edxapp loads litellm: no evaluation
(`ol_llm.evaluation`, `opik.evaluate`), no LangChain call site built on langchain-litellm's
`ChatLiteLLM` (see [Chat calls on LangChain](#chat-calls-on-langchain)), and no opik litellm
or crewai integration. Check for those before adding any of them to edxapp. Uninstalling
litellm after the install is safe for the same reason.

Revisit when comet-ml/opik#9491 moves opik's hard requirements into an extra, or when
edx-platform moves off importlib-metadata 10.

## Overriding opik's version caps

opik 2.2.139 and later cap each direct dependency at a recent release (`name<=X` in the
package metadata, e.g. `openai<=3.57.0` and `sentry_sdk<=2.75.0` in 2.3.0), and opik
releases move the caps over time. ol-llm pins opik exactly, so an application inherits the
caps of the pinned release until ol-llm bumps opik, which it does once a month. An application that
requires a newer version than a cap fails to resolve (`openai==3.60.0` next to opik 2.3.0 is
unsatisfiable), and one that does not gets the capped version without a warning (sentry-sdk
2.75.0 under opik 2.3.0, with 2.77.0 out).

The block below is for opik 2.3.4, the release ol-llm pins now. Copy it into
`[tool.uv] override-dependencies`. It has one entry for every capped package.

```toml
[tool.uv]
override-dependencies = [
    "boto3-stubs[bedrock-runtime]>=1.34.110",
    "click>=8.4.2,<9",
    "httpx[http2]>=0.28.1,<1",
    "jinja2>=3.1.6,<4",
    "litellm>=1.108.3,<2",
    "openai>=3.31.0,<4",
    "orjson>=3.9.14; platform_python_implementation == 'CPython' and platform_machine in 'x86_64 AMD64 aarch64 arm64 ARM64 i686 x86' and (sys_platform != 'win32' or platform_machine != 'ARM64' or python_version >= '3.11')",
    "pydantic>=2.14,<3",
    "pydantic-settings>=2.14.1,<3",
    "pytest",
    "rapidfuzz>=3.0.0,<4",
    "rich",
    "sentry-sdk>=2.0.0",
    "tenacity>=8.2.3,!=8.4.0,<9.2.0",
    "tqdm>=4.42.1",
    "tree-sitter>=0.23,<1.0; platform_machine != 'aarch64' or sys_platform != 'linux'",
    "tree-sitter-javascript>=0.23,<1.0; platform_machine != 'aarch64' or sys_platform != 'linux'",
    "tree-sitter-typescript>=0.23,<1.0; platform_machine != 'aarch64' or sys_platform != 'linux'",
    "uuid6",
    "watchfiles>=1.0.0,<2",
]
```

The litellm entry replaces opik's own `litellm<1.106` bound as well as its cap. Every litellm
from 1.95 below 1.106 requires `openai<3`, and the `openai` extra requires openai 3, so under
that bound an environment that keeps litellm resolves 1.80.17, which has known advisories (e.g.
GHSA-g5ff-637f-6q2m, fixed in 1.95.0). litellm 1.108 is the first release that accepts
openai 3, and 1.108.3 the first of those that allows filelock 4 (1.108.0 to 1.108.2 require
`filelock<4`, under GHSA-v4x8-3wr5-3wq8). ol-llm's lockfile and its CI use the same override, and its evaluation tests import
litellm.

- Every uv consumer needs the cap overrides, evaluation environments included, which copy the
  whole block because they do not slim (see above). An application on the `openai` extra keeps
  the `openai` cap entry, since it drops `openai` from the slimming list.
- A slimmed runtime image keeps the slimming entry for each package the slimming list drops and
  leaves out that package's cap entry. uv applies both entries when a package has two, so the
  cap entry would install the package the slimming entry drops.
- uv uses an override in place of every requirement on that package from every package in the
  graph, the application's own included, so each entry restates the bounds the rest of the
  graph needs and opik's environment markers, not a bare name, e.g. `"pydantic>=2.14,<3"` keeps
  ol-llm's floor. The block covers ol-llm's own dependencies; before copying it, add the bounds
  the application's other dependencies put on each package in it.
- pip has no equivalent of `override-dependencies`. A pip consumer gets the caps of the pinned
  opik release.

[comet-ml/opik#9491](https://github.com/comet-ml/opik/issues/9491) asks for the caps to move
into an extra. Once a release does that, these overrides can go.
