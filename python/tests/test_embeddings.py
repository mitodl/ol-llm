import asyncio
import gc
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import Any

import ol_llm.catalog as catalog_module
import ol_llm.settings as settings_module
import opik
import pytest
from botocore.exceptions import ReadTimeoutError
from conftest import assert_error_kept_without_content, runner_loop
from ol_llm import (
    Attribution,
    EmbedResult,
    LLMContentFiltered,
    LLMInvalidOutput,
    LLMRateLimited,
    LLMRejected,
    LLMUnavailable,
    Settings,
    UseCase,
    configure,
    embed,
    embed_sync,
    embeddings,
    tracing,
)
from ol_llm.catalog import (
    CHECKED_USE_CASES_MAX,
    UNCATALOGED_USE_CASES_MAX,
    Catalog,
    CatalogEntry,
    UseCaseCache,
    is_cataloged_embedder,
    load_catalog,
)
from ol_llm.embeddings import PolicyEmbeddingModel, build_embedder, shared_embedder
from ol_llm.settings import GatewayRoute
from ol_llm.testing import override_embedding_models, tracing_disabled
from ol_llm.trace_attributes import DEPLOYMENT_ENVIRONMENT_NAME
from ol_llm.trace_destinations.opik_destination import PROJECT_NAME
from ol_llm.tracing import TracingConfig, configure_tracing
from opentelemetry.sdk.trace import Tracer, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from pydantic_ai.embeddings import Embedder, EmbeddingResult, EmbeddingSettings
from pydantic_ai.embeddings.result import EmbedInputType
from pydantic_ai.embeddings.test import TestEmbeddingModel
from pydantic_ai.exceptions import (
    ContentFilterError,
    ModelHTTPError,
    UnexpectedModelBehavior,
)
from pydantic_ai.models.instrumented import InstrumentationSettings

MODEL = "openai:text-embedding-3-small"

SEARCH = UseCase(app="mit-learn", name="search-query", profile="request", model=MODEL)
ATTRIBUTION = Attribution(user_id="user-1", thread_id="thread-1", run_id="run-1")
# A provider error body that quotes the request.
ECHO = "echoed: the learner's query"


class Scripted(TestEmbeddingModel):
    """Raises each scripted failure in turn, then embeds like TestEmbeddingModel."""

    def __init__(self, *failures: Exception) -> None:
        super().__init__(model_name="text-embedding-3-small", provider_name="openai")
        self.failures = list(failures)
        self.calls = 0

    async def embed(
        self,
        inputs: str | Sequence[str],
        *,
        input_type: EmbedInputType,
        settings: EmbeddingSettings | None = None,
    ) -> EmbeddingResult:
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return await super().embed(inputs, input_type=input_type, settings=settings)


class Short(TestEmbeddingModel):
    """Drops the last vector, as Google's model does for an empty one."""

    async def embed(
        self,
        inputs: str | Sequence[str],
        *,
        input_type: EmbedInputType,
        settings: EmbeddingSettings | None = None,
    ) -> EmbeddingResult:
        result = await super().embed(inputs, input_type=input_type, settings=settings)
        result.embeddings = result.embeddings[:-1]
        return result


class Replying(TestEmbeddingModel):
    """Returns the given vectors in place of the ones it computed."""

    def __init__(self, vectors: list[list[float]]) -> None:
        super().__init__()
        self.vectors = vectors

    async def embed(
        self,
        inputs: str | Sequence[str],
        *,
        input_type: EmbedInputType,
        settings: EmbeddingSettings | None = None,
    ) -> EmbeddingResult:
        result = await super().embed(inputs, input_type=input_type, settings=settings)
        result.embeddings = self.vectors
        return result


def http_error(status: int, body: str = "provider said no") -> ModelHTTPError:
    return ModelHTTPError(status, "text-embedding-3-small", body=body)


def embed_async(*args: Any, **kwargs: Any) -> EmbedResult:  # noqa: ANN401
    return asyncio.run(embed(*args, **kwargs))


ENTRIES = [embed_sync, embed_async]


def embed_with(
    model: Any,  # noqa: ANN401
    texts: str | Sequence[str] = ("text",),
    *,
    entry: Callable[..., EmbedResult] = embed_sync,
    input_type: EmbedInputType = "document",
    **kwargs: Any,  # noqa: ANN401
) -> EmbedResult:
    with override_embedding_models(model):
        return entry(SEARCH, texts, input_type=input_type, **kwargs)


@pytest.mark.parametrize("entry", ENTRIES)
def test_embed_returns_the_vectors_model_and_dimension(
    entry: Callable[..., EmbedResult],
) -> None:
    result = embed_with(
        TestEmbeddingModel(dimensions=8), ["one text", "two"], entry=entry
    )

    assert len(result.embeddings) == 2
    assert result.model == MODEL
    assert result.dimensions == 8
    assert result.usage.input_tokens > 0


def test_a_single_text_is_one_input() -> None:
    result = embed_with(TestEmbeddingModel(), "a query", input_type="query")

    assert len(result.embeddings) == 1


def test_no_texts_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one text"):
        embed_with(TestEmbeddingModel(), [])


def test_requested_dimensions_reach_the_model() -> None:
    model = TestEmbeddingModel(dimensions=1536)

    result = embed_with(model, dimensions=256)

    assert result.dimensions == 256
    assert model.last_settings == {"dimensions": 256}


@pytest.mark.usefixtures("provider_env")
def test_the_embedder_is_built_once_per_use_case_and_dimensions() -> None:
    first = shared_embedder(SEARCH)

    assert shared_embedder(SEARCH) is first
    assert shared_embedder(SEARCH, 256) is not first
    assert shared_embedder(SEARCH, 256) is shared_embedder(SEARCH, 256)


@pytest.mark.usefixtures("provider_env")
def test_first_calls_on_several_threads_build_the_embedder_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[object] = []
    build = embeddings.build_embedder

    def slow_build(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        # Long enough that every thread misses an empty cache without the lock.
        time.sleep(0.05)
        embedder = build(*args, **kwargs)
        built.append(embedder)
        return embedder

    monkeypatch.setattr(embeddings, "build_embedder", slow_build)
    start = threading.Barrier(4)
    found: list[object] = []

    def first_call() -> None:
        start.wait()
        found.append(shared_embedder(SEARCH))

    threads = [threading.Thread(target=first_call) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert len(built) == 1
    assert found == built * 4


def test_uncataloged_use_cases_never_evict_a_cataloged_embedder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller cycling unlisted model ids can't push out the app's own use cases"""
    fresh = UseCaseCache(is_cataloged_embedder)
    monkeypatch.setattr(embeddings, "_shared_embedders", fresh)
    monkeypatch.setattr(embeddings, "build_embedder", lambda *_, **__: object())
    cataloged = shared_embedder(SEARCH)

    for n in range(CHECKED_USE_CASES_MAX + 1):
        shared_embedder(
            UseCase(
                app="mit-learn",
                name="search-query",
                profile="request",
                model=f"openai:unlisted-{n}",
            )
        )

    assert shared_embedder(SEARCH) is cataloged
    assert fresh.sizes() == (1, UNCATALOGED_USE_CASES_MAX)


def test_request_dimensions_never_evict_a_cataloged_embedder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller cycling vector lengths can't push out the app's own embedders"""
    monkeypatch.setattr(embeddings, "build_embedder", lambda *_, **__: object())
    embeddings._shared_embedders.clear()  # noqa: SLF001
    try:
        cataloged = shared_embedder(SEARCH)
        for dimensions in range(1, CHECKED_USE_CASES_MAX + 2):
            shared_embedder(SEARCH, dimensions)

        assert shared_embedder(SEARCH) is cataloged
        assert embeddings._shared_embedders.sizes() == (  # noqa: SLF001
            1,
            UNCATALOGED_USE_CASES_MAX,
        )
        listed = load_catalog().get(MODEL)
        assert listed is not None
        shared_embedder(SEARCH, listed.dimensions)
        assert embeddings._shared_embedders.sizes()[0] == 2  # noqa: SLF001
    finally:
        embeddings._shared_embedders.clear()  # noqa: SLF001


@pytest.mark.usefixtures("provider_env")
def test_the_embedder_is_rebuilt_when_the_settings_change() -> None:
    first = shared_embedder(SEARCH)
    configure(Settings(environment="qa"))

    assert shared_embedder(SEARCH) is not first


@pytest.mark.usefixtures("provider_env")
def test_an_override_bypasses_the_cache() -> None:
    cached = shared_embedder(SEARCH)

    with override_embedding_models(TestEmbeddingModel()):
        inside = shared_embedder(SEARCH)
        assert shared_embedder(SEARCH) is not inside
    assert inside is not cached
    assert shared_embedder(SEARCH) is cached


@pytest.mark.usefixtures("provider_env")
def test_each_event_loop_gets_its_own_provider_embedding_model() -> None:
    model = build_embedder(SEARCH).model
    assert isinstance(model, PolicyEmbeddingModel)

    async def loop_model() -> object:
        return model._loop_model()  # noqa: SLF001

    first, second = (asyncio.run(loop_model()) for _ in range(2))

    assert first is not second


@pytest.mark.parametrize("entry", ENTRIES)
def test_the_root_trace_carries_the_attribution_fields(
    entry: Callable[..., EmbedResult],
) -> None:
    with opik.record_traces_locally() as storage:
        embed_with(
            TestEmbeddingModel(dimensions=8),
            ["a query"],
            entry=entry,
            input_type="query",
            attribution=ATTRIBUTION,
        )
        [trace] = storage.trace_trees

    assert trace.name == "search-query"
    assert trace.project_name == "mit-learn"
    assert trace.thread_id == "thread-1"
    assert sorted(trace.tags or []) == [
        "app:mit-learn",
        "env:ci",
        "use_case:search-query",
    ]
    assert trace.metadata is not None
    assert {k: trace.metadata[k] for k in ("use_case", "user_id", "run_id")} == {
        "use_case": "search-query",
        "user_id": "user-1",
        "run_id": "run-1",
    }
    assert trace.input == {"texts": ["a query"]}
    assert trace.output == {
        "model": MODEL,
        "dimensions": 8,
        "embeddings": 1,
        "input_tokens": 2,
    }


def test_the_embedding_span_lands_in_the_root_trace_with_its_usage(
    exported: InMemorySpanExporter,
) -> None:
    with opik.record_traces_locally() as storage:
        result = embed_with(TestEmbeddingModel("text-embedding-3-small"))
        [trace] = storage.trace_trees
    tracing.flush()

    [span] = exported.get_finished_spans()
    attributes = span.attributes or {}
    assert span.name == "embeddings text-embedding-3-small"
    assert attributes["opik.trace_id"] == trace.id
    assert attributes[PROJECT_NAME] == "mit-learn"
    assert attributes["gen_ai.usage.input_tokens"] == result.usage.input_tokens


def test_an_embedding_inside_a_tracked_function_is_a_span_of_its_trace(
    exported: InMemorySpanExporter,
) -> None:
    @opik.track(project_name="ol-data-platform")
    def handler() -> None:
        embed_with(TestEmbeddingModel())

    with opik.record_traces_locally() as storage:
        handler()
        [trace] = storage.trace_trees
        [root] = storage.span_trees
    tracing.flush()

    assert trace.name == "handler"
    assert "use_case:search-query" in (trace.tags or [])
    assert [span.name for span in root.spans] == ["search-query"]
    [span] = exported.get_finished_spans()
    assert (span.attributes or {})[PROJECT_NAME] == "ol-data-platform"


def test_with_tracing_off_nothing_is_recorded(exported: InMemorySpanExporter) -> None:
    tracing.reset()
    configure_tracing(TracingConfig(enabled=False))

    with opik.record_traces_locally() as storage:
        embed_with(TestEmbeddingModel())
        traces = storage.trace_trees

    assert traces == []
    with override_embedding_models(TestEmbeddingModel()):
        assert build_embedder(SEARCH).instrument is False
    assert exported.get_finished_spans() == ()


def test_explicit_settings_name_the_environment_without_configured_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings_module, "_settings", None)

    with override_embedding_models(TestEmbeddingModel()):
        embedder = build_embedder(SEARCH, settings=Settings(environment="qa"))

    assert isinstance(embedder.instrument, InstrumentationSettings)
    tracer = embedder.instrument.tracer
    assert isinstance(tracer, Tracer)
    assert tracer.resource.attributes[DEPLOYMENT_ENVIRONMENT_NAME] == "qa"


def test_with_tracing_off_global_instrumentation_records_nothing() -> None:
    tracing.reset()
    configure_tracing(TracingConfig(enabled=False))
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    Embedder.instrument_all(InstrumentationSettings(tracer_provider=provider))
    try:
        embed_with(TestEmbeddingModel())
    finally:
        Embedder.instrument_all(False)  # noqa: FBT003

    assert exporter.get_finished_spans() == ()


def test_with_tracing_disabled_at_runtime_nothing_is_recorded(
    exported: InMemorySpanExporter,
) -> None:
    with opik.record_traces_locally() as storage, tracing_disabled():
        embed_with(TestEmbeddingModel())
        traces = storage.trace_trees
    tracing.flush()

    assert traces == []
    assert exported.get_finished_spans() == ()


def test_a_rate_limit_is_retried(sleeps: list[float]) -> None:
    model = Scripted(http_error(429))

    result = embed_with(model)

    assert result.dimensions == 8
    assert model.calls == 2
    assert len(sleeps) == 1


def test_an_outage_spends_the_retries_and_raises_unavailable() -> None:
    model = Scripted(*(http_error(503) for _ in range(5)))

    with opik.record_traces_locally() as storage:
        with pytest.raises(LLMUnavailable) as caught:
            embed_with(model)
        [trace] = storage.trace_trees

    assert model.calls == 3
    assert caught.value.use_case == "search-query"
    assert caught.value.model == MODEL
    assert isinstance(caught.value.__cause__, ModelHTTPError)
    assert trace.error_info is not None
    assert trace.error_info["exception_type"] == "LLMUnavailable"


def test_a_rejected_request_is_not_retried() -> None:
    model = Scripted(http_error(400))

    with pytest.raises(LLMRejected):
        embed_with(model, entry=embed_async)

    assert model.calls == 1


class Counting(TestEmbeddingModel):
    """Raises each scripted failure in turn, then counts one token per text."""

    def __init__(self, *failures: Exception) -> None:
        super().__init__()
        self.failures = list(failures)
        self.counts = 0

    async def count_tokens(self, text: str) -> int:  # noqa: ARG002
        self.counts += 1
        if self.failures:
            raise self.failures.pop(0)
        return 1


def count_with(model: Counting) -> int:
    with override_embedding_models(model):
        policy_model = build_embedder(SEARCH).model
    assert isinstance(policy_model, PolicyEmbeddingModel)
    return asyncio.run(policy_model.count_tokens("the learner's query"))


def test_a_rate_limited_count_is_retried(sleeps: list[float]) -> None:
    model = Counting(http_error(429))

    assert count_with(model) == 1
    assert model.counts == 2
    assert len(sleeps) == 1


def test_a_rejected_count_is_classified_and_not_retried() -> None:
    model = Counting(http_error(401))

    with pytest.raises(LLMRejected) as caught:
        count_with(model)

    assert caught.value.model == MODEL
    assert isinstance(caught.value.__cause__, ModelHTTPError)
    assert model.counts == 1


@pytest.mark.parametrize("entry", ENTRIES)
def test_without_content_a_failure_keeps_only_its_type_and_frames(
    entry: Callable[..., EmbedResult], exported: InMemorySpanExporter
) -> None:
    tracing.reset()
    configure_tracing(TracingConfig(include_content=False))

    with opik.record_traces_locally() as storage:
        with pytest.raises(LLMRejected):
            embed_with(Scripted(http_error(400, ECHO)), entry=entry)
        [trace] = storage.trace_trees
    tracing.flush()

    assert trace.error_info is not None
    assert trace.error_info["exception_type"] == "LLMRejected"
    assert_error_kept_without_content(trace, exported.get_finished_spans(), ECHO)


def test_a_raw_botocore_timeout_is_unavailable() -> None:
    # Bedrock's embedding model lets botocore's transport errors through raw.
    model = Scripted(ReadTimeoutError(endpoint_url="http://bedrock"))

    embed_with(model)

    assert model.calls == 2


@pytest.mark.parametrize(
    ("failures", "error", "calls"),
    [
        # Titan sends one request per text and raises its failures as a group.
        ((ExceptionGroup("titan", [http_error(429)]),) * 3, LLMRateLimited, 3),
        # Only retryable members: the first one decides.
        (
            (ExceptionGroup("titan", [http_error(503), http_error(429)]),) * 3,
            LLMUnavailable,
            3,
        ),
        (
            (ExceptionGroup("titan", [http_error(429), http_error(400)]),),
            LLMRejected,
            1,
        ),
    ],
)
def test_an_exception_group_is_classified_by_its_members(
    failures: tuple[Exception, ...], error: type[Exception], calls: int
) -> None:
    model = Scripted(*failures)

    with pytest.raises(error) as caught:
        embed_with(model, ["one", "two"])

    assert model.calls == calls
    assert isinstance(caught.value.__cause__, ExceptionGroup)


def test_a_group_with_an_unclassified_member_is_not_replaced() -> None:
    model = Scripted(ExceptionGroup("titan", [http_error(429), RuntimeError("bug")]))

    with pytest.raises(ExceptionGroup):
        embed_with(model)

    assert model.calls == 1


@pytest.mark.parametrize(
    "failure",
    [
        UnexpectedModelBehavior("no embeddings field"),
        KeyError("embedding"),
        # Titan and Nova read each text's response inside a task group.
        ExceptionGroup("titan", [KeyError("embedding")]),
        ExceptionGroup("nova", [UnexpectedModelBehavior("no embedding field")]),
        ExceptionGroup("titan", [http_error(429), KeyError("embedding")]),
    ],
    ids=["unexpected", "key-error", "titan", "nova", "mixed"],
)
def test_a_malformed_response_raises_invalid_output(failure: Exception) -> None:
    model = Scripted(failure)

    with pytest.raises(LLMInvalidOutput) as caught:
        embed_with(model, ["one", "two"])

    assert model.calls == 1
    assert caught.value.model == MODEL
    assert isinstance(caught.value.__cause__, UnexpectedModelBehavior)
    assert caught.value.__cause__.__cause__ is failure


@pytest.mark.parametrize(
    "failure",
    [
        ContentFilterError("blocked"),
        ExceptionGroup("titan", [http_error(429), ContentFilterError("blocked")]),
    ],
    ids=["direct", "grouped"],
)
def test_a_filtered_response_raises_content_filtered(failure: Exception) -> None:
    model = Scripted(failure)

    with pytest.raises(LLMContentFiltered) as caught:
        embed_with(model, ["one", "two"])

    assert model.calls == 1
    assert caught.value.__cause__ is not None
    assert caught.value.__cause__.__cause__ is failure


@pytest.mark.parametrize(
    "vectors",
    [[[]], [[0.1, 0.2], [0.3]]],
    ids=["empty", "ragged"],
)
def test_vectors_of_no_or_unequal_length_raise_invalid_output(
    vectors: list[list[float]],
) -> None:
    texts = ["text"] * len(vectors)

    with pytest.raises(LLMInvalidOutput, match="vectors of length"):
        embed_with(Replying(vectors), texts)


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_missing_vector_raises_invalid_output(
    entry: Callable[..., EmbedResult],
) -> None:
    with pytest.raises(LLMInvalidOutput, match="1 vectors for 2 texts"):
        embed_with(Short(), ["one", "two"], entry=entry)


@pytest.mark.parametrize(
    ("model_id", "attribution", "sent"),
    [
        (MODEL, ATTRIBUTION, {"extra_body": {"user": "user-1"}}),
        (
            "azure:text-embedding-3-large",
            ATTRIBUTION,
            {"extra_body": {"user": "user-1"}},
        ),
        (MODEL, Attribution(run_id="run-1"), None),
        ("bedrock:amazon.titan-embed-text-v2:0", ATTRIBUTION, None),
    ],
)
def test_the_user_id_reaches_providers_with_a_user_field(
    model_id: str, attribution: Attribution, sent: dict[str, Any] | None
) -> None:
    model = TestEmbeddingModel()
    use_case = UseCase(
        app="mit-learn", name="search", profile="request", model=model_id
    )

    with override_embedding_models(model):
        embed_sync(use_case, ["q"], input_type="query", attribution=attribution)

    assert model.last_settings == (sent or {})


def test_embed_refuses_a_chat_model() -> None:
    chat = UseCase(app="a", name="b", profile="request", model="openai:gpt-4o-mini")

    with pytest.raises(ValueError, match="kind 'chat', not 'embedding'"):
        embed_sync(chat, ["text"], input_type="query")


def test_an_unlisted_model_embeds_and_tags_its_trace(
    caplog: pytest.LogCaptureFixture,
) -> None:
    unlisted = UseCase(
        app="a", name="b", profile="batch", model="openai:text-embedding-ada-002"
    )

    with (
        override_embedding_models(TestEmbeddingModel(dimensions=8)),
        opik.record_traces_locally() as storage,
    ):
        result = embed_sync(unlisted, ["text"], input_type="document")
        [trace] = storage.trace_trees

    assert result.dimensions == 8
    assert "model_status:uncataloged" in (trace.tags or [])
    assert "the model catalog does not list" in caplog.text


def test_build_embedder_refuses_fallback_models() -> None:
    with_fallback = UseCase(
        app="a",
        name="b",
        profile="batch",
        model=MODEL,
        fallback_models=("azure:text-embedding-3-small",),
    )

    with pytest.raises(ValueError, match="not comparable"):
        build_embedder(with_fallback)


def test_build_embedder_refuses_a_route_that_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    routed = CatalogEntry(
        id="openai:text-embedding-3-large",
        kind="embedding",
        dimensions=3072,
        route="gateway",
        route_falls_back=True,
        input_usd_per_mtok=Decimal("0.13"),
        output_usd_per_mtok=Decimal(0),
    )
    catalog = Catalog({**load_catalog().entries, routed.id: routed})
    monkeypatch.setattr(catalog_module, "load_catalog", lambda: catalog)

    with pytest.raises(ValueError, match="route falls back"):
        build_embedder(UseCase(app="a", name="b", profile="batch", model=routed.id))


def test_build_embedder_refuses_a_provider_it_does_not_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cohere = CatalogEntry(
        id="cohere:embed-v4.0",
        kind="embedding",
        dimensions=1536,
        input_usd_per_mtok=Decimal("0.12"),
        output_usd_per_mtok=Decimal(0),
    )
    catalog = Catalog({**load_catalog().entries, cohere.id: cohere})
    monkeypatch.setattr(catalog_module, "load_catalog", lambda: catalog)

    with pytest.raises(ValueError, match="does not build 'cohere' embedding"):
        build_embedder(UseCase(app="a", name="b", profile="batch", model=cohere.id))


def test_the_embedder_model_carries_the_policy() -> None:
    with override_embedding_models(TestEmbeddingModel()):
        model = build_embedder(SEARCH).model

    assert isinstance(model, PolicyEmbeddingModel)
    assert model.catalog_entry is load_catalog().entries[MODEL]
    assert model.policy.max_retries == 2


# A real OpenAI client against a local server that keeps connections alive, so a
# second call reuses the first call's pooled connection.


@pytest.fixture
def real_client(keepalive_url: str) -> None:
    route = GatewayRoute(base_url=f"{keepalive_url}/v1", api_key="app-key")
    configure(Settings(environment="ci", gateway_routes={"openai": route}))


@pytest.mark.usefixtures("real_client")
def test_embed_sync_works_from_several_threads() -> None:
    dimensions: list[int] = []
    errors: list[BaseException] = []

    def call() -> None:
        try:
            result = embed_sync(SEARCH, ["hi"], input_type="query")
            dimensions.append(result.dimensions)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    for _ in range(2):
        thread = threading.Thread(target=call)
        thread.start()
        thread.join()

    assert errors == []
    assert dimensions == [3, 3]


@pytest.mark.usefixtures("real_client")
def test_a_finished_threads_loop_is_released() -> None:
    loops: list[weakref.ref[asyncio.AbstractEventLoop]] = []

    def call() -> None:
        embed_sync(SEARCH, ["hi"], input_type="query")
        loops.append(weakref.ref(runner_loop()))

    thread = threading.Thread(target=call)
    thread.start()
    thread.join()
    gc.collect()

    assert loops[0]() is None


@pytest.mark.usefixtures("real_client")
def test_embed_works_under_successive_event_loops() -> None:
    results = [asyncio.run(embed(SEARCH, ["hi"], input_type="query")) for _ in range(2)]

    assert [result.dimensions for result in results] == [3, 3]
