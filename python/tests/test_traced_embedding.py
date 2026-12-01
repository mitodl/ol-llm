import asyncio
import logging
from collections.abc import Generator
from datetime import date
from decimal import Decimal

import ol_llm.catalog as catalog_module
import opik
import pytest
from conftest import fresh_checks
from ol_llm import (
    Attribution,
    UseCase,
    embed_sync,
    traced_chat,
    traced_embedding,
    traces,
    tracing,
)
from ol_llm.catalog import Catalog, CatalogEntry, load_catalog
from ol_llm.testing import override_embedding_models, tracing_disabled
from ol_llm.trace_destinations.opik_destination import PROJECT_NAME
from ol_llm.tracing import TracingConfig, configure_tracing
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import StatusCode
from pydantic_ai.embeddings.test import TestEmbeddingModel

MODEL = "openai:text-embedding-3-small"

SEARCH = UseCase(app="mit-learn", name="search-query", profile="request", model=MODEL)
ATTRIBUTION = Attribution(user_id="user-1", thread_id="thread-1", run_id="run-1")
VECTORS = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


@pytest.fixture(autouse=True)
def fresh_catalog_checks() -> Generator[None]:
    yield from fresh_checks(traces._model_tags)  # noqa: SLF001


def embed_two(use_case: UseCase = SEARCH, *, input_tokens: int = 7) -> None:
    with traced_embedding(use_case, ["a", "b"], attribution=ATTRIBUTION) as request:
        request.record(VECTORS, input_tokens=input_tokens)


def test_the_root_trace_matches_embeds() -> None:
    with opik.record_traces_locally() as storage:
        embed_two()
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
    assert trace.input == {"texts": ["a", "b"]}
    assert trace.output == {
        "model": MODEL,
        "dimensions": 3,
        "embeddings": 2,
        "input_tokens": 7,
    }


def test_the_span_lands_in_the_root_trace_with_the_reported_usage(
    exported: InMemorySpanExporter,
) -> None:
    with opik.record_traces_locally() as storage:
        embed_two()
        [trace] = storage.trace_trees
    tracing.flush()

    [span] = exported.get_finished_spans()
    attributes = span.attributes or {}
    assert span.name == "embeddings text-embedding-3-small"
    assert attributes["opik.trace_id"] == trace.id
    assert attributes[PROJECT_NAME] == "mit-learn"
    assert attributes["gen_ai.operation.name"] == "embeddings"
    assert attributes["gen_ai.provider.name"] == "openai"
    assert attributes["gen_ai.request.model"] == "text-embedding-3-small"
    assert attributes["gen_ai.response.model"] == "text-embedding-3-small"
    assert attributes["gen_ai.usage.input_tokens"] == 7
    assert attributes["opik.metadata.embedding_dimensions"] == 3
    assert attributes["opik.metadata.inputs_count"] == 2
    assert attributes["inputs"] == '["a", "b"]'
    assert not {"gen_ai.embeddings.dimension.count", "inputs_count"} & attributes.keys()
    assert "embeddings" not in attributes


def test_a_cache_hit_records_no_usage(exported: InMemorySpanExporter) -> None:
    with opik.record_traces_locally() as storage:
        embed_two(input_tokens=0)
        [trace] = storage.trace_trees
    tracing.flush()

    [span] = exported.get_finished_spans()
    assert "gen_ai.usage.input_tokens" not in (span.attributes or {})
    assert (trace.output or {})["input_tokens"] == 0


def test_without_content_neither_the_texts_nor_the_output_are_recorded(
    exported: InMemorySpanExporter,
) -> None:
    tracing.reset()
    configure_tracing(TracingConfig(include_content=False))

    with opik.record_traces_locally() as storage:
        embed_two()
        [trace] = storage.trace_trees
    tracing.flush()

    assert not trace.input
    assert not trace.output
    [span] = exported.get_finished_spans()
    attributes = span.attributes or {}
    assert "inputs" not in attributes
    assert attributes["gen_ai.usage.input_tokens"] == 7


def test_a_use_case_without_trace_content_records_no_texts(
    exported: InMemorySpanExporter,
) -> None:
    assert tracing.include_content()
    private = UseCase(
        app="mit-learn",
        name="answer-embedding",
        profile="batch",
        model=MODEL,
        trace_content=False,
    )

    with opik.record_traces_locally() as storage:
        embed_two(private)
        [trace] = storage.trace_trees
    tracing.flush()

    assert not trace.input
    assert not trace.output
    [span] = exported.get_finished_spans()
    assert "inputs" not in (span.attributes or {})


def test_an_embedding_inside_a_call_without_trace_content_records_no_texts(
    exported: InMemorySpanExporter,
) -> None:
    derivation = UseCase(
        app="mit-learn",
        name="observation-derivation",
        profile="batch",
        model="openai:gpt-4o-mini",
        trace_content=False,
    )

    with opik.record_traces_locally() as storage:
        with traced_chat(derivation, "the learner's answer") as chat:
            embed_two()
            chat.record("an observation")
        [trace] = storage.trace_trees
    tracing.flush()

    assert not trace.input
    assert not trace.output
    assert all(not span.input and not span.output for span in trace.spans)
    [span] = [s for s in exported.get_finished_spans() if s.name.startswith("embed")]
    assert "inputs" not in (span.attributes or {})


def test_embed_inside_a_call_without_trace_content_exports_no_texts(
    exported: InMemorySpanExporter,
) -> None:
    """embed's embedder is built under SEARCH, which keeps content, so PydanticAI's
    span records the texts; the content gate strips them because the span starts
    inside the derivation.
    """
    derivation = UseCase(
        app="mit-learn",
        name="observation-derivation",
        profile="batch",
        model="openai:gpt-4o-mini",
        trace_content=False,
    )

    with override_embedding_models(
        TestEmbeddingModel("text-embedding-3-small", provider_name="openai")
    ):
        embed_sync(SEARCH, ["outside"], input_type="query")
        with traced_chat(derivation, "prompt") as chat:
            embed_sync(SEARCH, ["the learner's answer"], input_type="query")
            chat.record("an observation")
    tracing.flush()

    outside, inside = [
        s for s in exported.get_finished_spans() if s.name.startswith("embeddings")
    ]
    assert "outside" in repr(outside.attributes)
    attributes = inside.attributes or {}
    assert "the learner's answer" not in repr(attributes)
    assert "inputs" not in attributes
    assert "embeddings" not in attributes
    assert attributes["gen_ai.usage.input_tokens"]


def test_the_callers_exception_passes_through_and_is_recorded(
    exported: InMemorySpanExporter,
) -> None:
    class ClientError(Exception):
        pass

    error = ClientError("rate limited")
    with opik.record_traces_locally() as storage:
        with pytest.raises(ClientError) as raised, traced_embedding(SEARCH, ["a"]):
            raise error
        [trace] = storage.trace_trees
    tracing.flush()

    assert raised.value is error
    assert trace.error_info is not None
    assert trace.error_info["exception_type"] == "ClientError"
    [span] = exported.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR


def test_a_block_that_records_nothing_raises() -> None:
    with (
        pytest.raises(ValueError, match="without calling record"),
        traced_embedding(SEARCH, ["a"]),
    ):
        pass


def test_no_texts_is_refused() -> None:
    with (
        pytest.raises(ValueError, match="at least one text"),
        traced_embedding(SEARCH, []),
    ):
        pass


def test_a_request_inside_a_tracked_function_is_a_span_of_its_trace(
    exported: InMemorySpanExporter,
) -> None:
    @opik.track(project_name="mit-learn-search")
    def handler() -> None:
        embed_two()

    with opik.record_traces_locally() as storage:
        handler()
        [trace] = storage.trace_trees
        [root] = storage.span_trees
    tracing.flush()

    assert trace.name == "handler"
    assert "use_case:search-query" in (trace.tags or [])
    assert [span.name for span in root.spans] == ["search-query"]
    [span] = exported.get_finished_spans()
    assert (span.attributes or {})[PROJECT_NAME] == "mit-learn-search"


def test_it_works_around_an_awaited_call(exported: InMemorySpanExporter) -> None:
    async def request() -> None:
        with traced_embedding(SEARCH, ["a"]) as traced:
            await asyncio.sleep(0)
            traced.record([[1.0]], input_tokens=1)

    with opik.record_traces_locally() as storage:
        asyncio.run(request())
        [trace] = storage.trace_trees
    tracing.flush()

    [span] = exported.get_finished_spans()
    assert (span.attributes or {})["opik.trace_id"] == trace.id


def test_with_tracing_off_nothing_is_recorded(exported: InMemorySpanExporter) -> None:
    tracing.reset()
    configure_tracing(TracingConfig(enabled=False))

    with opik.record_traces_locally() as storage:
        embed_two()
        traces = storage.trace_trees

    assert traces == []
    assert exported.get_finished_spans() == ()


def test_with_tracing_disabled_at_runtime_nothing_is_recorded(
    exported: InMemorySpanExporter,
) -> None:
    with opik.record_traces_locally() as storage, tracing_disabled():
        embed_two()
        traces = storage.trace_trees
    tracing.flush()

    assert traces == []
    assert exported.get_finished_spans() == ()


def test_a_chat_model_is_refused() -> None:
    chat = UseCase(app="a", name="b", profile="batch", model="openai:gpt-4o-mini")

    with pytest.raises(ValueError, match="kind 'chat'"):
        embed_two(chat)


def test_fallback_models_are_refused() -> None:
    with_fallback = UseCase(
        app="a",
        name="b",
        profile="batch",
        model=MODEL,
        fallback_models=("azure:text-embedding-3-small",),
    )

    with pytest.raises(ValueError, match="not comparable"):
        embed_two(with_fallback)


def test_a_retired_model_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    retired = CatalogEntry(
        id="openai:text-embedding-ada-001",
        kind="embedding",
        dimensions=1024,
        status="retired",
        input_usd_per_mtok=Decimal("0.1"),
        output_usd_per_mtok=Decimal(0),
    )
    catalog = Catalog({**load_catalog().entries, retired.id: retired})
    monkeypatch.setattr(catalog_module, "load_catalog", lambda: catalog)

    with pytest.raises(ValueError, match="retired"):
        embed_two(UseCase(app="a", name="b", profile="batch", model=retired.id))


def test_an_unlisted_model_is_traced_tagged_and_warned_about(
    caplog: pytest.LogCaptureFixture,
) -> None:
    unlisted = UseCase(
        app="a", name="b", profile="batch", model="openai:text-embedding-ada-002"
    )

    with opik.record_traces_locally() as storage:
        embed_two(unlisted)
        [trace] = storage.trace_trees

    assert "model_status:uncataloged" in (trace.tags or [])
    assert "the model catalog does not list" in caplog.text


def test_the_root_trace_and_span_match_embeds(exported: InMemorySpanExporter) -> None:
    with (
        override_embedding_models(
            TestEmbeddingModel("text-embedding-3-small", provider_name="openai")
        ),
        opik.record_traces_locally() as storage,
    ):
        result = embed_sync(SEARCH, ["a"], input_type="query", attribution=ATTRIBUTION)
        with traced_embedding(SEARCH, ["a"], attribution=ATTRIBUTION) as request:
            request.record(result.embeddings, input_tokens=result.usage.input_tokens)
        embedded, traced = storage.trace_trees
    tracing.flush()

    def fields(trace: object) -> tuple[object, ...]:
        names = ("name", "project_name", "thread_id", "tags", "metadata")
        return (*(getattr(trace, name) for name in names), trace.input, trace.output)  # type: ignore[attr-defined]

    assert fields(traced) == fields(embedded)
    embed_span, traced_span = exported.get_finished_spans()
    shared = (
        "gen_ai.operation.name",
        "gen_ai.provider.name",
        "gen_ai.request.model",
        "gen_ai.response.model",
        "gen_ai.usage.input_tokens",
        "opik.metadata.embedding_dimensions",
        "opik.metadata.inputs_count",
        "inputs",
        PROJECT_NAME,
    )
    assert traced_span.name == embed_span.name
    embed_attributes = embed_span.attributes or {}
    traced_attributes = traced_span.attributes or {}
    assert {key: traced_attributes.get(key) for key in shared} == {
        key: embed_attributes.get(key) for key in shared
    }


def test_a_single_text_is_one_input() -> None:
    with opik.record_traces_locally() as storage:
        with traced_embedding(SEARCH, "a query") as request:
            request.record([[1.0]], input_tokens=2)
        [trace] = storage.trace_trees

    assert request.texts == ["a query"]
    assert trace.input == {"texts": ["a query"]}


def test_without_content_an_error_keeps_only_its_type(
    exported: InMemorySpanExporter,
) -> None:
    tracing.reset()
    configure_tracing(TracingConfig(include_content=False))

    with opik.record_traces_locally() as storage:
        with pytest.raises(RuntimeError), traced_embedding(SEARCH, ["a"]):
            raise RuntimeError("the provider echoed: secret text")  # noqa: EM101, TRY003
        [trace] = storage.trace_trees
    tracing.flush()

    assert trace.error_info is not None
    assert trace.error_info["exception_type"] == "RuntimeError"
    assert trace.error_info.get("message") is None
    assert "secret text" not in trace.error_info["traceback"]
    assert "test_traced_embedding.py" in trace.error_info["traceback"]
    [span] = exported.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.status.description is None
    [event] = span.events
    assert dict(event.attributes or {}) == {
        "exception.type": "RuntimeError",
        "exception.escaped": "False",
    }


def test_with_content_an_error_is_described(exported: InMemorySpanExporter) -> None:
    with pytest.raises(RuntimeError), traced_embedding(SEARCH, ["a"]):
        raise RuntimeError("rate limited")  # noqa: EM101, TRY003
    tracing.flush()

    [span] = exported.get_finished_spans()
    assert span.status.description == "RuntimeError: rate limited"
    [event] = span.events
    assert (event.attributes or {})["exception.message"] == "rate limited"


def test_a_deprecated_model_is_traced_tagged_and_warned_about(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    deprecated = CatalogEntry(
        id="openai:text-embedding-old",
        kind="embedding",
        dimensions=1024,
        status="deprecated",
        retires_on=date(2027, 1, 1),
        input_usd_per_mtok=Decimal("0.1"),
        output_usd_per_mtok=Decimal(0),
    )
    catalog = Catalog({**load_catalog().entries, deprecated.id: deprecated})
    monkeypatch.setattr(catalog_module, "load_catalog", lambda: catalog)

    with opik.record_traces_locally() as storage:
        embed_two(UseCase(app="a", name="b", profile="batch", model=deprecated.id))
        [trace] = storage.trace_trees

    assert "model_status:deprecated" in (trace.tags or [])
    assert "2027-01-01" in caplog.text


def test_an_unlisted_model_warns_once_per_use_case(
    caplog: pytest.LogCaptureFixture,
) -> None:
    unlisted = UseCase(
        app="a", name="b", profile="batch", model="openai:text-embedding-ada-002"
    )

    with caplog.at_level(logging.WARNING, logger="ol_llm.catalog"):
        embed_two(unlisted)
        embed_two(unlisted)

    assert caplog.text.count("does not list") == 1


def test_a_route_that_falls_back_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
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
        embed_two(UseCase(app="a", name="b", profile="batch", model=routed.id))
