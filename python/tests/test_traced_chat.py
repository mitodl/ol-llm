import asyncio
import dataclasses
import logging
import threading
from collections.abc import AsyncIterator, Callable, Generator, Iterator, Mapping
from datetime import date
from decimal import Decimal
from typing import Any

import ol_llm.catalog as catalog_module
import ol_llm.trace_destinations.opik_destination as opik_destination_module
import ol_llm.trace_destinations.opik_langchain as langchain_module
import opik
import pytest
from conftest import PromptLibrary, fresh_checks, opik_context_is_empty
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from ol_llm import (
    Attribution,
    ManagedPrompt,
    TextTemplate,
    TraceRef,
    UseCase,
    check_chat_model,
    get_prompt,
    run_sync,
    traced_chat,
    tracing,
)
from ol_llm.catalog import Catalog, CatalogEntry, load_catalog
from ol_llm.models import build_agent, override_models
from ol_llm.testing import tracing_disabled
from ol_llm.trace_destinations.opik_langchain import (
    CUT_OFF_METADATA_KEY,
    GRAPH_METADATA_KEY,
)
from ol_llm.tracing import TracingConfig, configure_tracing
from opik.message_processing.emulation.models import SpanModel, TraceModel
from pydantic_ai.models.test import TestModel

TUTOR = UseCase(
    app="learn-ai", name="tutor", profile="request", model="openai:gpt-4o-mini"
)
ATTRIBUTION = Attribution(user_id="user-1", thread_id="thread-1")
USAGE = UsageMetadata(
    input_tokens=12,
    output_tokens=5,
    total_tokens=17,
    input_token_details={"cache_read": 4},
    output_token_details={"reasoning": 2},
)
OPENAI_USAGE = {
    "prompt_tokens": 12,
    "completion_tokens": 5,
    "total_tokens": 17,
    "original_usage.prompt_tokens": 12,
    "original_usage.completion_tokens": 5,
    "original_usage.total_tokens": 17,
    "original_usage.prompt_tokens_details.cached_tokens": 4,
    "original_usage.completion_tokens_details.reasoning_tokens": 2,
}


class ProviderError(Exception):
    pass


class Replies(BaseChatModel):
    """A chat model that answers ``reply`` and reports ``usage``, as ChatLiteLLM does.

    Its serialized form names no provider, so Opik's own extractors find no usage.
    """

    reply: str = "pong"
    usage: UsageMetadata | None = USAGE
    error: str | None = None

    @property
    def _llm_type(self) -> str:
        return "replies"

    def _generate(
        self,
        messages: list[BaseMessage],  # noqa: ARG002
        stop: list[str] | None = None,  # noqa: ARG002
        run_manager: CallbackManagerForLLMRun | None = None,  # noqa: ARG002
        **kwargs: Any,  # noqa: ANN401, ARG002
    ) -> ChatResult:
        if self.error is not None:
            raise ProviderError(self.error)
        message = AIMessage(content=self.reply, usage_metadata=self.usage)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],  # noqa: ARG002
        stop: list[str] | None = None,  # noqa: ARG002
        run_manager: CallbackManagerForLLMRun | None = None,  # noqa: ARG002
        **kwargs: Any,  # noqa: ANN401, ARG002
    ) -> Iterator[ChatGenerationChunk]:
        for word in self.reply.split():
            yield ChatGenerationChunk(message=AIMessageChunk(content=word))
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="", usage_metadata=self.usage)
        )

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,  # noqa: ARG002
        **kwargs: Any,  # noqa: ANN401
    ) -> AsyncIterator[ChatGenerationChunk]:
        for chunk in self._stream(messages, stop, **kwargs):
            await asyncio.sleep(0)
            yield chunk


class Choices(Replies):
    """A chat model that answers with two choices, each carrying the response's usage.

    As langchain-openai and ChatLiteLLM do for a request with ``n=2``.
    """

    def _generate(
        self,
        messages: list[BaseMessage],  # noqa: ARG002
        stop: list[str] | None = None,  # noqa: ARG002
        run_manager: CallbackManagerForLLMRun | None = None,  # noqa: ARG002
        **kwargs: Any,  # noqa: ANN401, ARG002
    ) -> ChatResult:
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(content=reply, usage_metadata=self.usage)
                )
                for reply in ("pong", "pang")
            ]
        )


class Stalls(Replies):
    """A chat model that streams its first word, then waits until it is cancelled."""

    async def _astream(
        self,
        messages: list[BaseMessage],  # noqa: ARG002
        stop: list[str] | None = None,  # noqa: ARG002
        run_manager: AsyncCallbackManagerForLLMRun | None = None,  # noqa: ARG002
        **kwargs: Any,  # noqa: ANN401, ARG002
    ) -> AsyncIterator[ChatGenerationChunk]:
        yield ChatGenerationChunk(message=AIMessageChunk(content=self.reply))
        await asyncio.Event().wait()


@pytest.fixture(autouse=True)
def fresh_catalog_checks() -> Generator[None]:
    yield from fresh_checks(check_chat_model)


def agent_graph(model: BaseChatModel) -> RunnableLambda[str, str]:
    """A one-node agent: the node calls the model, as a LangGraph node does."""

    def agent(message: str, config: RunnableConfig) -> str:
        return str(model.invoke(message, config).content)

    return RunnableLambda(agent, name="agent")


def turn(
    model: BaseChatModel | None = None,
    use_case: UseCase = TUTOR,
    **kwargs: Any,  # noqa: ANN401
) -> tuple[str, TraceRef | None]:
    """Run one chat turn; return the reply and the trace it names for feedback."""
    with traced_chat(use_case, "ping", attribution=ATTRIBUTION, **kwargs) as traced:
        reply = agent_graph(model or Replies()).invoke(
            "ping", {"callbacks": [*traced.callbacks]}
        )
        traced.record(reply)
    return reply, traced.trace


def chat(
    model: BaseChatModel | None = None,
    use_case: UseCase = TUTOR,
    **kwargs: Any,  # noqa: ANN401
) -> str:
    return turn(model, use_case, **kwargs)[0]


def streaming_graph(model: BaseChatModel) -> Runnable[str, BaseMessage]:
    """A graph whose root run streams the model's reply, as ``astream`` on a graph."""
    return RunnableLambda(lambda message: message, name="prepare") | model


def spans(trace: TraceModel) -> list[SpanModel]:
    """Return every span of the trace, depth first."""
    found: list[SpanModel] = []

    def walk(span: SpanModel) -> None:
        found.append(span)
        for child in span.spans:
            walk(child)

    for span in trace.spans:
        walk(span)
    return found


def llm_span(trace: TraceModel) -> SpanModel:
    [span] = [span for span in spans(trace) if span.type == "llm"]
    return span


def test_the_root_trace_matches_runs() -> None:
    with (
        override_models(TestModel(custom_output_text="pong")),
        opik.record_traces_locally() as storage,
    ):
        run_sync(build_agent(TUTOR), "ping", attribution=ATTRIBUTION)
        chat()
        ran, traced = storage.trace_trees

    def fields(trace: TraceModel) -> tuple[object, ...]:
        names = ("name", "project_name", "thread_id", "tags", "metadata", "input")
        return tuple(getattr(trace, name) for name in names)

    assert fields(traced) == fields(ran)
    assert traced.environment == ran.environment == "ci"
    assert traced.output == ran.output == {"output": "pong"}


def test_the_runs_are_spans_of_the_root_with_the_catalogs_model_and_usage() -> None:
    with opik.record_traces_locally() as storage:
        chat()
        [trace] = storage.trace_trees

    [root] = trace.spans
    assert root.name == "tutor"
    [agent] = root.spans
    assert agent.name == "agent"
    [model] = agent.spans
    assert model.type == "llm"
    assert (model.provider, model.model) == ("openai", "gpt-4o-mini")
    assert model.usage == OPENAI_USAGE
    assert {span.project_name for span in spans(trace)} == {"learn-ai"}
    assert {span.environment for span in spans(trace)} == {"ci"}


def test_a_streamed_reply_reports_its_usage() -> None:
    async def stream() -> str:
        with traced_chat(TUTOR, "ping") as traced:
            config: RunnableConfig = {"callbacks": [*traced.callbacks]}
            words = [str(c.content) async for c in Replies().astream("ping", config)]
        return "".join(words)

    with opik.record_traces_locally() as storage:
        assert asyncio.run(stream()) == "pong"
        [trace] = storage.trace_trees

    assert llm_span(trace).usage == OPENAI_USAGE


def test_a_reply_without_usage_is_priced_by_nothing() -> None:
    with opik.record_traces_locally() as storage:
        chat(Replies(usage=None))
        [trace] = storage.trace_trees

    span = llm_span(trace)
    assert (span.provider, span.model) == ("openai", "gpt-4o-mini")
    assert not span.usage


def test_the_span_names_the_model_as_opiks_price_table_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = CatalogEntry(
        id="azure:gpt-4o-deployment",
        kind="chat",
        opik_provider="azure",
        opik_model="gpt-4o",
        input_usd_per_mtok=Decimal("2.5"),
        output_usd_per_mtok=Decimal(10),
    )
    catalog = Catalog({**load_catalog().entries, entry.id: entry})
    monkeypatch.setattr(catalog_module, "load_catalog", lambda: catalog)
    monkeypatch.setattr(langchain_module, "load_catalog", lambda: catalog)
    azure = UseCase(app="learn-ai", name="tutor", profile="request", model=entry.id)

    with opik.record_traces_locally() as storage:
        chat(use_case=azure)
        [trace] = storage.trace_trees

    span = llm_span(trace)
    assert (span.provider, span.model) == ("azure", "gpt-4o")


def test_only_the_chat_spans_name_a_provider() -> None:
    with opik.record_traces_locally() as storage:
        chat()
        [trace] = storage.trace_trees

    assert {span.name: span.provider for span in spans(trace)} == {
        "tutor": None,
        "agent": None,
        "Replies": "openai",
    }


def test_callbacks_called_from_another_thread_attach_to_the_root() -> None:
    model = Replies()
    with opik.record_traces_locally() as storage:
        with traced_chat(TUTOR, "ping") as traced:
            # A thread does not inherit the caller's context, so Opik's tracer
            # sees no current trace there.
            worker = threading.Thread(
                target=model.invoke, args=("ping", {"callbacks": [*traced.callbacks]})
            )
            worker.start()
            worker.join()
        traces = storage.trace_trees

    [trace] = traces
    [root] = trace.spans
    assert [span.type for span in root.spans] == ["llm"]


def test_model_level_callbacks_attach_to_the_root() -> None:
    model = Replies()
    with opik.record_traces_locally() as storage:
        with traced_chat(TUTOR, "ping") as traced:
            model.callbacks = [*traced.callbacks]
            agent_graph(model).invoke("ping")
        [trace] = storage.trace_trees

    [root] = trace.spans
    [span] = root.spans
    assert span.type == "llm"
    assert span.usage == OPENAI_USAGE


def test_metadata_goes_on_the_runs_and_the_graph_on_the_trace() -> None:
    graph = agent_graph(Replies()).get_graph()

    with opik.record_traces_locally() as storage:
        chat(metadata={"edx_module_id": "block-1"}, graph=graph)
        [trace] = storage.trace_trees

    assert trace.metadata is not None
    assert trace.metadata[GRAPH_METADATA_KEY] == {
        "format": "mermaid",
        "data": graph.draw_mermaid(),
    }
    assert "edx_module_id" not in trace.metadata
    [root] = trace.spans
    [agent] = root.spans
    assert (agent.metadata or {})["edx_module_id"] == "block-1"


def test_a_chat_inside_a_tracked_function_is_a_span_of_its_trace() -> None:
    @opik.track(project_name="learn-ai-consumer")
    def handler() -> None:
        chat()

    with opik.record_traces_locally() as storage:
        handler()
        [trace] = storage.trace_trees

    assert trace.name == "handler"
    assert "use_case:tutor" in (trace.tags or [])
    [outer] = trace.spans
    [root] = outer.spans
    assert root.name == "tutor"
    assert {span.project_name for span in spans(trace)} == {"learn-ai-consumer"}


def test_a_failed_run_records_its_error_and_the_exception_passes_through() -> None:
    with opik.record_traces_locally() as storage:
        with pytest.raises(ProviderError) as raised:
            chat(Replies(error="the provider refused"))
        [trace] = storage.trace_trees

    assert str(raised.value) == "the provider refused"
    assert trace.error_info is not None
    assert trace.error_info["exception_type"] == "ProviderError"
    span = llm_span(trace)
    assert span.error_info is not None
    assert span.error_info["exception_type"] == "ProviderError"
    assert "the provider refused" in span.error_info.get("message", "")


def test_without_content_no_input_output_or_error_message_is_recorded() -> None:
    tracing.reset()
    configure_tracing(TracingConfig(include_content=False))

    with opik.record_traces_locally() as storage:
        chat()
        with pytest.raises(ProviderError):
            chat(Replies(error="the provider echoed: secret text"))
        ok, failed = storage.trace_trees

    for span in [*spans(ok), *spans(failed)]:
        assert not span.input, span.name
        assert not span.output, span.name
    assert not ok.input
    assert not ok.output
    assert llm_span(ok).usage == OPENAI_USAGE
    errors = [span.error_info for span in spans(failed) if span.error_info]
    assert errors
    for error in errors:
        assert error["exception_type"] == "ProviderError"
        assert error.get("message") is None
    assert "secret text" not in repr(failed)


def test_with_tracing_off_nothing_is_recorded() -> None:
    tracing.reset()
    configure_tracing(TracingConfig(enabled=False))

    with opik.record_traces_locally() as storage:
        with traced_chat(TUTOR, "ping") as traced:
            callbacks = traced.callbacks
        traces = storage.trace_trees

    assert callbacks == ()
    assert traces == []


def test_with_tracing_disabled_at_runtime_nothing_is_recorded() -> None:
    with opik.record_traces_locally() as storage, tracing_disabled():
        _, ref = turn()
        traces = storage.trace_trees

    assert traces == []
    assert ref is None


def test_an_unlisted_model_is_traced_tagged_and_warned_about_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    unlisted = UseCase(
        app="learn-ai", name="tutor", profile="request", model="openai:gpt-9"
    )

    with opik.record_traces_locally() as storage, caplog.at_level(logging.WARNING):
        assert check_chat_model(unlisted) == ("model_status:uncataloged",)
        chat(use_case=unlisted)
        [trace] = storage.trace_trees

    assert "model_status:uncataloged" in (trace.tags or [])
    assert caplog.text.count("the model catalog does not list") == 1
    span = llm_span(trace)
    assert (span.provider, span.model) == ("openai", "gpt-9")


def test_a_deprecated_model_is_tagged(monkeypatch: pytest.MonkeyPatch) -> None:
    deprecated = CatalogEntry(
        id="openai:gpt-4-turbo",
        kind="chat",
        status="deprecated",
        retires_on=date(2027, 1, 1),
        input_usd_per_mtok=Decimal(10),
        output_usd_per_mtok=Decimal(30),
    )
    catalog = Catalog({**load_catalog().entries, deprecated.id: deprecated})
    monkeypatch.setattr(catalog_module, "load_catalog", lambda: catalog)
    use_case = UseCase(app="a", name="b", profile="request", model=deprecated.id)

    with opik.record_traces_locally() as storage:
        chat(use_case=use_case)
        [trace] = storage.trace_trees

    assert "model_status:deprecated" in (trace.tags or [])


def test_a_retired_model_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    retired = CatalogEntry(
        id="openai:gpt-3.5-turbo",
        kind="chat",
        status="retired",
        input_usd_per_mtok=Decimal("0.5"),
        output_usd_per_mtok=Decimal("1.5"),
    )
    catalog = Catalog({**load_catalog().entries, retired.id: retired})
    monkeypatch.setattr(catalog_module, "load_catalog", lambda: catalog)
    use_case = UseCase(app="a", name="b", profile="request", model=retired.id)

    with pytest.raises(ValueError, match="retired"):
        check_chat_model(use_case)
    with pytest.raises(ValueError, match="retired"):
        chat(use_case=use_case)


def test_an_embedding_model_is_refused() -> None:
    embedding = UseCase(
        app="a", name="b", profile="request", model="openai:text-embedding-3-small"
    )

    with pytest.raises(ValueError, match="kind 'embedding'"):
        chat(use_case=embedding)


def test_a_chat_reports_one_responses_usage_for_several_choices() -> None:
    with opik.record_traces_locally() as storage:
        chat(Choices())
        [trace] = storage.trace_trees

    assert llm_span(trace).usage == OPENAI_USAGE


def assert_ended(trace: TraceModel) -> None:
    assert trace.end_time is not None
    assert [span.name for span in spans(trace) if span.end_time is None] == []


def assert_cut_off(span: SpanModel) -> None:
    """The block cut the span's run off: it names its model and blames nothing."""
    assert (span.metadata or {}).get(CUT_OFF_METADATA_KEY) is True
    assert span.error_info is None
    assert not span.usage


def test_a_stream_left_with_break_ends_with_the_block() -> None:
    async def chat_twice() -> bool:
        with traced_chat(TUTOR, "ping") as traced:
            config: RunnableConfig = {"callbacks": [*traced.callbacks]}
            async for _ in streaming_graph(Replies(reply="a b c")).astream(
                "ping", config
            ):
                break
            traced.record("a")
        left_empty = opik_context_is_empty()
        chat()
        return left_empty

    with opik.record_traces_locally() as storage:
        assert asyncio.run(chat_twice())
        first, second = storage.trace_trees

    assert_ended(first)
    assert first.output == {"output": "a"}
    [root] = first.spans
    assert root.output == {"output": "a"}
    [sequence] = root.spans
    assert sequence.output is None
    assert [span.name for span in sequence.spans] == ["prepare", "Replies"]
    assert_cut_off(sequence)
    model = llm_span(first)
    assert_cut_off(model)
    assert (model.provider, model.model) == ("openai", "gpt-4o-mini")
    # The abandoned stream is closed after the trace ended, and not recorded.
    assert [span.name for span in spans(first) if span.error_info] == []
    assert_ended(second)
    assert [span.name for span in second.spans] == ["tutor"]


def test_a_stream_left_with_an_exception_ends_with_the_block_recording_it() -> None:
    closed = "socket closed"

    async def fail() -> None:
        with traced_chat(TUTOR, "ping") as traced:
            config: RunnableConfig = {"callbacks": [*traced.callbacks]}
            async for _ in streaming_graph(Replies()).astream("ping", config):
                raise ProviderError(closed)

    async def fail_then_chat() -> bool:
        with pytest.raises(ProviderError, match=closed):
            await fail()
        left_empty = opik_context_is_empty()
        chat()
        return left_empty

    with opik.record_traces_locally() as storage:
        assert asyncio.run(fail_then_chat())
        failed, second = storage.trace_trees

    assert_ended(failed)
    assert failed.error_info is not None
    assert failed.error_info["exception_type"] == "ProviderError"
    # The caller's error is the root's; the runs it cut off are not blamed for it.
    errors = {span.name: span.error_info for span in spans(failed) if span.error_info}
    assert set(errors) == {"tutor"}
    assert errors["tutor"]["exception_type"] == "ProviderError"
    model = llm_span(failed)
    assert_cut_off(model)
    assert (model.provider, model.model) == ("openai", "gpt-4o-mini")
    assert_ended(second)
    assert [span.name for span in second.spans] == ["tutor"]


def test_a_cancelled_stream_ends_with_the_block() -> None:
    left_empty: list[bool] = []

    async def cancel() -> None:
        entered = asyncio.Event()

        async def streaming() -> None:
            try:
                with traced_chat(TUTOR, "ping") as traced:
                    config: RunnableConfig = {"callbacks": [*traced.callbacks]}
                    async for _ in streaming_graph(Stalls()).astream("ping", config):
                        entered.set()
            except asyncio.CancelledError:
                left_empty.append(opik_context_is_empty())
                raise

        task = asyncio.create_task(streaming())
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with opik.record_traces_locally() as storage:
        asyncio.run(cancel())
        [trace] = storage.trace_trees

    assert left_empty == [True]
    assert_ended(trace)
    # As a cancelled run's: the root trace closes without an error.
    assert trace.error_info is None
    # LangChain records the cancellation on the graph's run, which it reached; the
    # chat model's run it never ended is cut off.
    errors = {
        span.name: span.error_info["exception_type"]
        for span in spans(trace)
        if span.error_info
    }
    assert errors == {"RunnableSequence": "CancelledError"}
    model = llm_span(trace)
    assert_cut_off(model)
    assert (model.provider, model.model) == ("openai", "gpt-4o-mini")


def test_without_content_an_error_that_is_no_exception_keeps_its_type_and_frames() -> (
    None
):
    tracing.reset()
    configure_tracing(TracingConfig(include_content=False))

    def refuse(message: str) -> str:
        echoed = f"the provider echoed: secret text {message}"
        raise ProviderError(echoed)

    def agent(message: str) -> str:
        # A cancellation chained to an error whose message echoes the prompt.
        try:
            return refuse(message)
        except ProviderError as exc:
            raise asyncio.CancelledError from exc

    def cancelled_chat() -> None:
        with traced_chat(TUTOR, "ping") as traced:
            RunnableLambda(agent, name="agent").invoke(
                "ping", {"callbacks": [*traced.callbacks]}
            )

    with opik.record_traces_locally() as storage:
        with pytest.raises(asyncio.CancelledError):
            cancelled_chat()
        [trace] = storage.trace_trees

    [error] = [span.error_info for span in spans(trace) if span.error_info]
    assert error["exception_type"] == "CancelledError"
    assert error.get("message") is None
    assert error["traceback"]
    assert "secret text" not in repr(trace)


class Lookup(BaseRetriever):
    """A retriever that asks the model first, as a query-rewriting retriever does."""

    model: BaseChatModel | None = None
    fail: bool = False

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        if self.fail:
            message = "index down"
            raise ProviderError(message)
        if self.model is not None:
            self.model.invoke(query, {"callbacks": run_manager.get_child()})
        return [Document(page_content="doc")]


def retrieving_graph(retriever: Lookup) -> RunnableLambda[str, str]:
    def agent(message: str, config: RunnableConfig) -> str:
        return retriever.invoke(message, config)[0].page_content

    return RunnableLambda(agent, name="agent")


def test_a_retriever_is_a_span_holding_the_runs_it_makes() -> None:
    with opik.record_traces_locally() as storage:
        with traced_chat(TUTOR, "ping") as traced:
            retrieving_graph(Lookup(model=Replies())).invoke(
                "ping", {"callbacks": [*traced.callbacks]}
            )
        [trace] = storage.trace_trees

    assert_ended(trace)
    [retriever] = [span for span in spans(trace) if span.name == "Lookup"]
    assert retriever.type == "general"
    [model] = retriever.spans
    assert (model.type, model.model) == ("llm", "gpt-4o-mini")
    assert model.usage == OPENAI_USAGE


def test_a_failed_retriever_records_its_error() -> None:
    with opik.record_traces_locally() as storage:
        with (
            pytest.raises(ProviderError),
            traced_chat(TUTOR, "ping") as traced,
        ):
            retrieving_graph(Lookup(fail=True)).invoke(
                "ping", {"callbacks": [*traced.callbacks]}
            )
        [trace] = storage.trace_trees

    assert_ended(trace)
    errors = {
        span.name: span.error_info["exception_type"]
        for span in spans(trace)
        if span.error_info
    }
    assert errors["Lookup"] == "ProviderError"


def test_a_run_another_thread_starts_as_the_block_closes_still_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The worker's run passes the tracer's admission check, then the block closes
    # before the run's span joins the tracer's started spans.
    admitted = threading.Event()
    closed = threading.Event()
    emit = langchain_module.ChatTracer._emit_start_span  # noqa: SLF001

    def start_late(tracer: langchain_module.ChatTracer, span: Any) -> None:  # noqa: ANN401
        if span.type == "llm":
            admitted.set()
            assert closed.wait(5)
        emit(tracer, span)

    monkeypatch.setattr(langchain_module.ChatTracer, "_emit_start_span", start_late)
    with opik.record_traces_locally() as storage:
        with traced_chat(TUTOR, "ping") as traced:
            config: RunnableConfig = {"callbacks": [*traced.callbacks]}
            worker = threading.Thread(target=Replies().invoke, args=("ping", config))
            worker.start()
            assert admitted.wait(5)
        closed.set()
        worker.join(5)
        [trace] = storage.trace_trees

    assert_ended(trace)
    model = llm_span(trace)
    assert_cut_off(model)
    assert (model.provider, model.model) == ("openai", "gpt-4o-mini")


CACHED_USAGE = UsageMetadata(
    input_tokens=20,
    output_tokens=5,
    total_tokens=25,
    input_token_details={"cache_read": 6, "cache_creation": 4},
    output_token_details={"reasoning": 2},
)


@pytest.mark.parametrize(
    ("provider", "priced_from"),
    [
        (
            "anthropic",
            {
                "original_usage.input_tokens": 10,
                "original_usage.output_tokens": 5,
                "original_usage.cache_read_input_tokens": 6,
                "original_usage.cache_creation_input_tokens": 4,
            },
        ),
        (
            "anthropic_vertexai",
            {
                "original_usage.input_tokens": 10,
                "original_usage.cache_read_input_tokens": 6,
                "original_usage.cache_creation_input_tokens": 4,
            },
        ),
        (
            "bedrock",
            {
                "original_usage.inputTokens": 10,
                "original_usage.outputTokens": 5,
                "original_usage.cacheReadInputTokens": 6,
                "original_usage.cacheWriteInputTokens": 4,
            },
        ),
        (
            "google_ai",
            {
                "original_usage.prompt_token_count": 20,
                "original_usage.candidates_token_count": 3,
                "original_usage.thoughts_token_count": 2,
                "original_usage.cached_content_token_count": 6,
            },
        ),
        (
            "openai",
            {
                "original_usage.prompt_tokens": 20,
                "original_usage.completion_tokens": 5,
                "original_usage.prompt_tokens_details.cached_tokens": 6,
            },
        ),
    ],
)
def test_a_cached_reply_carries_the_usage_opik_prices_its_provider_from(
    monkeypatch: pytest.MonkeyPatch, provider: str, priced_from: dict[str, int]
) -> None:
    entry = CatalogEntry(
        id=f"{provider}:cached-model",
        kind="chat",
        opik_provider=provider,
        opik_model="cached-model",
        input_usd_per_mtok=Decimal(3),
        output_usd_per_mtok=Decimal(15),
    )
    catalog = Catalog({**load_catalog().entries, entry.id: entry})
    monkeypatch.setattr(catalog_module, "load_catalog", lambda: catalog)
    monkeypatch.setattr(langchain_module, "load_catalog", lambda: catalog)
    use_case = UseCase(app="learn-ai", name="tutor", profile="request", model=entry.id)

    with opik.record_traces_locally() as storage:
        chat(Replies(usage=CACHED_USAGE), use_case=use_case)
        [trace] = storage.trace_trees

    usage = llm_span(trace).usage or {}
    assert {key: usage.get(key) for key in priced_from} == priced_from
    # The SDK parsed the provider's own shape: every input token is counted once.
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (20, 5)


def chat_trace(use_case: UseCase = TUTOR) -> TraceRef | None:
    return turn(use_case=use_case)[1]


@pytest.fixture
def sent_scores(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record each feedback score the Opik destination sends, and send it on."""
    sent: list[dict[str, Any]] = []
    client = opik_destination_module.global_client()

    class Recording:
        def log_traces_feedback_scores(self, scores: list[Any]) -> None:
            sent.extend(dict(score) for score in scores)
            client.log_traces_feedback_scores(scores=scores)

        def flush(self, timeout: int | None = None) -> bool:
            return client.flush(timeout)

    monkeypatch.setattr(opik_destination_module, "global_client", Recording)
    return sent


def test_the_chat_names_its_opik_trace_and_project_for_feedback() -> None:
    with opik.record_traces_locally() as storage:
        ref = chat_trace()
        [trace] = storage.trace_trees

    assert ref == TraceRef(
        destination="opik", trace_id=trace.id, project="learn-ai", content=True
    )
    assert ref is not None
    # What a caller keeps with the turn, and rebuilds when the feedback arrives.
    assert TraceRef(**dataclasses.asdict(ref)) == ref


def test_feedback_lands_on_the_chat_trace(sent_scores: list[dict[str, Any]]) -> None:
    with opik.record_traces_locally() as storage:
        ref = chat_trace()
        assert ref is not None
        tracing.log_feedback(ref, "user-rating", 1.0, reason="clear answer")
        tracing.flush()
        [trace] = storage.trace_trees

    [score] = trace.feedback_scores
    assert (score.name, score.value, score.reason) == (
        "user-rating",
        1.0,
        "clear answer",
    )
    [sent] = sent_scores
    assert (sent["id"], sent["project_name"]) == (trace.id, "learn-ai")


def test_feedback_on_a_chat_inside_a_tracked_function_goes_to_the_callers_trace(
    sent_scores: list[dict[str, Any]],
) -> None:
    @opik.track(name="caller", project_name="caller-project")
    def caller() -> TraceRef | None:
        return chat_trace()

    with opik.record_traces_locally() as storage:
        ref = caller()
        assert ref is not None
        tracing.log_feedback(ref, "user-rating", 1.0)
        tracing.flush()
        [trace] = storage.trace_trees

    assert trace.name == "caller"
    assert ref == TraceRef(
        destination="opik", trace_id=trace.id, project="caller-project", content=True
    )
    [score] = trace.feedback_scores
    assert score.name == "user-rating"
    [sent] = sent_scores
    assert (sent["id"], sent["project_name"]) == (trace.id, "caller-project")


def nested_chat_trace() -> TraceRef | None:
    """A chat turn inside another call whose use case keeps content out."""
    private = dataclasses.replace(TUTOR, name="private", trace_content=False)
    with traced_chat(private, "outer", attribution=ATTRIBUTION):
        return chat_trace()


def content_off_process_with_a_ref_from_one_with_content() -> TraceRef | None:
    """A turn's ref as a process with content on stored it, read in one without."""
    configure_tracing(TracingConfig(include_content=False))
    ref = chat_trace()
    assert ref is not None
    assert not ref.content
    return dataclasses.replace(ref, content=True)


@pytest.mark.parametrize(
    "turn",
    [
        lambda: chat_trace(dataclasses.replace(TUTOR, trace_content=False)),
        nested_chat_trace,
        content_off_process_with_a_ref_from_one_with_content,
    ],
    ids=["use-case", "enclosing-call", "process"],
)
def test_feedback_leaves_the_reason_out_without_content(
    turn: Callable[[], TraceRef | None],
) -> None:
    with opik.record_traces_locally() as storage:
        ref = turn()
        assert ref is not None
        tracing.log_feedback(ref, "user-rating", 0.0, reason="learner's comment")
        tracing.flush()
        [trace] = storage.trace_trees

    [score] = trace.feedback_scores
    assert (score.name, score.value, score.reason) == ("user-rating", 0.0, None)
    assert "learner's comment" not in repr(trace)


def test_a_chat_under_distributed_headers_names_no_trace() -> None:
    @opik.track(project_name="mit-learn")
    def upstream() -> Mapping[str, Any]:
        return opik.opik_context.get_distributed_trace_headers()

    @opik.track(project_name="ol-data-platform")
    def downstream() -> TraceRef | None:
        return chat_trace()

    with opik.record_traces_locally():
        headers = upstream()
        # The trace is upstream's, filed in a project this process cannot see.
        assert downstream(opik_distributed_trace_headers=headers) is None  # type: ignore[call-arg]


def test_a_chat_with_only_the_memory_destination_names_no_trace() -> None:
    configure_tracing(TracingConfig(destinations=("memory",)))
    assert chat_trace() is None


def test_a_chat_with_tracing_off_names_no_trace() -> None:
    configure_tracing(TracingConfig(enabled=False))
    assert chat_trace() is None


STORED = TraceRef(
    destination="opik", trace_id="trace-1", project="learn-ai", content=True
)


def test_feedback_records_nothing_without_the_destination_that_named_the_trace(
    sent_scores: list[dict[str, Any]], caplog: pytest.LogCaptureFixture
) -> None:
    # E.g. a worker configured with another destination than the chat process.
    elsewhere = dataclasses.replace(STORED, destination="elsewhere")
    with caplog.at_level(logging.WARNING):
        tracing.log_feedback(elsewhere, "user-rating", 1.0, reason="clear answer")
    assert sent_scores == []
    assert "trace destination 'elsewhere'" in caplog.text


def test_feedback_records_nothing_with_tracing_off(
    sent_scores: list[dict[str, Any]],
) -> None:
    configure_tracing(TracingConfig(enabled=False))
    tracing.log_feedback(STORED, "user-rating", 1.0)
    assert sent_scores == []


def test_feedback_records_nothing_with_opik_tracing_paused(
    sent_scores: list[dict[str, Any]],
) -> None:
    with tracing_disabled():
        tracing.log_feedback(STORED, "user-rating", 1.0)
    assert sent_scores == []


def _tutor_prompt(prompt_library: PromptLibrary) -> ManagedPrompt[TextTemplate]:
    prompt_library.add(
        "tutor",
        "Tutor the learner.",
        project_name="learn-ai",
        environments=("production",),
    )
    return get_prompt(
        "tutor",
        app="learn-ai",
        default=TextTemplate(template="Tutor the learner."),
        environment="production",
    )


def test_a_managed_prompt_is_linked_to_the_chat(
    prompt_library: PromptLibrary,
) -> None:
    prompt = _tutor_prompt(prompt_library)

    with opik.record_traces_locally() as storage:
        chat(prompt=prompt)
        [trace] = storage.trace_trees

    assert trace.metadata is not None
    assert trace.metadata["prompt_name"] == "tutor"
    assert trace.metadata["prompt_version"] == "v1"
    [linked] = trace.metadata["opik_prompts"]
    assert linked["version"]["version_number"] == "v1"


def test_an_overridden_prompt_marks_the_chat_and_is_not_linked(
    prompt_library: PromptLibrary,
) -> None:
    prompt = _tutor_prompt(prompt_library)

    with opik.record_traces_locally() as storage:
        chat(prompt=prompt.with_override())
        [trace] = storage.trace_trees

    assert trace.metadata is not None
    assert trace.metadata["prompt_override"] is True
    assert trace.metadata["prompt_version"] == "v1"
    assert "opik_prompts" not in trace.metadata
    assert "prompt_override:true" in (trace.tags or [])


def test_an_embedded_default_marks_the_chat_degraded() -> None:
    prompt = ManagedPrompt(
        name="tutor",
        template=TextTemplate(template="Tutor the learner.", version="v2"),
        source="embedded",
        degraded_reasons=("embedded_prompt",),
    )

    with opik.record_traces_locally() as storage:
        chat(prompt=prompt)
        [trace] = storage.trace_trees

    assert trace.metadata is not None
    assert trace.metadata["degraded_reason"] == "embedded_prompt"
