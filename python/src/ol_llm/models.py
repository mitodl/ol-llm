"""Model construction: the only supported way to get a PydanticAI model (spec §6.3).

``build_model`` turns every provider SDK's own retries off, wraps each model in
``PolicyModel`` so there is exactly one retry layer and every request has a
timeout, and composes a declared fallback chain. Needs the ``pydantic-ai`` extra and
the extra for each provider a use case names.
"""

import asyncio
import inspect
import logging
import os
import sys
import threading
import weakref
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Generator,
    Hashable,
    Iterator,
    Mapping,
    Sequence,
)
from concurrent.futures import Future
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
    contextmanager,
)
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from types import TracebackType
from typing import TYPE_CHECKING, Any, NoReturn, Self, TypeVar, cast, overload

import anyio
import httpx2
from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    Instrumentation,
    RaiseContentFilterError,
)
from pydantic_ai.embeddings import EmbeddingModel
from pydantic_ai.exceptions import (
    ContentFilterError,
    FallbackExceptionGroup,
    ModelAPIError,
    ModelHTTPError,
    ModelRetry,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelRequestPart,
    ModelResponse,
    RetryFeedbackPart,
    RetryPromptPart,
    ToolReturnPart,
)
from pydantic_ai.models import (
    Model,
    ModelRequestContext,
    ModelRequestParameters,
    StreamedResponse,
    _continuation,
    infer_model,
)
from pydantic_ai.models.decision import DecisionHandOff, DecisionModel
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.instrumented import InstrumentationSettings
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.output import NativeOutput, OutputSpec
from pydantic_ai.providers import Provider
from pydantic_ai.result import OutputValidatorFunc
from pydantic_ai.settings import ModelSettings, merge_model_settings
from pydantic_ai.usage import RequestUsage, UsageLimits

from ol_llm.attribution import USE_CASE_HEADER, Attribution
from ol_llm.catalog import (
    DECISION_PROVIDERS,
    CatalogEntry,
    UseCaseCache,
    catalog_entries,
    is_cataloged,
    model_kind,
    status_tags,
)
from ol_llm.errors import (
    LLMBudgetExceeded,
    LLMContentFiltered,
    LLMError,
    LLMInvalidOutput,
    LLMRateLimited,
    LLMRejected,
    LLMUnavailable,
)
from ol_llm.loops import LoopLocal, register_at_fork
from ol_llm.policy import CallPolicy, Profile, UseCase, resolve_policy
from ol_llm.retries import (
    RATE_LIMITED_STATUS,
    RETRYABLE_STATUSES,
    TRANSPORT_ERRORS,
    UNAVAILABLE_TRANSPORT_ERRORS,
    RetryBudget,
    delay_or_raise,
    retry_attempts,
)
from ol_llm.settings import GatewayRoute, Settings, get_settings
from ol_llm.tracing import include_content, tracer_provider

if TYPE_CHECKING:
    from pydantic_ai.providers.system_one import SystemOneProvider

OutputT = TypeVar("OutputT")
_T = TypeVar("_T")
_K = TypeVar("_K", bound=Hashable)
_NO_DEPS: type[None] = type(None)
DepsT = TypeVar("DepsT")

log = logging.getLogger(__name__)

IN_STREAM_RETRYABLE_STATUSES = frozenset({424})
"""Statuses that mean the provider is unavailable only when reported inside a stream.

PydanticAI gives Bedrock's in-stream modelStreamErrorException status 424, and
Bedrock says to retry it. Before a stream opens, Bedrock's 424 is a
ModelErrorException, which it gives no retry advice for, so it stays rejected.
Its ``originalStatusCode`` member, when it names a status that rejects one input,
makes it a rejection of that row (``LLMRejected.original_status_code``).
"""

BEDROCK_MODEL_ERROR_CODE = "ModelErrorException"
"""The ``Error.Code`` botocore gives Bedrock's HTTP 424 outside a stream."""

FALLBACK_ON = (LLMRateLimited, LLMUnavailable)


def _fallback_on(model_id: str) -> tuple[type[Exception], ...]:
    """Return what a chain with this primary falls back on.

    A chain of decision models (the catalog refuses a chat fallback for one) also
    falls back on a hand-off: the next decision model may be sure where this one
    was not.
    """
    if model_kind(model_id) == "decision":
        return (*FALLBACK_ON, DecisionHandOff)
    return FALLBACK_ON


_OPENAI_PROVIDERS = frozenset({"openai", "openai-chat", "openai-responses"})
_AZURE_PROVIDERS = frozenset({"azure", "azure-responses"})

SUPPORTED_PROVIDERS = frozenset(
    {
        *_OPENAI_PROVIDERS,
        *_AZURE_PROVIDERS,
        "anthropic",
        "bedrock",
        "google",
        "google-cloud",
        "mistral",
        "together",
        *DECISION_PROVIDERS,
    }
)

# Decision models on System One servers ol-llm knows the address of.
_SYSTEM_ONE_SERVERS = frozenset({"azure-decision", "typesafe"})
TYPESAFE_BASE_URL = "https://api.typesafe.ai"
AZURE_DECISION_PATH = "/providers/microsoft"
"""Appended to an Azure Foundry account's endpoint; ``SystemOneProvider`` adds
``/v1/systemone``."""

# Tests may replace the provider models build_model creates; see ol_llm.testing.
_model_override: ContextVar[Model | Mapping[str, Model] | None] = ContextVar(
    "ol_llm_model_override", default=None
)

# Where recording_answers collects model ids. A list, not a value: the run's
# tasks get a copy of the context, and an append is what reaches the caller.
_answers: ContextVar[list[str] | None] = ContextVar("ol_llm_answers", default=None)


async def close_provider_model(model: Model | EmbeddingModel) -> None:
    """Close the HTTP client of a provider model built for one event loop.

    A provider that made its own client (Google, Mistral, Together) owns it; one
    given an SDK client (OpenAI, Azure, Anthropic) leaves it to its maker, which is
    ol-llm here. Bedrock's boto3 client is synchronous and shared by every loop
    (see ``provider_factory``), so it stays open, as does a test's own model.

    :param model: the provider model.
    """
    # Chat and embedding models both keep their provider here; only chat models
    # expose it as a property.
    provider: Provider[Any] | None = getattr(model, "_provider", None)
    if provider is None:
        return
    if (own := provider._own_http_client) is not None:  # noqa: SLF001
        await own.aclose()
        return
    close = getattr(provider.client, "close", None)
    if close is not None and inspect.iscoroutinefunction(close):
        await close()


# The models complete runs on, by use case, with the settings each was built with.
# The lock keeps two threads' first calls from building a use case twice, which for
# Bedrock would also create boto3 clients concurrently from the default session.
_shared_models: UseCaseCache[UseCase, tuple[Settings, Model]] = UseCaseCache(
    is_cataloged
)
_shared_models_lock = threading.Lock()


def _after_fork_in_child() -> None:
    # A parent thread may have held it at the fork, and won't release it here.
    global _shared_models_lock  # noqa: PLW0603
    _shared_models_lock = threading.Lock()


register_at_fork(after_in_child=_after_fork_in_child)


def reuse_or_build(
    shared: UseCaseCache[_K, tuple[Settings, _T]],
    key: _K,
    settings: Settings,
    build: Callable[[], _T],
) -> _T:
    """Return the value kept for a key, built anew if missing or under old settings.

    A value ``shared`` drops (see ``UseCaseCache``) is dropped as one replaced after
    ``configure`` is: a call still using it keeps it until that call ends, and its
    loop-local clients are not closed.

    :param shared: the values, by key, with the settings each was built with. The
        caller holds the lock that keeps two threads from building one twice.
    :param key: what the value is built for.
    :param settings: the settings in force.
    :param build: builds the value under ``settings``.
    :returns: the value.
    :rtype: _T
    """
    kept = shared.get(key)
    if kept is None or kept[0] is not settings:
        kept = (settings, build())
        shared.put(key, kept)
    return kept[1]


# Patched in tests so retries do not wait.
_sleep: Callable[[float], Any] = asyncio.sleep


def classify_failure(  # noqa: PLR0911
    exc: BaseException, *, use_case: str, model: str
) -> LLMError | None:
    """Map a failed model request to the library error for its class.

    The table is closed: every ``ModelAPIError``, every ``httpx`` or ``httpx2``
    transport error, and every botocore transport error maps to a class, so
    nothing a provider raises is unclassified. The one exception is a decision
    model handing a step off (``DecisionHandOff``): that is an answer, not a
    failure, so it returns ``None``: it is not retried, and goes to the next
    decision model in a chain or else reaches the caller as itself. An exception
    group, which Bedrock's Titan embedding model raises for its concurrent per-text
    requests, maps to its first error that is not retryable, else its first error.

    :param exc: what the request raised.
    :param use_case: the use case name, for the error.
    :param model: the model id, for the error.
    :returns: the library error, or ``None`` when ``exc`` is not a model request
        failure and should propagate unchanged.
    :rtype: LLMError | None
    """
    if isinstance(exc, BaseExceptionGroup):
        return _classify_group(exc, use_case=use_case, model=model)
    message = str(exc)
    # A decision model handing a step off (UnsureRoute, UnfillableRoute) is an
    # answer, not an outage, so it is not retried (_fallback_on lets a chain of
    # decision models hand it on).
    if isinstance(exc, DecisionHandOff):
        return None
    if isinstance(exc, ModelHTTPError):
        if exc.status_code == RATE_LIMITED_STATUS:
            return LLMRateLimited(
                message, use_case=use_case, model=model, retry_after=exc.retry_after
            )
        if exc.status_code in RETRYABLE_STATUSES or (
            exc.in_stream and exc.status_code in IN_STREAM_RETRYABLE_STATUSES
        ):
            return LLMUnavailable(message, use_case=use_case, model=model)
        return LLMRejected(
            message,
            use_case=use_case,
            model=model,
            status_code=exc.status_code,
            original_status_code=_original_status_code(exc, model=model),
        )
    unavailable: tuple[type[Exception], ...] = (
        ModelAPIError,
        *UNAVAILABLE_TRANSPORT_ERRORS,
        *_botocore_transport_errors(),
    )
    if isinstance(exc, unavailable):
        return LLMUnavailable(message, use_case=use_case, model=model)
    if isinstance(exc, TRANSPORT_ERRORS):
        return LLMRejected(message, use_case=use_case, model=model, status_code=None)
    return None


def _original_status_code(exc: ModelHTTPError, *, model: str) -> int | None:
    """Read the ``originalStatusCode`` of a Bedrock 424 raised outside a stream.

    PydanticAI passes the botocore ``ClientError.response`` as the body, and botocore
    parses a modeled error member into that mapping's top level as an ``int``.
    Logs it with the ``resourceName`` so the first real one shows what Bedrock sends.
    """
    if exc.provider_error_code != BEDROCK_MODEL_ERROR_CODE or exc.in_stream:
        return None
    body = exc.body if isinstance(exc.body, Mapping) else {}
    original = body.get("originalStatusCode")
    log.warning(
        "Bedrock ModelErrorException (424) on %s: "
        "originalStatusCode=%r resourceName=%r",
        model,
        original,
        body.get("resourceName"),
    )
    return original if isinstance(original, int) else None


def _classify_group(
    group: BaseExceptionGroup[BaseException], *, use_case: str, model: str
) -> LLMError | None:
    errors = [
        classify_failure(exc, use_case=use_case, model=model)
        for exc in group.exceptions
    ]
    classified = [error for error in errors if error is not None]
    if len(classified) < len(errors):
        return None
    return next((e for e in classified if not e.retryable), classified[0])


def _botocore_transport_errors() -> tuple[type[Exception], ...]:
    """Return the botocore errors that mean no answer came back.

    PydanticAI's Bedrock chat model wraps these in ``ModelAPIError``; its embedding
    model catches only ``ClientError`` and lets them through raw. Without botocore
    imported, none can have been raised.
    """
    if (botocore := sys.modules.get("botocore.exceptions")) is None:
        return ()
    return (botocore.HTTPClientError, botocore.ConnectionError)


def classify_run_failure(
    exc: BaseException, *, use_case: str, model: str
) -> LLMError | None:
    """Map a failed agent run to the library error callers see (spec §6.7).

    :param exc: what the run raised.
    :param use_case: the use case name, for the error.
    :param model: the model id, for the error.
    :returns: the library error, or ``None`` when ``exc`` is not a model failure.
    :rtype: LLMError | None
    """
    message = str(exc)
    if isinstance(exc, LLMError):
        return exc
    # ContentFilterError subclasses UnexpectedModelBehavior, so it goes first.
    if isinstance(exc, ContentFilterError):
        return LLMContentFiltered(message, use_case=use_case, model=model)
    # A run retries an output validator's ModelRetry; a stream's partial output
    # is validated without that, so the validator's own exception reaches it.
    if isinstance(exc, UnexpectedModelBehavior | ModelRetry):
        return LLMInvalidOutput(message, use_case=use_case, model=model)
    if isinstance(exc, UsageLimitExceeded):
        return LLMBudgetExceeded(message, use_case=use_case, model=model)
    return None


async def retrying(
    attempt: Callable[[], Awaitable[_T]],
    *,
    policy: CallPolicy,
    profile: Profile,
    use_case: str,
    model: str,
) -> _T:
    """Make one call under the retry policy.

    :param attempt: makes one attempt.
    :param policy: the resolved policy.
    :param profile: the use case's profile, which decides how backoff is capped.
    :param use_case: the use case name, for the error.
    :param model: the model id, for the error.
    :returns: what the first successful attempt returned.
    :rtype: _T
    :raises LLMError: once a failure is not retryable or the retries are spent,
        with the provider's exception as ``__cause__``. Anything that is not a
        model request failure is re-raised unchanged.
    """
    return await retry_attempts(
        attempt,
        budget=RetryBudget(policy, profile),
        delay=partial(_retry_delay, use_case=use_case, model=model),
        sleep=_sleep,
    )


def _retry_delay(
    exc: Exception, budget: RetryBudget, *, use_case: str, model: str
) -> float:
    """Return the wait before the next attempt, or raise what the caller sees."""
    return delay_or_raise(
        exc, budget, partial(classify_failure, use_case=use_case, model=model)
    )


_METADATA_KEY = "ol_llm"


def _stamp_answered_by(
    response: ModelResponse | StreamedResponse, catalog_id: str
) -> None:
    """Record which chain member answered, where the run's history keeps it."""
    if response.metadata is None:
        response.metadata = {}
    response.metadata.setdefault(_METADATA_KEY, {})["model"] = catalog_id
    if (answers := _answers.get()) is not None:
        answers.append(catalog_id)


@contextmanager
def recording_answers() -> Generator[list[str]]:
    """Collect the model id of every response given inside the block, in order.

    A run that fails on a response (invalid output, a content filter) has no
    history to read, so this is how its error names the model that gave it.

    :returns: the list the ids are appended to.
    :rtype: list[str]
    """
    answers: list[str] = []
    token = _answers.set(answers)
    try:
        yield answers
    finally:
        _answers.reset(token)


def _answered_by(response: ModelResponse) -> str | None:
    answered_by: str | None = (
        (response.metadata or {}).get(_METADATA_KEY, {}).get("model")
    )
    return answered_by


def answering_model(messages: Sequence[ModelMessage]) -> str | None:
    """Return the model id that gave the last response in a run's messages.

    :param messages: the run's messages.
    :returns: the id, or ``None`` when no response came from a ``PolicyModel``.
    :rtype: str | None
    """
    return next(
        (
            _answered_by(message)
            for message in reversed(messages)
            if isinstance(message, ModelResponse)
        ),
        None,
    )


_NO_EVENT = object()


@dataclass
class _PrimedEvents:
    """A Bedrock event stream whose first event has already been read."""

    first: object
    rest: Iterator[object]
    source: Any

    def __iter__(self) -> Iterator[object]:
        if self.first is not _NO_EVENT:
            yield self.first
        yield from self.rest

    def close(self) -> None:
        self.source.close()


async def _read_first_bedrock_event(stream: StreamedResponse) -> None:
    """Read a Bedrock stream's first event while the stream can still be retried.

    Every other PydanticAI provider reads the first chunk before handing back its
    stream. BedrockModel does not, so a throttle or outage on the first read would
    skip both retries and fallback. The event is put back for the consumer. This
    reaches into BedrockStreamedResponse's private fields; remove it once
    PydanticAI reads the first event itself:
    https://github.com/pydantic/pydantic-ai/issues/10364
    """
    bedrock = sys.modules.get("pydantic_ai.models.bedrock")
    if bedrock is None or not isinstance(stream, bedrock.BedrockStreamedResponse):
        return
    primed = cast("Any", stream)
    source = primed._event_stream  # noqa: SLF001
    events = iter(source)
    try:
        with bedrock._map_api_errors(stream.model_name):  # noqa: SLF001
            first = await anyio.to_thread.run_sync(next, events, _NO_EVENT)
    except Exception:
        # Leaving the provider's context does not close Bedrock's event stream.
        await stream.cancel()
        raise
    primed._event_stream = _PrimedEvents(first, events, source)  # noqa: SLF001


@dataclass(init=False)
class PolicyModel(WrapperModel):
    """A provider model under the call policy: one retry layer and a timeout.

    Every request gets the policy's timeout, whatever the caller passed. Failures
    are classified by type and status; retryable ones are retried with
    exponential backoff and jitter, and what reaches the caller is an ``LLMError``
    with the provider's exception as ``__cause__``. A stream is retried while it
    opens; a failure after that reaches the caller.

    Requests go to a provider model built for the running event loop (see
    ``LoopLocal``). ``wrapped`` answers for the model's name, profile, and settings
    and never makes a request.
    """

    use_case: str
    call_site: UseCase
    catalog_id: str
    catalog_entry: CatalogEntry | None
    profile_name: Profile
    policy: CallPolicy
    environment: str | None

    def __init__(  # noqa: PLR0913
        self,
        wrapped: Model,
        *,
        use_case: UseCase,
        model_id: str,
        catalog_entry: CatalogEntry | None,
        policy: CallPolicy,
        build: Callable[[], Model] | None = None,
        environment: str | None = None,
    ) -> None:
        """Wrap a provider model.

        :param wrapped: the provider model, with its SDK's own retries off.
        :param use_case: the call site.
        :param model_id: the id the model was built from, for errors.
        :param catalog_entry: the model's catalog entry, for tracing to tag a
            deprecated model; ``None`` for a model the catalog does not list.
        :param policy: the resolved policy.
        :param build: builds the same provider model again, once for each event
            loop requests run on; ``None`` sends every request to ``wrapped``.
        :param environment: the environment of the settings the model was built
            with, for its agent's spans and its runs' root traces; ``None`` takes
            the configured settings' when each is made.
        """
        super().__init__(wrapped)
        self.use_case = use_case.name
        self.call_site = use_case
        self.catalog_id = model_id
        self.catalog_entry = catalog_entry
        self.profile_name = use_case.profile
        self.policy = policy
        self.environment = environment
        self._loop_models = (
            None if build is None else LoopLocal(build, close_provider_model)
        )

    def _loop_model(self) -> Model:
        """Return the provider model for the running event loop."""
        if self._loop_models is None:
            return self.wrapped
        return self._loop_models.get()

    async def __aenter__(self) -> Self:
        """Enter the running loop's provider model, for its HTTP client lifecycle."""
        await self._loop_model().__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        """Exit the running loop's provider model."""
        return await self._loop_model().__aexit__(exc_type, exc_val, exc_tb)

    def _refresh_http_client(self) -> None:
        """Refresh the running loop's provider model, which is the one requests use.

        An agent calls this at the start of every run. ``WrapperModel`` would refresh
        ``wrapped``, whose provider then records the run's loop as the one its client
        is used on and keeps it alive as long as the model, which ``shared_model``
        can keep for the life of the process.
        """
        self._loop_model()._refresh_http_client()  # noqa: SLF001

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        """Count tokens under the policy, as a request is made.

        A run counts before every request when its usage limits set
        ``count_tokens_before_request``, and the count is a provider request too.
        """
        settings = self._with_timeout(model_settings)
        provider = self._loop_model()
        return await self._retrying(
            lambda: provider.count_tokens(messages, settings, model_request_parameters)
        )

    async def cancel_suspended_response(self, response: ModelResponse) -> None:
        """Cancel a suspended response with the running loop's provider model."""
        await self._loop_model().cancel_suspended_response(response)

    async def compact_messages(
        self,
        request_context: ModelRequestContext,
        *,
        instructions: str | None = None,
    ) -> ModelResponse:
        """Compact messages with the running loop's provider model."""
        return await self._loop_model().compact_messages(
            request_context, instructions=instructions
        )

    def _with_timeout(self, model_settings: ModelSettings | None) -> ModelSettings:
        if "timeout" in self.wrapped.unsupported_settings:
            # Bedrock: the timeout is the boto3 client's (_bedrock_client), and a
            # timeout setting would only draw a warning on every request.
            settings = ModelSettings(**(model_settings or {}))
            settings.pop("timeout", None)
            return settings
        timeout = ModelSettings(timeout=self.policy.timeout_seconds)
        return merge_model_settings(model_settings, timeout) or timeout

    def _classify(self, exc: BaseException) -> LLMError | None:
        return classify_failure(exc, use_case=self.use_case, model=self.catalog_id)

    def _retry_delay(self, exc: Exception, budget: RetryBudget) -> float:
        return _retry_delay(exc, budget, use_case=self.use_case, model=self.catalog_id)

    async def _retrying(self, attempt: Callable[[], Awaitable[_T]]) -> _T:
        return await retrying(
            attempt,
            policy=self.policy,
            profile=self.profile_name,
            use_case=self.use_case,
            model=self.catalog_id,
        )

    async def _bounded(self, attempt: Awaitable[_T]) -> _T:
        """Run one attempt of a decision model under the policy timeout as a whole.

        The HTTP client's timeout bounds each read, so a server that keeps sending
        bytes would keep the attempt open. A decision answer arrives in one piece,
        so the whole attempt, an Entra token fetch included, gets one deadline, and
        running past it is a read timeout: an outage, retried and failed over. A
        chat response can legitimately stream for longer, so it is not bounded.
        """
        if not isinstance(self.wrapped, DecisionModel):
            return await attempt
        deadline = asyncio.timeout(self.policy.timeout_seconds)
        try:
            async with deadline:
                return await attempt
        except TimeoutError as exc:
            if not deadline.expired():
                raise
            msg = f"No answer within {self.policy.timeout_seconds}s"
            raise httpx2.ReadTimeout(msg) from exc

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        """Make the request, retrying transient failures under the policy."""
        settings = self._with_timeout(model_settings)
        provider = self._loop_model()
        response = await self._retrying(
            lambda: self._bounded(
                provider.request(messages, settings, model_request_parameters)
            )
        )
        _stamp_answered_by(response, self.catalog_id)
        return response

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        """Open a stream, retrying transient failures until the first chunk."""
        settings = self._with_timeout(model_settings)
        budget = RetryBudget(self.policy, self.profile_name)
        provider = self._loop_model()
        while True:
            stream_cm = provider.request_stream(
                messages, settings, model_request_parameters, run_context
            )
            try:
                # A decision model makes its whole request as the stream opens.
                stream = await self._bounded(stream_cm.__aenter__())
            except Exception as exc:  # noqa: BLE001
                await _sleep(self._retry_delay(exc, budget))
                continue
            try:
                await _read_first_bedrock_event(stream)
            except Exception as exc:  # noqa: BLE001
                await stream_cm.__aexit__(type(exc), exc, exc.__traceback__)
                await _sleep(self._retry_delay(exc, budget))
                continue
            break
        _stamp_answered_by(stream, self.catalog_id)
        try:
            yield stream
        except Exception as exc:
            error = self._classify(exc)
            suppressed = await stream_cm.__aexit__(type(exc), exc, exc.__traceback__)
            if error is not None:
                raise error from exc
            if not suppressed:
                raise
        except BaseException as exc:
            await stream_cm.__aexit__(type(exc), exc, exc.__traceback__)
            raise
        else:
            await stream_cm.__aexit__(None, None, None)


def _asks_for_a_retry(part: ModelRequestPart) -> bool:
    """Whether a request part sends the model's last response back to it.

    A response the run cannot use (invalid output, output an output validator
    refused, or no output at all) comes back as a ``RetryFeedbackPart``, or, when
    the output came through an output tool, as that tool's return with
    ``outcome='retried'``, as does a tool's ``ModelRetry``. A history loaded from
    storage converts the deprecated ``RetryPromptPart`` to one of those, but one
    built or unpickled in memory still carries it until PydanticAI 3 removes it.
    """
    return isinstance(part, RetryFeedbackPart | RetryPromptPart) or (
        isinstance(part, ToolReturnPart) and part.outcome == "retried"
    )


@dataclass(init=False)
class PolicyFallbackModel(FallbackModel):
    """A fallback chain of ``PolicyModel``s that raises the primary's error.

    Each model in the chain spends its own retries before the next is tried, and
    only rate limits and outages fall back (spec §6.4), plus hand-offs in a chain of
    decision models. When every model fails the caller gets the primary's error (on
    a retry, that of the model the retry starts at), with the whole group as
    ``__cause__``, or in a decision chain the last hand-off if any model gave one.

    A request that asks the model to retry its last response (invalid output, or a
    tool's ``ModelRetry``) starts at the model that gave that response, so the retry
    neither waits out an outage the run already fell back from nor gets answered
    by a model that never saw the mistake.

    Each run enters and exits every member itself. ``FallbackModel`` keeps one
    enter count behind an anyio lock for all runs, so runs on two threads' loops
    would wait on each other's lock and exit a member they did not enter.
    """

    async def __aenter__(self) -> Self:
        """Enter every member for the running loop."""
        async with AsyncExitStack() as stack:
            for model in self.models:
                await stack.enter_async_context(model)
            stack.pop_all()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        """Exit every member for the running loop, last entered first.

        Each member gets the exception the run is exiting with, and the result says
        whether a member suppressed it.
        """
        stack = AsyncExitStack()
        for model in self.models:
            stack.push_async_exit(model)
        return await stack.__aexit__(exc_type, exc_val, exc_tb)

    def _starting_at(self, messages: list[ModelMessage]) -> FallbackModel:
        """Return the chain a request runs on, read from the run's own history."""
        last = messages[-1] if messages else None
        if not isinstance(last, ModelRequest) or not any(
            _asks_for_a_retry(part) for part in last.parts
        ):
            return self
        answered_by = answering_model(messages)
        ids = [cast("PolicyModel", model).catalog_id for model in self.models]
        if answered_by not in ids[1:]:
            return self
        return _ChainTail(self, ids.index(answered_by))

    async def count_tokens(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> RequestUsage:
        """Count with each model in turn, starting where the request will.

        ``FallbackModel`` has no ``count_tokens``, so without this a chain fails
        every run whose usage limits set ``count_tokens_before_request``. The count
        falls back on the same errors as a request, so a primary that is down does
        not fail a run its fallback would answer, and when every model fails the
        caller gets the first one's error, as for a request.

        Once the count has fallen back, a model that cannot count (Mistral, and
        OpenAI chat completions) is skipped, and the next one counts. If none of
        the rest can, the count comes back empty, so the check ahead of the request
        leaves out its tokens (the run still checks the usage the response
        reports): a fallback that would answer it does not fail the run for want
        of a count. The model the count starts at (the primary,
        or on a retry the model being retried) raises ``NotImplementedError`` if it
        cannot count, as a single model does.
        """
        chain = self._starting_at(messages)
        errors: list[LLMError] = []
        skipped: list[str] = []
        for model in chain.models:
            try:
                return await model.count_tokens(
                    model.prepare_messages(messages, model_request_parameters),
                    model_settings,
                    model_request_parameters,
                )
            except FALLBACK_ON as exc:
                errors.append(exc)
            except NotImplementedError:
                if not errors:
                    raise
                skipped.append(cast("PolicyModel", model).catalog_id)
        if skipped:
            log.warning(
                "Sending %s's request uncounted: every model that can count failed "
                "(%s), and %s cannot count",
                errors[0].use_case,
                ", ".join(type(error).__name__ for error in errors),
                ", ".join(skipped),
            )
            return RequestUsage()
        group = FallbackExceptionGroup("All models from FallbackModel failed", errors)
        raise errors[0].copy() from group

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        """Try each model in turn."""
        chain = self._starting_at(messages)
        try:
            return await FallbackModel.request(
                chain, messages, model_settings, model_request_parameters
            )
        except FallbackExceptionGroup as group:
            if (primary := _primary_error(group, chain)) is None:
                raise
            raise primary from group

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        """Open a stream on each model in turn; fall back only while opening."""
        chain = self._starting_at(messages)
        stream_cm = FallbackModel.request_stream(
            chain,
            messages,
            model_settings,
            model_request_parameters,
            run_context,
        )
        try:
            stream = await stream_cm.__aenter__()
        except FallbackExceptionGroup as group:
            if (primary := _primary_error(group, chain)) is None:
                raise
            raise primary from group
        async with _exit_with(stream_cm):
            yield stream


@dataclass(init=False)
class _ChainTail(FallbackModel):
    """The members of a chain from one of them on, named as the whole chain.

    Instrumentation opens a request's span under the name of the model the agent
    holds, the whole chain, and ``FallbackModel`` names the member that answered
    only on a span opened under its own name.
    """

    chain_name: str

    def __init__(self, chain: FallbackModel, start: int) -> None:
        """Take ``chain``'s members from ``start`` on.

        :param chain: the whole chain.
        :param start: the index of the member the request starts at.
        """
        primary = cast("PolicyModel", chain.models[0]).catalog_id
        super().__init__(*chain.models[start:], fallback_on=_fallback_on(primary))
        self.chain_name = chain.model_name

    @property
    def model_name(self) -> str:
        """The whole chain's name."""
        return self.chain_name


@asynccontextmanager
async def _exit_with(
    stream_cm: AbstractAsyncContextManager[Any],
) -> AsyncGenerator[None]:
    """Exit an already-entered async context manager when this one exits."""
    try:
        yield
    except BaseException as exc:
        if not await stream_cm.__aexit__(type(exc), exc, exc.__traceback__):
            raise
    else:
        await stream_cm.__aexit__(None, None, None)


def _primary_error(
    group: FallbackExceptionGroup, chain: FallbackModel
) -> Exception | None:
    """Return a copy of the chain's first member's error, to raise for the group.

    The first member is the primary, or on a retry the member that gave the response
    being retried. A request continuing a suspended response (OpenAI background
    mode) first tries the member that holds it, then the whole chain, so the group
    can open with that member's error; the first member's own comes later.

    Such a request cancels the suspended job before it moves on, and marks the group
    so the agent does not cancel it again. The copy carries that mark, since it is
    what the agent sees in place of the group. PydanticAI has no public way to read
    the mark, so this reads its attribute name from ``_continuation``.

    In a chain of decision models where any member handed the step off, the last
    hand-off is returned as it was raised instead: it is an answer, which tells the
    caller more than another member's outage.
    """
    if hand_offs := [e for e in group.exceptions if isinstance(e, DecisionHandOff)]:
        return hand_offs[-1]
    first = cast("PolicyModel", chain.models[0]).catalog_id
    errors = [
        exc
        for exc in group.exceptions
        if isinstance(exc, LLMError) and exc.model == first
    ]
    if not errors:
        return None
    primary = errors[-1].copy()
    if getattr(group, _continuation._SUSPENDED_JOB_CANCELLED, False):  # noqa: SLF001
        _continuation.mark_suspended_job_cancelled(primary)
    return primary


def _gateway_headers(route: GatewayRoute | None, use_case: UseCase) -> dict[str, str]:
    return {USE_CASE_HEADER: use_case.name} if route is not None else {}


def _raise_missing_extra(extra: str, exc: ImportError) -> NoReturn:
    msg = f"This model needs the ol-llm[{extra}] extra: {exc}"
    raise ImportError(msg) from exc


# The clients of providers with embedding models carry the policy timeout too.
# Embedding requests have no per-request timeout to set; chat requests override
# the client's with ModelSettings.timeout.


def _openai_provider(
    route: GatewayRoute | None, use_case: UseCase, policy: CallPolicy
) -> Provider[Any]:
    try:
        from openai import AsyncOpenAI, DefaultAsyncHttpxClient  # noqa: PLC0415
        from pydantic_ai.providers.openai import OpenAIProvider  # noqa: PLC0415
    except ImportError as exc:
        _raise_missing_extra("openai", exc)
    client = AsyncOpenAI(
        max_retries=0,
        http_client=DefaultAsyncHttpxClient(),
        timeout=policy.timeout_seconds,
        base_url=route.base_url if route else None,
        api_key=route.api_key if route else None,
        default_headers=_gateway_headers(route, use_case),
    )
    return OpenAIProvider(openai_client=client)


def _azure_provider(settings: Settings, policy: CallPolicy) -> Provider[Any]:
    try:
        from openai import AsyncAzureOpenAI, DefaultAsyncHttpxClient  # noqa: PLC0415
        from pydantic_ai.providers.azure import AzureProvider  # noqa: PLC0415
    except ImportError as exc:
        _raise_missing_extra("openai", exc)
    # Endpoint, API version, and key come from AZURE_OPENAI_ENDPOINT,
    # OPENAI_API_VERSION, and AZURE_OPENAI_API_KEY unless a token provider is set.
    client = AsyncAzureOpenAI(
        max_retries=0,
        http_client=DefaultAsyncHttpxClient(),
        timeout=policy.timeout_seconds,
        azure_ad_token_provider=settings.azure_ad_token_provider,
    )
    return AzureProvider(openai_client=client)


def _anthropic_provider(route: GatewayRoute | None, use_case: UseCase) -> Provider[Any]:
    try:
        from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient  # noqa: PLC0415
        from pydantic_ai.providers.anthropic import AnthropicProvider  # noqa: PLC0415
    except ImportError as exc:
        _raise_missing_extra("anthropic", exc)
    client = AsyncAnthropic(
        max_retries=0,
        http_client=DefaultAsyncHttpxClient(),
        base_url=route.base_url if route else None,
        api_key=route.api_key if route else None,
        default_headers=_gateway_headers(route, use_case),
    )
    return AnthropicProvider(anthropic_client=client)


def _bedrock_client(policy: CallPolicy) -> Any:  # noqa: ANN401
    try:
        import boto3  # noqa: PLC0415
        from botocore.config import Config  # noqa: PLC0415
    except ImportError as exc:
        _raise_missing_extra("bedrock", exc)
    # Bedrock ignores ModelSettings.timeout, so the timeout lives on the client,
    # and the client is the only place botocore's own retries can be turned off.
    config = Config(
        read_timeout=policy.timeout_seconds,
        connect_timeout=policy.timeout_seconds,
        retries={"total_max_attempts": 1},
    )
    # A session of its own: boto3's default session isn't thread-safe, and other
    # models' factories build their clients on other threads at the same time.
    return boto3.session.Session().client("bedrock-runtime", config=config)


def _bedrock_provider(client: Any) -> Provider[Any]:  # noqa: ANN401
    try:
        from pydantic_ai.providers.bedrock import BedrockProvider  # noqa: PLC0415
    except ImportError as exc:
        _raise_missing_extra("bedrock", exc)
    return BedrockProvider(bedrock_client=client)


def _google_provider(provider: str, policy: CallPolicy) -> Provider[Any]:
    try:
        from pydantic_ai.providers.google import GoogleProvider  # noqa: PLC0415
        from pydantic_ai.providers.google_cloud import (  # noqa: PLC0415
            GoogleCloudProvider,
        )
    except ImportError as exc:
        _raise_missing_extra("google", exc)
    # The SDK retries only when given a retry config, and none is passed. The
    # provider reads the request timeout from the client's read timeout.
    build = GoogleCloudProvider if provider == "google-cloud" else GoogleProvider
    return _owning_client(
        lambda client: build(http_client=client),
        partial(httpx2.AsyncClient, timeout=policy.timeout_seconds),
    )


def _owning_client(
    build: Callable[[httpx2.AsyncClient], Provider[Any]],
    new_client: Callable[[], httpx2.AsyncClient],
) -> Provider[Any]:
    """Build a provider on a client of ours that the provider treats as its own.

    A provider leaves a client it was given open. This gives it one as if it had
    made it, so exiting the provider closes it and entering again makes a new one
    with ``new_client``, as without a client.
    """
    http_client = new_client()
    provider = build(http_client)
    provider._own_http_client = http_client  # noqa: SLF001
    provider._http_client_factory = new_client  # noqa: SLF001
    return provider


def _mistral_provider() -> Provider[Any]:
    try:
        from pydantic_ai.providers.mistral import MistralProvider  # noqa: PLC0415
    except ImportError as exc:
        _raise_missing_extra("mistral", exc)
    # The SDK retries only when given a retry config, and none is passed.
    return MistralProvider()


def _together_provider(settings: Settings) -> Provider[Any]:
    try:
        from pydantic_ai.providers.together import TogetherProvider  # noqa: PLC0415
    except ImportError as exc:
        _raise_missing_extra("openai", exc)
    # The provider knows Together's base URL and makes its own client, which it
    # closes on exit. The client reads max_retries on every request.
    provider = TogetherProvider(
        api_key=settings.together_api_key or os.environ["TOGETHER_API_KEY"]
    )
    provider.client.max_retries = 0
    return provider


class _TokenProviderAuth(httpx2.Auth):
    """Sends a bearer token from a synchronous provider, fetched off the event loop.

    An Entra token refresh is a blocking HTTP call, which on the loop would stall
    every other task it runs. The client's timeout starts only once the request
    is sent, so the fetch is bounded by the attempt's deadline
    (``PolicyModel._bounded``). When that deadline cuts a stalled fetch off, its
    thread keeps running until azure-identity's own call returns.

    Requests that need a token while a fetch is running wait on that fetch, from
    whichever loop they run on, so an Entra outage holds one thread per provider
    however many calls and retries pile up. The fetch runs on a thread of its own,
    not the loop's default executor, which also resolves DNS for every client.

    :param token_provider: returns a current token, e.g. from
        ``azure.identity.get_bearer_token_provider``.
    """

    def __init__(self, token_provider: Callable[[], str]) -> None:
        """Keep the provider; each request calls it unless a fetch is running."""
        self._token_provider = token_provider
        self._lock = threading.Lock()
        self._fetch: Future[str] | None = None
        _token_auths.add(self)

    def _current_fetch(self) -> Future[str]:
        with self._lock:
            if self._fetch is None or self._fetch.done():
                fetch: Future[str] = Future()
                # Running, so one waiter's cancellation does not cancel the
                # fetch the others wait on.
                fetch.set_running_or_notify_cancel()
                threading.Thread(
                    target=self._run,
                    args=(fetch,),
                    name="ol-llm-entra-token",
                    daemon=True,
                ).start()
                self._fetch = fetch
            return self._fetch

    def _run(self, fetch: Future[str]) -> None:
        try:
            fetch.set_result(self._token_provider())
        except BaseException as exc:  # noqa: BLE001
            fetch.set_exception(exc)

    def _after_fork(self) -> None:
        # The child has no thread to finish the fetch, and a parent thread may
        # have held the lock at the fork.
        self._lock = threading.Lock()
        self._fetch = None

    async def async_auth_flow(
        self, request: httpx2.Request
    ) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        """Add the current token to the request."""
        token = await asyncio.wrap_future(self._current_fetch())
        request.headers["Authorization"] = f"Bearer {token}"
        yield request


_token_auths: "weakref.WeakSet[_TokenProviderAuth]" = weakref.WeakSet()


def _reset_token_auths_after_fork() -> None:
    for auth in list(_token_auths):
        auth._after_fork()  # noqa: SLF001


register_at_fork(after_in_child=_reset_token_auths_after_fork)


def _system_one_provider(
    base_url: str,
    policy: CallPolicy,
    *,
    api_key: str | None = None,
    auth: httpx2.Auth | None = None,
) -> Provider[Any]:
    from pydantic_ai.providers.system_one import SystemOneProvider  # noqa: PLC0415

    # The client carries the policy timeout and, for Azure, the token on each
    # request.
    return _owning_client(
        lambda client: SystemOneProvider(
            base_url=base_url, api_key=api_key, http_client=client
        ),
        partial(httpx2.AsyncClient, timeout=policy.timeout_seconds, auth=auth),
    )


def _decision_provider(
    provider: str, use_case: UseCase, policy: CallPolicy, settings: Settings
) -> Provider[Any]:
    """Build the provider for a ``DECISION_PROVIDERS`` model.

    :raises ValueError: when the server's URL or credential is not configured.
    :raises KeyError: for ``typesafe:`` with no key in the settings or
        ``TYPESAFE_API_KEY``.
    """
    if provider == "openai-decisions":
        return _openai_provider(settings.gateway_routes.get("openai"), use_case, policy)
    if provider == "google-decisions":
        return _google_provider("google", policy)
    if provider == "typesafe":
        key = settings.typesafe_api_key or os.environ["TYPESAFE_API_KEY"]
        return _system_one_provider(TYPESAFE_BASE_URL, policy, api_key=key)
    if provider == "system-one":
        if not settings.systemone_base_url:
            msg = "system-one: models need Settings.systemone_base_url"
            raise ValueError(msg)
        return _system_one_provider(
            settings.systemone_base_url, policy, api_key=settings.systemone_api_key
        )
    if not settings.azure_decision_endpoint:
        msg = "azure-decision: models need Settings.azure_decision_endpoint"
        raise ValueError(msg)
    if settings.azure_ad_token_provider is None:
        msg = "azure-decision: models need Settings.azure_ad_token_provider"
        raise ValueError(msg)
    return _system_one_provider(
        settings.azure_decision_endpoint.rstrip("/") + AZURE_DECISION_PATH,
        policy,
        auth=_TokenProviderAuth(settings.azure_ad_token_provider),
    )


def provider_factory(  # noqa: C901
    use_case: UseCase, policy: CallPolicy, settings: Settings
) -> Callable[[str], Provider[Any]]:
    """Return the factory that builds each provider with its SDK's retries off.

    :param use_case: the call site, for the gateway header.
    :param policy: the resolved policy, for the client timeouts.
    :param settings: the gateway routes, Azure credentials, and Together key.
    :returns: a factory from a provider name to the provider.
    :rtype: Callable[[str], Provider[Any]]

    It runs again for each event loop a model's requests run on (see
    ``PolicyModel``). The boto3 client is synchronous, so every loop in a process
    shares the first one built there, under a per-process lock. A forked child
    builds its own rather than share the parent's pooled connection.
    """
    bedrock_clients: dict[int, Any] = {}
    # One per process, so a child never waits on a lock held at the fork.
    bedrock_locks: dict[int, threading.Lock] = {}

    def factory(provider: str) -> Provider[Any]:  # noqa: PLR0911
        if provider in _OPENAI_PROVIDERS:
            return _openai_provider(
                settings.gateway_routes.get("openai"), use_case, policy
            )
        if provider in _AZURE_PROVIDERS:
            return _azure_provider(settings, policy)
        if provider == "anthropic":
            return _anthropic_provider(
                settings.gateway_routes.get("anthropic"), use_case
            )
        if provider == "bedrock":
            pid = os.getpid()
            with bedrock_locks.setdefault(pid, threading.Lock()):
                if (client := bedrock_clients.get(pid)) is None:
                    client = bedrock_clients[pid] = _bedrock_client(policy)
            return _bedrock_provider(client)
        if provider in {"google", "google-cloud"}:
            return _google_provider(provider, policy)
        if provider == "mistral":
            return _mistral_provider()
        if provider == "together":
            return _together_provider(settings)
        if provider in DECISION_PROVIDERS:
            return _decision_provider(provider, use_case, policy, settings)
        msg = (
            f"ol-llm does not build {provider!r} models; "
            f"supported providers are {sorted(SUPPORTED_PROVIDERS)}"
        )
        raise ValueError(msg)

    return factory


def _provider_model(
    model_id: str,
    override: Model | Mapping[str, Model] | None,
    factory: Callable[[str], Provider[Any]] | None,
) -> Model:
    if override is not None:
        return override if isinstance(override, Model) else override[model_id]
    if factory is None:  # pragma: no cover - set whenever override is None
        raise AssertionError
    return _infer(model_id, factory)


def _infer(model_id: str, factory: Callable[[str], Provider[Any]]) -> Model:
    """Build a provider model, as ``infer_model`` does for every other prefix.

    ``azure-decision:`` and ``typesafe:`` models are System One models on servers
    ol-llm knows, which ``infer_model`` has no prefix for. PydanticAI's own
    ``TypeSafeModel`` needs TypeSafe's SDK, while TypeSafe's API is System One.
    """
    provider, _, name = model_id.partition(":")
    if provider in _SYSTEM_ONE_SERVERS:
        from pydantic_ai.models.system_one import SystemOneModel  # noqa: PLC0415

        return SystemOneModel(
            name, provider=cast("SystemOneProvider", factory(provider))
        )
    return infer_model(model_id, provider_factory=factory)


def build_model(use_case: UseCase, *, settings: Settings | None = None) -> Model:
    """Build the model for a use case: the primary and any fallbacks, under policy.

    Build once per use case and reuse it: each call creates new provider clients.

    :param use_case: the call site.
    :param settings: overrides the configured settings, mainly for tests.
    :returns: a ``PolicyModel``, or a ``PolicyFallbackModel`` over one per model id
        when the use case declares fallbacks.
    :rtype: Model
    :raises ValueError: on a model id not in ``provider:model`` form or that the
        catalog lists as retired or as another kind than its provider builds
        (e.g. an embedding model, or a decision model under a chat provider),
        fallbacks of another kind than the primary, fallbacks behind a route
        that falls back on its own, a provider the library does not build, or an
        environment policy value that does not parse.
    """
    entries = catalog_entries(use_case, kind=None)
    policy = resolve_policy(use_case)
    override = _model_override.get()
    # The model records the environment of the settings it is built under: its
    # agent's spans take that one at build time, so its runs' root traces have
    # to as well, even after configure names another.
    settings = settings or get_settings()
    factory = (
        None if override is not None else provider_factory(use_case, policy, settings)
    )
    models = [
        PolicyModel(
            _provider_model(model_id, override, factory),
            use_case=use_case,
            model_id=model_id,
            catalog_entry=entry,
            policy=policy,
            # An override's models are the test's own and are not rebuilt.
            build=None if factory is None else partial(_infer, model_id, factory),
            environment=settings.environment,
        )
        for model_id, entry in zip(use_case.model_ids, entries, strict=True)
    ]
    if len(models) == 1:
        return models[0]
    return PolicyFallbackModel(*models, fallback_on=_fallback_on(use_case.model))


def _chain(model: Model) -> Sequence[Model]:
    return model.models if isinstance(model, FallbackModel) else (model,)


def call_site(model: Model) -> UseCase:
    """Return the use case a model was built for.

    :param model: a model from ``build_model``.
    :returns: the use case.
    :rtype: UseCase
    :raises TypeError: if the model did not come from ``build_model``.
    """
    return _primary(model).call_site


def model_environment(model: Model) -> str | None:
    """Return the environment of the settings a model was built with.

    :param model: a model from ``build_model``.
    :returns: the environment, or ``None`` for a ``PolicyModel`` built without
        one (e.g. by ``ol_llm.testing.policy_model``).
    :rtype: str | None
    :raises TypeError: if the model did not come from ``build_model``.
    """
    return _primary(model).environment


def _primary(model: Model) -> PolicyModel:
    primary = _chain(model)[0]
    if not isinstance(primary, PolicyModel):
        msg = f"{model!r} was not built by ol_llm.build_model"
        raise TypeError(msg)
    return primary


def catalog_tags(model: Model) -> tuple[str, ...]:
    """Return the trace tags for the catalog status of a model's chain.

    ``model_status:deprecated`` when any member is deprecated, and
    ``model_status:uncataloged`` when the catalog does not list one, so Opik
    filters and rules can find the traces that still need a catalog change. The
    tags describe the chain the use case names, whether or not a fallback answered,
    so they count traces to fix, not calls to each model.

    :param model: a model from ``build_model``.
    :returns: the tags, in a stable order.
    :rtype: tuple[str, ...]
    :raises TypeError: if a member of the chain did not come from ``build_model``.
    """
    entries = []
    for member in _chain(model):
        if not isinstance(member, PolicyModel):
            msg = f"{model!r} was not built by ol_llm.build_model"
            raise TypeError(msg)
        entries.append(member.catalog_entry)
    return status_tags(entries)


def instrumentation_settings(
    use_case: UseCase, environment: str | None = None
) -> InstrumentationSettings | None:
    """Return the settings that send a use case's model spans to Opik.

    :param use_case: the call site; its app is the Opik project.
    :param environment: the environment the spans carry; ``None`` takes the
        configured settings'.
    :returns: the settings, or ``None`` when tracing is off.
    :rtype: InstrumentationSettings | None
    """
    if (provider := tracer_provider(use_case.app, environment)) is None:
        return None
    content = include_content(use_case)
    return InstrumentationSettings(
        tracer_provider=provider,
        include_content=content,
        include_binary_content=content,
    )


def instrumentation(
    use_case: UseCase, environment: str | None = None
) -> list[AbstractCapability[Any]]:
    """Return the capability that sends a use case's model spans to Opik.

    :param use_case: the call site; its app is the Opik project.
    :param environment: the environment the spans carry; ``None`` takes the
        configured settings'.
    :returns: the ``Instrumentation`` capability, or nothing when tracing is off.
    :rtype: list[AbstractCapability[Any]]
    """
    if (settings := instrumentation_settings(use_case, environment)) is None:
        return []
    return [Instrumentation(settings=settings)]


def _uses_native_output(output_type: object) -> bool:
    # PydanticAI flattens nested sequences, so [NativeOutput(X), None] is native too.
    if isinstance(output_type, NativeOutput):
        return True
    if isinstance(output_type, Sequence) and not isinstance(output_type, str):
        return any(_uses_native_output(member) for member in output_type)
    return False


def _check_output_mode(output_type: object, model: Model) -> None:
    if not _uses_native_output(output_type):
        return
    for member in _chain(model):
        if not member.profile.get("supports_json_schema_output", False):
            label = getattr(member, "catalog_id", member.model_name)
            msg = f"{label} does not support NativeOutput; use ToolOutput"
            raise ValueError(msg)


_POLICY_SETTINGS = frozenset({"timeout"})
# What attribution_model_settings sends.
_ATTRIBUTION_SETTINGS = frozenset({"openai_user", "anthropic_metadata"})


@dataclass
class _RequestSettings(AbstractCapability[Any]):
    """A caller's model settings, applied to every request of a run.

    A capability, not ``Agent(model_settings=...)``, because the agent refuses a
    static ``tool_choice`` that forces any tool, output tools included, and
    capability settings are not checked. This makes the check that matters: a
    choice that forces function tools and leaves out every output tool makes each
    request call a function tool, so the run would never give a final response.
    """

    settings: ModelSettings

    def get_model_settings(self) -> ModelSettings:
        """Return the settings, merged over the agent's and under the run's."""
        return self.settings

    async def before_model_request(
        self,
        ctx: RunContext[Any],  # noqa: ARG002 - the hook's signature
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Refuse a ``tool_choice`` that forces only function tools.

        Checked per request against the settings the request will use, after the
        run's override, and every tool the agent has, whether it came from
        ``tools``, ``toolsets``, or a capability.

        :raises ValueError: if the choice forces a function tool and no output tool.
        """
        choice = (request_context.model_settings or {}).get("tool_choice")
        parameters = request_context.model_request_parameters
        # "required" sends every tool with a must-call-one choice, output tools
        # included; a list restricts the request to the tools it names.
        if choice == "required":
            selected = set(parameters.tool_defs)
        elif isinstance(choice, list):
            selected = set(choice)
        else:
            return request_context
        forced = selected & {tool.name for tool in parameters.function_tools}
        if forced and not selected & {tool.name for tool in parameters.output_tools}:
            msg = (
                f"tool_choice={choice!r} forces the function tools {sorted(forced)} "
                "and no output tool on every request, so the run would never give a "
                "final response; use ToolOrOutput or name an output tool"
            )
            raise ValueError(msg)
        return request_context


def _check_model_settings(settings: ModelSettings) -> None:
    if owned := sorted(_POLICY_SETTINGS & settings.keys()):
        msg = (
            f"model_settings may not set {owned}: the use case's policy sets it; "
            "override it with UseCase.timeout_seconds or "
            "OL_LLM_<USE_CASE>_TIMEOUT_SECONDS"
        )
        raise ValueError(msg)
    if owned := sorted(_ATTRIBUTION_SETTINGS & settings.keys()):
        msg = (
            f"model_settings may not set {owned}: the user id comes from "
            "Attribution.user_id"
        )
        raise ValueError(msg)


@overload
def build_agent(
    use_case: UseCase,
    *,
    instructions: str | None = None,
    tools: Sequence[Any] = (),
    toolsets: Sequence[Any] | None = None,
    capabilities: Sequence[Any] | None = None,
    model_settings: ModelSettings | None = None,
    output_validators: Sequence[OutputValidatorFunc[None, str]] = (),
    settings: Settings | None = None,
) -> Agent[None, str]: ...
@overload
def build_agent(
    use_case: UseCase,
    *,
    output_type: OutputSpec[OutputT],
    instructions: str | None = None,
    tools: Sequence[Any] = (),
    toolsets: Sequence[Any] | None = None,
    capabilities: Sequence[Any] | None = None,
    model_settings: ModelSettings | None = None,
    output_validators: Sequence[OutputValidatorFunc[None, OutputT]] = (),
    settings: Settings | None = None,
) -> Agent[None, OutputT]: ...
@overload
def build_agent(
    use_case: UseCase,
    *,
    deps_type: type[DepsT],
    instructions: str | None = None,
    tools: Sequence[Any] = (),
    toolsets: Sequence[Any] | None = None,
    capabilities: Sequence[Any] | None = None,
    model_settings: ModelSettings | None = None,
    output_validators: Sequence[OutputValidatorFunc[DepsT, str]] = (),
    settings: Settings | None = None,
) -> Agent[DepsT, str]: ...
@overload
def build_agent(
    use_case: UseCase,
    *,
    deps_type: type[DepsT],
    output_type: OutputSpec[OutputT],
    instructions: str | None = None,
    tools: Sequence[Any] = (),
    toolsets: Sequence[Any] | None = None,
    capabilities: Sequence[Any] | None = None,
    model_settings: ModelSettings | None = None,
    output_validators: Sequence[OutputValidatorFunc[DepsT, OutputT]] = (),
    settings: Settings | None = None,
) -> Agent[DepsT, OutputT]: ...
def build_agent(  # noqa: PLR0913
    use_case: UseCase,
    *,
    deps_type: type[Any] = _NO_DEPS,
    output_type: OutputSpec[Any] = str,
    instructions: str | None = None,
    tools: Sequence[Any] = (),
    toolsets: Sequence[Any] | None = None,
    capabilities: Sequence[Any] | None = None,
    model_settings: ModelSettings | None = None,
    output_validators: Sequence[OutputValidatorFunc[Any, Any]] = (),
    settings: Settings | None = None,
) -> Agent[Any, Any]:
    """Build a PydanticAI agent over the use case's model.

    The agent raises on a content-filtered response even when the provider sent
    partial text, retries invalid output on the same model
    ``use_case.output_retries`` times, and sends its spans to Opik unless tracing
    is off.

    Each call builds a new model with new provider clients. To build agents per run,
    e.g. for per-run instructions, build the model once with ``build_model`` and
    pass it to ``agent_over``.

    :param use_case: the call site.
    :param deps_type: the type of the run's dependencies.
    :param output_type: the output spec; ``ToolOutput`` is the default mode, and
        ``NativeOutput`` needs every model in the chain to support it.
    :param instructions: the agent's instructions.
    :param tools: function tools.
    :param toolsets: toolsets.
    :param capabilities: capabilities added after the library's own.
    :param model_settings: settings for every request the agent makes, e.g.
        ``max_tokens``; see ``agent_over``.
    :param output_validators: called on each output, in order; one that raises
        ``ModelRetry`` sends the output back to the model, within
        ``use_case.output_retries``. Under ``run_stream`` they are not retried,
        and they also see each partial output with ``ctx.partial_output`` set.
    :param settings: overrides the configured settings, mainly for tests.
    :returns: the agent.
    :rtype: Agent
    :raises ValueError: if ``NativeOutput`` is asked of a model that lacks it,
        ``model_settings`` sets what the library owns, or ``build_model`` rejects
        the use case.
    """
    return agent_over(
        build_model(use_case, settings=settings),
        deps_type=deps_type,
        output_type=output_type,
        instructions=instructions,
        tools=tools,
        toolsets=toolsets,
        capabilities=capabilities,
        model_settings=model_settings,
        output_validators=output_validators,
    )


@overload
def agent_over(
    model: Model,
    *,
    instructions: str | None = None,
    tools: Sequence[Any] = (),
    toolsets: Sequence[Any] | None = None,
    capabilities: Sequence[Any] | None = None,
    model_settings: ModelSettings | None = None,
    output_validators: Sequence[OutputValidatorFunc[None, str]] = (),
) -> Agent[None, str]: ...
@overload
def agent_over(
    model: Model,
    *,
    output_type: OutputSpec[OutputT],
    instructions: str | None = None,
    tools: Sequence[Any] = (),
    toolsets: Sequence[Any] | None = None,
    capabilities: Sequence[Any] | None = None,
    model_settings: ModelSettings | None = None,
    output_validators: Sequence[OutputValidatorFunc[None, OutputT]] = (),
) -> Agent[None, OutputT]: ...
@overload
def agent_over(
    model: Model,
    *,
    deps_type: type[DepsT],
    instructions: str | None = None,
    tools: Sequence[Any] = (),
    toolsets: Sequence[Any] | None = None,
    capabilities: Sequence[Any] | None = None,
    model_settings: ModelSettings | None = None,
    output_validators: Sequence[OutputValidatorFunc[DepsT, str]] = (),
) -> Agent[DepsT, str]: ...
@overload
def agent_over(
    model: Model,
    *,
    deps_type: type[DepsT],
    output_type: OutputSpec[OutputT],
    instructions: str | None = None,
    tools: Sequence[Any] = (),
    toolsets: Sequence[Any] | None = None,
    capabilities: Sequence[Any] | None = None,
    model_settings: ModelSettings | None = None,
    output_validators: Sequence[OutputValidatorFunc[DepsT, OutputT]] = (),
) -> Agent[DepsT, OutputT]: ...
def agent_over(  # noqa: PLR0913
    model: Model,
    *,
    deps_type: type[Any] = _NO_DEPS,
    output_type: OutputSpec[Any] = str,
    instructions: str | None = None,
    tools: Sequence[Any] = (),
    toolsets: Sequence[Any] | None = None,
    capabilities: Sequence[Any] | None = None,
    model_settings: ModelSettings | None = None,
    output_validators: Sequence[OutputValidatorFunc[Any, Any]] = (),
) -> Agent[Any, Any]:
    """Build the agent ``build_agent`` would, over a model already built.

    For agents built per run: every agent over one model shares its provider
    clients, where each ``build_agent`` call creates new ones.

    ``model_settings`` apply to every request, under the library's own: the policy
    timeout and the user id from ``Attribution`` are not the caller's to set. A
    ``tool_choice`` that forces a tool is applied too, which PydanticAI refuses in
    an agent's own settings: forcing the output tool is how a single structured
    call makes a model that thinks by default (Claude) call it. A forced function
    tool would be called on every request, so a run of the agent raises
    ``ValueError`` before its first request when the settings force one.

    :param model: a model from ``build_model``.
    :param deps_type: the type of the run's dependencies.
    :param output_type: the output spec.
    :param instructions: the agent's instructions.
    :param tools: function tools.
    :param toolsets: toolsets.
    :param capabilities: capabilities added after the library's own.
    :param model_settings: settings for every request the agent makes.
    :param output_validators: called on each output, in order; one that raises
        ``ModelRetry`` sends the output back to the model, within the use case's
        ``output_retries``. Under ``run_stream`` they are not retried, and they
        also see each partial output with ``ctx.partial_output`` set.
    :returns: the agent.
    :rtype: Agent
    :raises ValueError: if ``NativeOutput`` is asked of a model that lacks it,
        or ``model_settings`` sets ``timeout`` or a user id field.
    :raises TypeError: if the model did not come from ``build_model``.
    """
    primary = _primary(model)
    use_case = primary.call_site
    _check_output_mode(output_type, model)
    if model_settings:
        _check_model_settings(model_settings)
    agent: Agent[Any, Any] = Agent(
        model,
        output_type=output_type,
        instructions=instructions,
        deps_type=deps_type,
        name=use_case.name,
        retries={"output": use_case.output_retries},
        tools=tools,
        toolsets=toolsets,
        capabilities=[
            RaiseContentFilterError(),
            *instrumentation(use_case, primary.environment),
            *([_RequestSettings(model_settings)] if model_settings else []),
            *(capabilities or ()),
        ],
    )
    # None would take Agent.instrument_all()'s setting when tracing is off. With
    # tracing on, the Instrumentation capability takes precedence over this.
    agent.instrument = False
    for validator in output_validators:
        agent.output_validator(validator)
    return agent


def shared_model(use_case: UseCase) -> Model:
    """Return the model ``complete`` runs a use case on.

    Built on the first call for a use case and reused on every thread and event
    loop, since ``PolicyModel`` keeps a provider model per loop. A model is rebuilt
    after ``configure`` replaces the settings, or once its use case has fallen out
    of ``UseCaseCache``. Under ``override_models`` every call builds a new one, so an
    override never outlives its block.

    :param use_case: the call site.
    :returns: the model.
    :rtype: Model
    :raises ValueError: if ``build_model`` rejects the use case.
    """
    if _model_override.get() is not None:
        return build_model(use_case)
    settings = get_settings()
    with _shared_models_lock:
        return reuse_or_build(
            _shared_models,
            use_case,
            settings,
            lambda: build_model(use_case, settings=settings),
        )


def usage_limits(use_case: UseCase) -> UsageLimits:
    """Return the usage limits every run of the use case gets (spec §6.8).

    :param use_case: the call site.
    :returns: the limits.
    :rtype: UsageLimits
    """
    return UsageLimits(
        request_limit=use_case.request_limit, cost_limit=use_case.cost_limit
    )


def attribution_model_settings(attribution: Attribution) -> ModelSettings:
    """Return the model settings that send the user id to the provider (spec §4.1).

    The keys are provider-prefixed, so each model in a fallback chain reads its own
    and ignores the rest. Providers with no such field get nothing.

    :param attribution: the per-call fields.
    :returns: the settings, empty when there is no user id.
    :rtype: ModelSettings
    """
    if attribution.user_id is None:
        return ModelSettings()
    return cast(
        "ModelSettings",
        {
            "openai_user": attribution.user_id,
            "anthropic_metadata": {"user_id": attribution.user_id},
        },
    )


@contextmanager
def override_models(models: Model | Mapping[str, Model]) -> Generator[None]:
    """Make ``build_model`` use the given models in place of real providers.

    The models are still wrapped in ``PolicyModel``, so timeouts, retries, error
    classification, and fallback behave as in production.

    :param models: one model for every id, or a mapping from model id to model.
    """
    token = _model_override.set(models)
    try:
        yield
    finally:
        _model_override.reset(token)
