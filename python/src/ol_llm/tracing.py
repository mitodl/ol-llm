"""Tracing wiring: the configuration, and the OpenTelemetry pipeline every span uses.

Every call is recorded as OpenTelemetry spans (library spec §8.2 principle 5): the
call span ``ol_llm.traces`` opens, with the §4 attribution as attributes named in
``ol_llm.trace_attributes``, and PydanticAI's, embedding, and memory spans under
it. Each app gets a tracer provider whose span processors send every span to each
configured trace destination (``ol_llm.trace_destinations``), Opik by default. Opik
is used only when ``OPIK_URL_OVERRIDE`` names the instance (or an ``OPIK_API_KEY``
is set): the SDK's default is Comet's hosted Opik, and spans carry prompts and
completions. Otherwise that destination is left out with a warning, the others
keep their spans, and with none left runs are untraced. The provider's resource
names the app as ``service.name`` and ``Settings.environment`` as
``deployment.environment.name``, which Opik reads as the environment of a span sent
over OTLP from comet-ml/opik#9905 on.

Configuration is the environment: ``OL_LLM_TRACE_DESTINATIONS`` names the
destinations, ``OL_LLM_TRACE_CONTENT`` says whether traces carry content (a use case's
``trace_content=False`` turns it off for that use case alone), and
``OPIK_TRACK_DISABLE`` turns tracing off, as it turns off the Opik SDK. Our Opik
sits behind Keycloak at APISIX, which validates a client-credentials JWT on every
``/api`` request; ``OPIK_KEYCLOAK_TOKEN_URL``, ``OPIK_KEYCLOAK_CLIENT_ID``,
``OPIK_KEYCLOAK_CLIENT_SECRET``, and optionally ``OPIK_KEYCLOAK_SCOPE`` turn that on
for the Opik SDK and the span exporter from one token cache.

``OPIK_TRACK_DISABLE=true`` is the no-op mode for tests and local development: the
library opens no call spans and builds no exporter. It does not turn off Keycloak:
SDK calls the app makes itself (prompt sync, datasets, experiments) still send the
token.

Apps configure tracing at startup, often before a prefork worker pool forks. A
forked child gets new HTTP clients for the token endpoint and the span exporters,
whose pooled sockets the parent still uses. OpenTelemetry restarts its own batch
thread in the child.
"""

import logging
import os
import threading
import weakref
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType

from opentelemetry.context import Context
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult
from opentelemetry.trace import Link, SpanKind, TraceState
from opentelemetry.util.types import Attributes

import ol_llm.trace_destinations.opik_destination as _opik
from ol_llm.keycloak import (
    DEFAULT_TOKEN_LIFETIME_SECONDS,
    REFRESH_SKEW_SECONDS,
    TOKEN_REQUEST_TIMEOUT_SECONDS,
    HttpxBearerAuth,
    KeycloakClient,
    KeycloakTokens,
    RequestsBearerAuth,
)
from ol_llm.loops import register_at_fork
from ol_llm.policy import UseCase
from ol_llm.settings import get_settings
from ol_llm.trace_attributes import DEPLOYMENT_ENVIRONMENT_NAME
from ol_llm.trace_destinations import (
    DEFAULT_DESTINATIONS,
    CallTrace,
    DestinationSettings,
    FeedbackScore,
    TraceDestination,
    TraceRef,
    build_named_destinations,
    tracing_disabled,
)
from ol_llm.trace_destinations.interface import parse_bool, strip_content

__all__ = [
    "DEFAULT_TOKEN_LIFETIME_SECONDS",
    "REFRESH_SKEW_SECONDS",
    "TOKEN_REQUEST_TIMEOUT_SECONDS",
    "ActiveSampler",
    "ContentGate",
    "HttpxBearerAuth",
    "KeycloakClient",
    "KeycloakTokens",
    "RequestsBearerAuth",
    "TracingConfig",
    "active",
    "call_context",
    "configure_tracing",
    "content_allowed",
    "current_call",
    "destinations",
    "enabled",
    "flush",
    "get_tracing_config",
    "include_content",
    "log_feedback",
    "named_destinations",
    "opik_client",
    "reset",
    "tracer_provider",
]

logger = logging.getLogger(__name__)

_ENV_PREFIX = "OPIK_KEYCLOAK"
_CONTENT_ENV = "OL_LLM_TRACE_CONTENT"
_DESTINATIONS_ENV = "OL_LLM_TRACE_DESTINATIONS"


@dataclass(frozen=True, kw_only=True)
class TracingConfig:
    """Whether runs are traced, where to, how they authenticate, what they carry.

    The Opik URL and workspace are not here: the SDK reads them from its own
    environment (``OPIK_URL_OVERRIDE``, ``OPIK_WORKSPACE``) or config file, and the
    Opik destination reads them from the same place so the two cannot disagree.

    :param enabled: false turns tracing off: runs open no call span and export no
        spans. SDK calls outside a run still authenticate with ``keycloak``.
    :param keycloak: the client to authenticate with, whether or not tracing is
        enabled; ``None`` sends no credentials, for an Opik with nothing in front
        of it.
    :param include_content: whether traces carry prompts, completions, and tool
        arguments. On until the data-handling policy says otherwise.
    :param destinations: the trace destinations every span goes to, by name.
    """

    enabled: bool = True
    keycloak: KeycloakClient | None = None
    include_content: bool = True
    destinations: tuple[str, ...] = DEFAULT_DESTINATIONS

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "TracingConfig":
        """Read the configuration from the environment.

        Tracing is off when a named destination's backend turns it off, e.g.
        ``OPIK_TRACK_DISABLE`` for ``opik``.

        :param environ: the environment to read; ``os.environ`` when omitted. The
            SDK's own settings always come from the process environment and the
            SDK's config file, since that is where the SDK reads them.
        :returns: the configuration.
        :rtype: TracingConfig
        :raises ValueError: if the Keycloak variables are partly set, if
            ``OL_LLM_TRACE_CONTENT`` is not a boolean, or if
            ``OL_LLM_TRACE_DESTINATIONS`` names none or one not registered.
        """
        env = os.environ if environ is None else environ
        destinations = _parse_names(env.get(_DESTINATIONS_ENV))
        return cls(
            enabled=not tracing_disabled(destinations, env),
            keycloak=_keycloak_from_env(env),
            include_content=parse_bool(env.get(_CONTENT_ENV, "true"), _CONTENT_ENV),
            destinations=destinations,
        )


def _keycloak_from_env(env: Mapping[str, str]) -> KeycloakClient | None:
    required = ("TOKEN_URL", "CLIENT_ID", "CLIENT_SECRET")
    values = {name: env.get(f"{_ENV_PREFIX}_{name}") for name in required}
    if not any(values.values()):
        return None
    if missing := [f"{_ENV_PREFIX}_{name}" for name, v in values.items() if not v]:
        msg = f"{', '.join(missing)} must be set with the other {_ENV_PREFIX}_* values"
        raise ValueError(msg)
    return KeycloakClient(
        token_url=env[f"{_ENV_PREFIX}_TOKEN_URL"],
        client_id=env[f"{_ENV_PREFIX}_CLIENT_ID"],
        client_secret=env[f"{_ENV_PREFIX}_CLIENT_SECRET"],
        scope=env.get(f"{_ENV_PREFIX}_SCOPE") or None,
    )


def _parse_names(value: str | None) -> tuple[str, ...]:
    if value is None:
        return DEFAULT_DESTINATIONS
    names = tuple(name.strip() for name in value.split(",") if name.strip())
    if not names:
        msg = f"{_DESTINATIONS_ENV} names no trace destination"
        raise ValueError(msg)
    return names


class ActiveSampler(Sampler):
    """Records spans only while every destination has tracing on.

    A destination with a runtime switch, e.g. ``opik.set_tracing_active(False)``,
    turns recording off; a run opens no call span meanwhile, and this keeps its
    model spans from being exported on their own as unattached traces.
    """

    def should_sample(  # noqa: PLR0913, PLR0917
        self,
        parent_context: Context | None,  # noqa: ARG002
        trace_id: int,  # noqa: ARG002
        name: str,  # noqa: ARG002
        kind: SpanKind | None = None,  # noqa: ARG002
        attributes: Attributes = None,
        links: Sequence[Link] | None = None,  # noqa: ARG002
        trace_state: TraceState | None = None,  # noqa: ARG002
    ) -> SamplingResult:
        """Sample every span while tracing is active, none otherwise."""
        if not active():
            return SamplingResult(Decision.DROP)
        return SamplingResult(Decision.RECORD_AND_SAMPLE, attributes)

    def get_description(self) -> str:
        """Name the sampler."""
        return "ActiveSampler"


@dataclass
class _Tracing:
    config: TracingConfig
    tokens: KeycloakTokens | None
    named: dict[str, TraceDestination]
    providers: dict[tuple[str, str], TracerProvider] = field(default_factory=dict)
    used: bool = False
    sdk_client_used: bool = False

    @property
    def destinations(self) -> tuple[TraceDestination, ...]:
        return tuple(self.named.values())

    def close(self) -> None:
        for provider in self.providers.values():
            provider.shutdown()
        for destination in self.destinations:
            destination.shutdown()
        if self.sdk_client_used:
            _opik.release_sdk_auth(self.tokens)
        if self.tokens is not None:
            self.tokens.close()


_lock = threading.RLock()
_tracing: _Tracing | None = None


def configure_tracing(config: TracingConfig | None = None) -> None:
    """Set up tracing for this process.

    Call it at startup, before anything uses the Opik SDK (the SDK reads its client
    hooks when it first builds its HTTP client) and before building agents (each
    agent keeps the instrumentation it was built with). Without this call, tracing
    reads the environment the first time it is needed.

    :param config: the configuration; read from the environment when omitted.
    :raises ValueError: if the environment does not parse, or a destination is
        not registered.
    :raises RuntimeError: if tracing was already used under a different
        configuration. The configuration in effect stays as it was.
    """
    global _tracing
    config = config if config is not None else TracingConfig.from_env()
    with _lock:
        if _tracing is not None:
            if _tracing.config == config:
                return
            if _tracing.used:
                msg = (
                    "Tracing was already used with a different configuration; "
                    "call configure_tracing before building agents or running them"
                )
                raise RuntimeError(msg)
        # Start the new state before closing the old, so a failure keeps the old.
        previous, _tracing = _tracing, _start(config)
        if previous is not None:
            previous.close()


def _start(config: TracingConfig) -> _Tracing:
    tokens = KeycloakTokens(config.keycloak) if config.keycloak else None
    named = build_named_destinations(
        config.destinations, DestinationSettings(environ=os.environ, tokens=tokens)
    )
    return _Tracing(config=config, tokens=tokens, named=named)


def _state() -> _Tracing:
    """Return the tracing state, marking the configuration as used."""
    global _tracing  # noqa: PLW0603
    with _lock:
        if _tracing is None:
            _tracing = _start(TracingConfig.from_env())
        _tracing.used = True
        return _tracing


def get_tracing_config() -> TracingConfig:
    """Return the tracing configuration, reading the environment on first use.

    :returns: the configuration.
    :rtype: TracingConfig
    :raises ValueError: if nothing was configured and the environment does not
        parse.
    """
    return _state().config


def opik_client() -> _opik.OpikClient:
    """Return the Opik SDK's global client, with the configuration settled first.

    For the Opik adapters of the other seams (prompts, evaluation). Settling the
    configuration registers the Keycloak hook, which the SDK reads only when it
    builds its client, so every SDK call outside a traced run gets the same token
    as the runs, with tracing on or off.

    :returns: the client.
    :rtype: opik.Opik
    :raises OpikNotConfiguredError: if ``OPIK_URL_OVERRIDE`` is not set, since the
        SDK would then use Comet's hosted Opik; a ``ValueError``.
    :raises ValueError: if Keycloak is configured alongside ``OPIK_API_KEY``.
    """
    _opik.require_configured()
    with _lock:
        state = _state()
        if not state.sdk_client_used:
            _opik.install_sdk_auth(state.tokens)
            state.sdk_client_used = True
    return _opik.global_client()


def enabled() -> bool:
    """Return whether runs are traced.

    :returns: the configured value.
    :rtype: bool
    """
    return _state().config.enabled


def destinations() -> tuple[TraceDestination, ...]:
    """Return the configured trace destinations.

    :returns: the destinations, in configured order.
    :rtype: tuple[TraceDestination, ...]
    """
    return _state().destinations


def named_destinations() -> Mapping[str, TraceDestination]:
    """Return the configured trace destinations by the names they are configured as.

    :returns: each destination, under its name, in configured order.
    :rtype: Mapping[str, TraceDestination]
    """
    return MappingProxyType(_state().named)


def active() -> bool:
    """Return whether calls are traced right now.

    That is, tracing is enabled, at least one destination was built, and no
    destination's runtime switch is off.

    :returns: whether to trace.
    :rtype: bool
    """
    state = _state()
    return (
        state.config.enabled
        and bool(state.destinations)
        and all(d.active() for d in state.destinations)
    )


def tracer_provider(app: str, environment: str | None = None) -> TracerProvider | None:
    """Return the tracer provider for an app's spans.

    One per app and environment, so after ``ol_llm.settings.configure`` names
    another environment, agents built from then on get a provider whose spans
    carry it. Each lives until ``reset``: an agent built under an earlier
    environment, or with explicit settings, still sends its spans through its
    provider, and a provider that was shut down drops them.

    :param app: the app; a span outside any call goes to its project.
    :param environment: the environment the spans carry, e.g. from settings passed
        to ``build_agent``; ``None`` takes the configured settings'.
    :returns: the provider, or ``None`` when tracing is off or no destination
        remains (each named one was not configured).
    :rtype: TracerProvider | None
    """
    with _lock:
        state = _state()
        if not state.config.enabled or not state.destinations:
            return None
        key = (app, environment or get_settings().environment)
        if (provider := state.providers.get(key)) is None:
            provider = state.providers[key] = _build_provider(*key, state)
        return provider


def _build_provider(app: str, environment: str, state: _Tracing) -> TracerProvider:
    provider = TracerProvider(
        resource=Resource.create(
            {SERVICE_NAME: app, DEPLOYMENT_ENVIRONMENT_NAME: environment}
        ),
        sampler=ActiveSampler(),
    )
    for destination in state.destinations:
        provider.add_span_processor(ContentGate(destination.span_processor(app)))
    return provider


call_context: ContextVar[CallTrace | None] = ContextVar(
    "ol_llm_current_call", default=None
)
"""The traced call the caller is inside, which ``ol_llm.traces`` sets."""


def current_call() -> CallTrace | None:
    """Return the traced call the caller is inside, ``None`` outside one.

    ``None`` too inside a call that is not traced, even one inside a traced call.

    :returns: the call.
    :rtype: CallTrace | None
    """
    return call_context.get()


def content_allowed() -> bool:
    """Return whether the call this runs inside lets a span opened here carry content.

    ``False`` inside a traced call whose use case keeps content out of its traces
    (``UseCase.trace_content``), so a call or memory operation nested in it keeps
    its content out too. ``include_content`` still decides outside such a call.

    :returns: whether the enclosing call allows content.
    :rtype: bool
    """
    call = call_context.get()
    return call is None or call.content


class ContentGate(SpanProcessor):
    """Strips content from a span started inside a call that keeps content out.

    The library leaves content off the spans it opens there itself, but an
    embedder or agent built for another use case records under that use case's
    setting, fixed when it was built, e.g. PydanticAI's embedding span keeps the
    texts it embedded. A destination gets such a span through
    ``trace_destinations.interface.strip_content``.

    :param destination: the destination's span processor.
    """

    def __init__(self, destination: SpanProcessor) -> None:
        """Wrap the destination's processor."""
        self._destination = destination
        self._lock = threading.Lock()
        self._gated: set[int] = set()
        _gates.add(self)

    def _after_fork(self) -> None:
        # A lock another thread held at the fork stays held in the child, and
        # the parent's open spans never end here.
        self._lock = threading.Lock()
        self._gated = set()

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        """Note whether the span starts inside a call that keeps content out."""
        if not content_allowed() and span.context is not None:
            with self._lock:
                self._gated.add(span.context.span_id)
        self._destination.on_start(span, parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        """Hand the destination the span, without content if it was gated."""
        gated = False
        if span.context is not None:
            with self._lock:
                gated = span.context.span_id in self._gated
                self._gated.discard(span.context.span_id)
        self._destination.on_end(strip_content(span) if gated else span)

    def shutdown(self) -> None:
        """Shut down the destination's processor."""
        self._destination.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        """Flush the destination's processor."""
        return self._destination.force_flush(timeout_millis)


def include_content(use_case: UseCase | None = None) -> bool:
    """Return whether traces carry prompts, completions, and tool arguments.

    :param use_case: the call site; its ``trace_content=False`` turns content off
        for its calls alone.
    :returns: the configured value, and the use case's.
    :rtype: bool
    """
    configured = _state().config.include_content
    return configured and (use_case is None or use_case.trace_content)


def log_feedback(
    trace: TraceRef, name: str, value: float, *, reason: str | None = None
) -> None:
    """Record a score on a call's trace, e.g. a learner's rating of a chat reply.

    ``trace`` is the ``ChatTrace.trace`` the call yielded, kept until the feedback
    arrives (e.g. ``TraceRef(**stored)``). Only the destination that named the
    trace records it, so nothing is recorded (and a warning is logged) when this
    process has no destination by that name, and nothing when calls are not traced
    (``active``). The
    reason is content (a learner's comment), so it is left out when the call kept
    content out of its trace or this process's ``include_content`` is false. Sent
    in the background: call ``flush`` before a short-lived process exits.

    :param trace: the trace.
    :param name: what is scored, e.g. ``user-rating``.
    :param value: the score, e.g. 1 for a like and 0 for a dislike.
    :param reason: why, e.g. the learner's comment.
    """
    if not active():
        return
    if (destination := named_destinations().get(trace.destination)) is None:
        logger.warning(
            "Feedback %r is not recorded: trace destination %r, which named the "
            "trace, is not configured in this process",
            name,
            trace.destination,
        )
        return
    keep_reason = trace.content and include_content()
    score = FeedbackScore(
        name=name, value=value, reason=reason if keep_reason else None
    )
    destination.log_feedback(trace, score)


def flush(timeout_millis: int = 30_000) -> bool:
    """Send every buffered call trace and span now.

    For short-lived processes (a Celery task, a CLI) that may exit before the
    background senders run. Long-running processes need not call it. Also sends
    what each destination buffers itself, and what the Opik SDK buffered for the
    other seams (scores, experiments) once they used it through ``opik_client``.

    :param timeout_millis: how long each destination, the Opik SDK and each span
        exporter may wait.
    :returns: whether every one finished within the timeout.
    :rtype: bool
    """
    with _lock:
        state = _tracing
    if state is None:
        return True
    flushed = [d.flush(timeout_millis) for d in state.destinations]
    # The Opik destination already flushed the SDK's one global client, and a
    # second flush would wait a second full timeout while Opik is unreachable.
    opik_flushed = any(isinstance(d, _opik.OpikDestination) for d in state.destinations)
    if state.sdk_client_used and not opik_flushed:
        flushed.append(_opik.flush_sdk(timeout_millis))
    with _lock:
        providers = list(state.providers.values())
    flushed.extend(provider.force_flush(timeout_millis) for provider in providers)
    return all(flushed)


def reset() -> None:
    """Forget the configuration and shut down every provider. For tests."""
    global _tracing  # noqa: PLW0603
    with _lock:
        if _tracing is not None:
            _tracing.close()
        _tracing = None


_gates: "weakref.WeakSet[ContentGate]" = weakref.WeakSet()


def _after_fork_in_child() -> None:
    global _lock  # noqa: PLW0603
    _lock = threading.RLock()
    for gate in list(_gates):
        gate._after_fork()  # noqa: SLF001


register_at_fork(after_in_child=_after_fork_in_child)
