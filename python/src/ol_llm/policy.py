"""Use cases and the timeout and retry policy every model call runs under.

The values and their resolution order are the error contract (spec §3.2 rule 1) as
turned into types by the call contract (spec §6.2).
"""

import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal, TypeVar

Profile = Literal["request", "batch"]

_ENV_PREFIX = "OL_LLM"
_RESERVED_NAMES = frozenset({"request", "batch"})
_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")

MODEL_ID_MAX_CHARS = 512
"""The longest model id a use case accepts.

An application can build a use case from a request's model id, so the id is caller
input. 512 matches the longest id learn-ai stores (``LLMModel.litellm_id``).
"""

MAX_FALLBACK_MODELS = 8
"""The most fallback models a use case may name.

An application can build a use case from a request, so the chain is caller input,
and each fallback is a model built, checked and possibly called.
"""


@dataclass(frozen=True, kw_only=True)
class CallPolicy:
    """The resolved limits for one model call.

    :param timeout_seconds: bound on one attempt; on a stream, on the gap between
        chunks.
    :param max_retries: attempts after the first, on retryable failures only.
    :param max_backoff_seconds: on the request profile, the total time spent
        waiting between attempts; on the batch profile, the cap on each wait.
    """

    timeout_seconds: float
    max_retries: int
    max_backoff_seconds: float


PROFILE_DEFAULTS: Mapping[Profile, CallPolicy] = {
    "request": CallPolicy(timeout_seconds=60, max_retries=2, max_backoff_seconds=10),
    "batch": CallPolicy(timeout_seconds=300, max_retries=5, max_backoff_seconds=300),
}


@dataclass(frozen=True, kw_only=True)
class UseCase:
    """One LLM call site, declared once as a module-level constant.

    Of its fields, only ``model`` may come from request input, e.g. a chat request
    naming its model. ``fallback_models`` and every other field must be defined by
    the application: ol-llm keeps a use case whose models the catalog all lists in
    a cache tier callers can't evict, which assumes there are only so many of them.

    :param app: the application, e.g. ``learn-ai``. Becomes the Opik project.
    :param name: the use case, e.g. ``course-translation``: lowercase letters, digits,
        and hyphens. Names the environment overrides, so it may not be ``request`` or
        ``batch``, and goes in a request header.
    :param profile: ``request`` for a user waiting on the answer, ``batch`` for
        pipelines and background jobs.
    :param model: the model id in PydanticAI form, ``provider:model``, at most
        ``MODEL_ID_MAX_CHARS`` characters. The model catalog (``ol_llm.catalog``)
        need not list it, but must not list it as retired.
    :param fallback_models: model ids tried in order once the primary has spent its
        retries on a rate limit or an outage, at most ``MAX_FALLBACK_MODELS``.
        Empty means no fallback, and must be empty when the primary's route falls
        back on its own. That is checked only for a primary the catalog lists,
        since the catalog records the route.
    :param timeout_seconds: overrides the profile default; needs ``policy_reason``.
    :param max_retries: overrides the profile default; needs ``policy_reason``.
    :param max_backoff_seconds: overrides the profile default; needs
        ``policy_reason``.
    :param policy_reason: why this use case departs from its profile's defaults.
    :param output_retries: validation retries on the same model before the call
        fails with ``LLMInvalidOutput``.
    :param request_limit: model requests allowed per run.
    :param cost_limit: dollar ceiling per run. Unset in phase one, where budgets
        are alerts only. PydanticAI only warns when it has no price for the model,
        so this enforces nothing for a model genai-prices does not price.
    :param trace_content: ``False`` keeps this use case's prompts, completions,
        tool arguments, call input and output, and error messages out of its
        traces even when ``OL_LLM_TRACE_CONTENT`` is on, e.g. for a call whose
        input holds a learner's answer to a graded problem (library spec §5.4
        item 4). The spans keep their attribution, model, usage and error types.
        Every span ol-llm's tracer providers record inside the call loses its
        content too, including those of library calls, memory operations, and
        embedders or agents built for other use cases. Spans the app records
        itself (``@opik.track``, its own OpenTelemetry instrumentation) keep
        theirs, and so does work handed to another thread without
        ``contextvars.copy_context().run``, which leaves the call. A parent
        agent that calls this one as a tool records the tool's arguments and
        result under its own setting, and a note written after the call returns
        is traced under ``OL_LLM_TRACE_CONTENT``.
        ``True`` follows
        ``OL_LLM_TRACE_CONTENT``; it cannot turn content on.
    """

    app: str
    name: str
    profile: Profile
    model: str
    fallback_models: Sequence[str] = ()
    timeout_seconds: float | None = None
    max_retries: int | None = None
    max_backoff_seconds: float | None = None
    policy_reason: str | None = None
    output_retries: int = 1
    request_limit: int | None = 50
    cost_limit: Decimal | None = None
    trace_content: bool = True
    _env_name: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate the declaration so a bad one fails at import, not on first call.

        :raises ValueError: on a malformed or reserved name, an unknown profile, a
            model id longer than ``MODEL_ID_MAX_CHARS``, more than
            ``MAX_FALLBACK_MODELS`` fallbacks, a policy override without a reason, or
            an out-of-range value.
        :raises TypeError: if ``trace_content`` is not a bool.
        """
        self._check_identity()
        overrides = (self.timeout_seconds, self.max_retries, self.max_backoff_seconds)
        if any(value is not None for value in overrides) and not self.policy_reason:
            msg = (
                f"Use case {self.name!r} overrides its profile's timeout or retry "
                "defaults, so it must give a policy_reason"
            )
            raise ValueError(msg)
        if not isinstance(self.trace_content, bool):
            # A string such as "false" read from settings would keep content on.
            msg = f"UseCase.trace_content must be a bool, not {self.trace_content!r}"
            raise TypeError(msg)
        if self.output_retries < 0:
            msg = "UseCase.output_retries must not be negative"
            raise ValueError(msg)
        object.__setattr__(self, "fallback_models", tuple(self.fallback_models))
        if len(self.fallback_models) > MAX_FALLBACK_MODELS:
            msg = (
                f"UseCase.fallback_models may name at most {MAX_FALLBACK_MODELS}, "
                f"not {len(self.fallback_models)}"
            )
            raise ValueError(msg)
        for field_name, model_id in (
            ("model", self.model),
            *(("fallback_models", fallback) for fallback in self.fallback_models),
        ):
            if len(model_id) > MODEL_ID_MAX_CHARS:
                # The id may come from a request, so it is not repeated here.
                msg = (
                    f"UseCase.{field_name} ids must be at most {MODEL_ID_MAX_CHARS} "
                    f"characters, not {len(model_id)}"
                )
                raise ValueError(msg)
        object.__setattr__(self, "_env_name", self.name.upper().replace("-", "_"))
        _check_policy_values(
            f"use case {self.name!r}",
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            max_backoff_seconds=self.max_backoff_seconds,
        )

    def _check_identity(self) -> None:
        if not self.app:
            msg = "UseCase.app must not be empty"
            raise ValueError(msg)
        if not _NAME.fullmatch(self.name):
            msg = (
                "UseCase.name must be lowercase letters, digits, and hyphens, "
                f"e.g. 'course-translation', not {self.name!r}"
            )
            raise ValueError(msg)
        if self.name in _RESERVED_NAMES:
            msg = f"UseCase.name may not be {self.name!r}, which is a profile name"
            raise ValueError(msg)
        if self.profile not in PROFILE_DEFAULTS:
            msg = f"UseCase.profile must be 'request' or 'batch', not {self.profile!r}"
            raise ValueError(msg)

    @property
    def model_ids(self) -> tuple[str, ...]:
        """The primary model followed by its fallbacks, in the order tried."""
        return (self.model, *self.fallback_models)

    @property
    def env_name(self) -> str:
        """The use case name as it appears in ``OL_LLM_<USE_CASE>_<SETTING>``."""
        return self._env_name


def resolve_policy(
    use_case: UseCase, environ: Mapping[str, str] | None = None
) -> CallPolicy:
    """Resolve a use case's timeout and retry values; later sources win.

    1. the profile default;
    2. a value set on the use case;
    3. ``OL_LLM_<PROFILE>_<SETTING>``;
    4. ``OL_LLM_<USE_CASE>_<SETTING>``.

    Call sites not built on PydanticAI apply the result to their own client.

    :param use_case: the call site.
    :param environ: the environment to read; ``os.environ`` when omitted.
    :returns: the effective policy.
    :rtype: CallPolicy
    :raises ValueError: if an environment value does not parse or is out of range.
    """
    env = os.environ if environ is None else environ
    default = PROFILE_DEFAULTS[use_case.profile]
    scopes = (use_case.profile.upper(), use_case.env_name)

    timeout = _env_override(env, scopes, "TIMEOUT_SECONDS", float)
    if timeout is None:
        timeout = (
            default.timeout_seconds
            if use_case.timeout_seconds is None
            else use_case.timeout_seconds
        )
    retries = _env_override(env, scopes, "MAX_RETRIES", int)
    if retries is None:
        retries = (
            default.max_retries
            if use_case.max_retries is None
            else use_case.max_retries
        )
    backoff = _env_override(env, scopes, "MAX_BACKOFF_SECONDS", float)
    if backoff is None:
        backoff = (
            default.max_backoff_seconds
            if use_case.max_backoff_seconds is None
            else use_case.max_backoff_seconds
        )
    _check_policy_values(
        f"the resolved policy for {use_case.name!r}",
        timeout_seconds=timeout,
        max_retries=retries,
        max_backoff_seconds=backoff,
    )
    return CallPolicy(
        timeout_seconds=timeout, max_retries=retries, max_backoff_seconds=backoff
    )


def worst_case_seconds(
    use_case: UseCase, environ: Mapping[str, str] | None = None
) -> float:
    """Return the longest one model request can take under the policy (spec §6.2).

    Every attempt runs to its timeout and every wait is as long as the policy
    allows, on the primary and then on each fallback: 190 s on the request profile
    and 3,300 s on the batch profile at the defaults, per model. A Celery time
    limit, an arq ``job_timeout``, or a Dagster ``dagster/max_runtime`` has to sit
    above this times the model requests the job makes, or it kills a call the
    policy is still retrying. A run that counts tokens before each request
    (``UsageLimits(count_tokens_before_request=True)``) makes the count under the
    same policy with its own retries, so double the figure for such a run.

    :param use_case: the call site.
    :param environ: the environment to read; ``os.environ`` when omitted.
    :returns: the worst case in seconds.
    :rtype: float
    """
    policy = resolve_policy(use_case, environ)
    waits = (
        policy.max_backoff_seconds
        if use_case.profile == "request"
        else policy.max_retries * policy.max_backoff_seconds
    )
    per_model = (policy.max_retries + 1) * policy.timeout_seconds + waits
    return per_model * len(use_case.model_ids)


_Number = TypeVar("_Number", int, float)


def _env_override(
    env: Mapping[str, str],
    scopes: tuple[str, str],
    setting: str,
    parse: type[_Number],
) -> _Number | None:
    """Return the most specific environment value for a setting, if any is set."""
    value: _Number | None = None
    for scope in scopes:
        name = f"{_ENV_PREFIX}_{scope}_{setting}"
        if (raw := env.get(name)) is None:
            continue
        try:
            value = parse(raw)
        except ValueError as exc:
            msg = f"{name}={raw!r} is not a valid {parse.__name__}"
            raise ValueError(msg) from exc
    return value


def _check_policy_values(
    source: str,
    *,
    timeout_seconds: float | None,
    max_retries: int | None,
    max_backoff_seconds: float | None,
) -> None:
    if timeout_seconds is not None and not (
        math.isfinite(timeout_seconds) and timeout_seconds > 0
    ):
        msg = f"timeout_seconds for {source} must be a positive number"
        raise ValueError(msg)
    if max_retries is not None and max_retries < 0:
        msg = f"max_retries for {source} must not be negative"
        raise ValueError(msg)
    if max_backoff_seconds is not None and not (
        math.isfinite(max_backoff_seconds) and max_backoff_seconds >= 0
    ):
        msg = f"max_backoff_seconds for {source} must be a non-negative number"
        raise ValueError(msg)
