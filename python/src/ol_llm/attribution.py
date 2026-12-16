"""The attribution schema (spec §4): the fields every LLM call carries.

``app`` and ``use_case`` come from the ``UseCase``, ``environment`` from ``Settings``,
and the per-call fields from ``Attribution``. Model and provider are emitted by
PydanticAI on its spans. Tags carry only the low-cardinality fields; identifiers go
in metadata and never in tags or metric labels.
"""

import hashlib
import hmac
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from ol_llm.policy import CallPolicy, UseCase
from ol_llm.settings import Settings, get_settings

DegradedReason = Literal["fallback_model", "embedded_prompt", "partial_output"]

ANONYMOUS_USER_ID_PREFIX = "anon-"
"""Starts every anonymous ``user_id``. No colon, so an app can put the id in a
Channels group name."""

USE_CASE_HEADER = "X-OL-LLM-Use-Case"
"""Sent on every gateway request so the gateway can label its token metrics."""

MetadataValue = str | int | float | bool

UNKNOWN_PROMPT_FIELD = "unknown"
"""The override keys' value for a replaced prompt with no name or version."""


@dataclass(frozen=True, kw_only=True)
class Attribution:
    """The per-call attribution fields.

    :param user_id: a pseudonymous, stable user id: the platform's global user id
        for a signed-in user, or ``anonymous_user_id`` of the session for an
        anonymous one. Never an email, username, or raw session key.
    :param thread_id: the conversation, for chat.
    :param run_id: the batch run, e.g. a Dagster run id or Celery task id.
    """

    user_id: str | None = None
    thread_id: str | None = None
    run_id: str | None = None


NO_ATTRIBUTION = Attribution()


def anonymous_user_id(
    session_identifier: str,
    *,
    version: str | None = None,
    settings: Settings | None = None,
) -> str:
    """Return the ``user_id`` for an anonymous user.

    ``anon-v<version>-`` followed by the hex HMAC-SHA256 of the session identifier
    under that version of the platform-wide key, so the same identifier gives the
    same id in every app and the identifier (often the session cookie's value)
    can't be recovered from the id. Two apps' ids for one visitor match only when
    both hash an identifier they share under the same version; each app's own
    session key does not.

    While ``current`` moves to a new key, an app that wants a visitor's history
    to join across the switch can record the id under the old version too, by
    passing it as ``version``.

    :param session_identifier: what identifies the anonymous user to the app, e.g.
        the Django session key.
    :param version: the key version to hash under; the keyring's ``current`` when
        omitted.
    :param settings: the settings whose keyring to use; the configured ones when
        omitted.
    :returns: the pseudonymous id.
    :rtype: str
    :raises ValueError: if the settings have no ``anonymous_id_keyring``
        (``OL_LLM_ANONYMOUS_ID_KEYRING``), or it has no key for ``version``.
    """
    keyring = (settings or get_settings()).anonymous_id_keyring
    if keyring is None:
        msg = "OL_LLM_ANONYMOUS_ID_KEYRING must be set to derive an anonymous user id"
        raise ValueError(msg)
    version = keyring.current if version is None else version
    if (key := keyring.keys.get(version)) is None:
        msg = f"The anonymous id keyring has no key version {version!r}"
        raise ValueError(msg)
    digest = hmac.new(
        key.encode(), session_identifier.encode(), hashlib.sha256
    ).hexdigest()
    return f"{ANONYMOUS_USER_ID_PREFIX}v{version}-{digest}"


@dataclass(frozen=True, kw_only=True)
class TraceFields:
    """What the root trace of a run is opened with.

    :param project_name: the Opik project, which is the app.
    :param environment: Opik's native environment field.
    :param tags: ``key:value`` filter tags.
    :param metadata: everything else, as ``opik.metadata.*``.
    :param thread_id: Opik's native thread field, for conversations.
    """

    project_name: str
    environment: str
    tags: Sequence[str]
    metadata: Mapping[str, MetadataValue]
    thread_id: str | None


def trace_fields(  # noqa: PLR0913
    use_case: UseCase,
    *,
    environment: str,
    policy: CallPolicy,
    attribution: Attribution = NO_ATTRIBUTION,
    model_tags: Sequence[str] = (),
    prompt_name: str | None = None,
    prompt_version: str | None = None,
    prompt_override: bool = False,
) -> TraceFields:
    """Build the root-trace fields for one run.

    The resolved policy goes in metadata so an environment override is visible on
    the trace.

    :param use_case: the call site.
    :param environment: the deployment environment.
    :param policy: the policy the run resolved to.
    :param attribution: the per-call fields.
    :param model_tags: tags for the models' catalog status, from
        ``ol_llm.models.catalog_tags``.
    :param prompt_name: the managed prompt the run uses, if any.
    :param prompt_version: that prompt's version, when known.
    :param prompt_override: whether a per-request override replaced that prompt's
        text; marks the trace with ``prompt_override`` metadata and tag, and names
        the replaced prompt as ``prompt_override_name`` and
        ``prompt_override_version``.
    :returns: the fields to open the root trace with.
    :rtype: TraceFields
    """
    metadata: dict[str, MetadataValue] = {
        "app": use_case.app,
        "use_case": use_case.name,
        "environment": environment,
        "policy_timeout_seconds": policy.timeout_seconds,
        "policy_max_retries": policy.max_retries,
        "policy_max_backoff_seconds": policy.max_backoff_seconds,
    }
    if attribution.user_id is not None:
        metadata["user_id"] = attribution.user_id
    if attribution.run_id is not None:
        metadata["run_id"] = attribution.run_id
    if prompt_name is not None:
        metadata["prompt_name"] = prompt_name
    if prompt_version is not None:
        metadata["prompt_version"] = prompt_version
    if prompt_override:
        # Under their own keys too: a later call in a caller's trace replaces
        # prompt_name and prompt_version there, and these must still name what
        # the override replaced.
        # Both are always written, so neither keeps a value from an earlier
        # override in the same trace.
        metadata["prompt_override"] = True
        metadata["prompt_override_name"] = prompt_name or UNKNOWN_PROMPT_FIELD
        metadata["prompt_override_version"] = prompt_version or UNKNOWN_PROMPT_FIELD
    return TraceFields(
        project_name=use_case.app,
        environment=environment,
        tags=(
            f"app:{use_case.app}",
            f"use_case:{use_case.name}",
            f"env:{environment}",
            *model_tags,
            *(("prompt_override:true",) if prompt_override else ()),
        ),
        metadata=metadata,
        thread_id=attribution.thread_id,
    )


def degraded_metadata(
    reasons: Sequence[DegradedReason],
) -> Mapping[str, MetadataValue]:
    """Build the trace metadata that marks a degraded result.

    :param reasons: why the result is degraded; empty when it is not.
    :returns: ``degraded`` and ``degraded_reason`` when there is a reason, else
        nothing.
    :rtype: Mapping[str, MetadataValue]
    """
    if not reasons:
        return {}
    return {"degraded": True, "degraded_reason": ",".join(dict.fromkeys(reasons))}
