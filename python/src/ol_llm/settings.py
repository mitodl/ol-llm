"""Deployment configuration: the environment name and how each provider is reached.

The library reads ``OL_LLM_*`` environment variables by default. A host that keeps
its configuration elsewhere (Django settings, a Dagster resource) builds a
``Settings`` itself and passes it to ``configure`` at startup.

Provider credentials are not read here. Each provider SDK reads its own variables
(``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``, ``AZURE_OPENAI_ENDPOINT``,
``GOOGLE_API_KEY``, ``MISTRAL_API_KEY``, ``TOGETHER_API_KEY``), and Bedrock and
Vertex use the default credential chain, which covers IRSA and workload identity.
A host that configures in code can pass Together's key and an Azure token provider
on ``Settings`` instead.

Decision models on the System One API have no provider SDK, so where they are
served is set here: ``OL_LLM_AZURE_DECISION_ENDPOINT`` for ``azure-decision:``
models on an Azure Foundry account, and ``OL_LLM_SYSTEMONE_BASE_URL`` (with
``OL_LLM_SYSTEMONE_API_KEY`` when the server wants one) for ``system-one:`` models
on any other System One server. TypeSafe's key is ``TYPESAFE_API_KEY``.
"""

import inspect
import json
import os
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from ol_llm.loops import register_at_fork

_ENV_PREFIX = "OL_LLM"

GATEWAY_ROUTE_FAMILIES = frozenset({"openai", "anthropic"})
"""The API shapes a gateway route can speak. OpenAI-format routes serve the
``openai``, ``openai-chat``, and ``openai-responses`` providers; Anthropic-format
routes serve ``anthropic``."""


@dataclass(frozen=True, kw_only=True)
class GatewayRoute:
    """A gateway route standing in for a provider's API.

    :param base_url: the route's base URL, used where the SDK would use the
        vendor's.
    :param api_key: the application's credential for the route.
    """

    base_url: str
    api_key: str = field(repr=False)


@dataclass(frozen=True, kw_only=True)
class AnonymousIdKeyring:
    """The versioned platform-wide keys anonymous user ids are hashed under.

    New ids are made under ``current``, and each id names the version it was made
    under, so a rotation can add a key everywhere first and then move ``current``
    without every app switching at once: an id from either side of the switch
    says which key made it.

    :param current: the version new ids are made under.
    :param keys: version to key. A version is a whole number from 1 to 999999
        written without leading zeros, e.g. ``"1"``, so every id stays short enough
        for a Channels group name.
    :raises ValueError: if ``current`` names no key, a version is not such a
        number, or a key is empty.
    """

    current: str
    keys: Mapping[str, str] = field(repr=False)

    def __post_init__(self) -> None:
        """Refuse a keyring that cannot make or name an id, and copy ``keys``.

        Errors quote only labels that are valid versions, so a key pasted into a
        version or ``current`` by mistake doesn't reach the startup log.
        """
        if not isinstance(self.keys, Mapping):
            msg = f"AnonymousIdKeyring.keys must be a mapping, not {_kind(self.keys)}"
            raise ValueError(msg)  # noqa: TRY004 - config, as from_env raises
        if not all(isinstance(v, str) and _KEY_VERSION.fullmatch(v) for v in self.keys):
            msg = (
                "AnonymousIdKeyring versions must be whole numbers from 1 to 999999 "
                "without leading zeros, e.g. '1'"
            )
            raise ValueError(msg)
        if bad := sorted(v for v, key in self.keys.items() if not isinstance(key, str)):
            msg = f"AnonymousIdKeyring keys must be strings; versions {bad} are not"
            raise ValueError(msg)
        if empty := sorted(v for v, key in self.keys.items() if not key):
            msg = f"AnonymousIdKeyring keys must not be empty; versions {empty} are"
            raise ValueError(msg)
        if self.current not in self.keys:
            named = (
                f" {self.current!r}"
                if isinstance(self.current, str)
                and _KEY_VERSION.fullmatch(self.current)
                else ""
            )
            msg = f"AnonymousIdKeyring.current{named} names no key"
            raise ValueError(msg)
        # A copy, so the caller's mapping can't change after it was checked.
        object.__setattr__(self, "keys", MappingProxyType(dict(self.keys)))

    @classmethod
    def from_json(cls, text: str) -> "AnonymousIdKeyring":
        """Read a keyring from ``{"current": "1", "keys": {"1": "..."}}``.

        Errors name the field and the type that arrived, never a key, so a sops
        entry with an unquoted number (``current: 1``) is easy to find.

        :param text: the JSON object, e.g. ``OL_LLM_ANONYMOUS_ID_KEYRING``.
        :returns: the keyring.
        :rtype: AnonymousIdKeyring
        :raises ValueError: if it is not that shape, or the keyring is invalid.
        """
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            msg = f"The anonymous id keyring is not valid JSON ({error.msg})"
            raise ValueError(msg) from None
        if not isinstance(data, dict):
            msg = f"The anonymous id keyring must be a JSON object, not {_kind(data)}"
            raise ValueError(msg)  # noqa: TRY004 - config, as from_env raises
        current, keys = data.get("current"), data.get("keys")
        if not isinstance(current, str):
            msg = (
                f'The anonymous id keyring\'s "current" must be a string, not '
                f'{_kind(current)}; quote it, e.g. "1"'
            )
            raise ValueError(msg)  # noqa: TRY004 - config, as from_env raises
        if not isinstance(keys, dict):
            msg = (
                f'The anonymous id keyring\'s "keys" must be an object, not '
                f"{_kind(keys)}"
            )
            raise ValueError(msg)  # noqa: TRY004 - config, as from_env raises
        return cls(current=current, keys=keys)


_KEY_VERSION = re.compile(r"[1-9][0-9]{0,5}")


def _kind(value: object) -> str:
    """Name a JSON value's type without showing the value."""
    return "null" if value is None else type(value).__name__


@dataclass(frozen=True, kw_only=True)
class Settings:
    """How this deployment calls models.

    :param environment: the deployment environment, e.g. ``ci``, ``qa``,
        ``production``. Goes on every trace.
    :param gateway_routes: route family (``openai`` or ``anthropic``) to the
        gateway route that replaces the vendor API. A family with no route is
        called directly.
    :param azure_ad_token_provider: a callable returning an Entra ID token for
        Azure OpenAI, for federated credentials in place of an API key. Only
        settable in code, e.g. from ``azure.identity.get_bearer_token_provider``.
        It must be synchronous: every event loop's Azure client shares it, and an
        ``azure.identity.aio`` credential binds its session and locks to the first
        loop that awaits it.
    :param together_api_key: the Together AI API key; ``None`` reads
        ``TOGETHER_API_KEY``.
    :param azure_decision_endpoint: the endpoint of the Azure Foundry account that
        serves ``azure-decision:`` models, e.g.
        ``https://<account>.cognitiveservices.azure.com``. Requests authenticate
        with ``azure_ad_token_provider``.
    :param typesafe_api_key: the TypeSafe API key, for ``typesafe:`` decision
        models; ``None`` reads ``TYPESAFE_API_KEY``.
    :param systemone_base_url: the base URL of a server speaking the System One
        decision API, for ``system-one:`` models, with or without its ``/v1``: a
        host such as DigitalOcean, OVHcloud or Telnyx, or ``laya-serve``, Ollama
        or ``llama-server``. ``/v1/systemone`` is added to it, so a host on another
        path (OpenRouter's ``/api/alpha/decisions``) does not fit.
    :param systemone_api_key: the bearer token that server wants, if any.
    :param anonymous_id_keyring: the platform-wide keys ``anonymous_user_id``
        hashes an anonymous user's session identifier under, so the same identifier
        gives the same id in every app.
    """

    environment: str
    gateway_routes: Mapping[str, GatewayRoute] = field(default_factory=dict)
    azure_ad_token_provider: Callable[[], str] | None = field(default=None, repr=False)
    together_api_key: str | None = field(default=None, repr=False)
    azure_decision_endpoint: str | None = None
    typesafe_api_key: str | None = field(default=None, repr=False)
    systemone_base_url: str | None = None
    systemone_api_key: str | None = field(default=None, repr=False)
    anonymous_id_keyring: AnonymousIdKeyring | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Reject an empty environment and routes for unknown families.

        :raises ValueError: if either is invalid, or the Azure token provider is
            asynchronous.
        """
        if inspect.iscoroutinefunction(self.azure_ad_token_provider):
            msg = (
                "Settings.azure_ad_token_provider must be synchronous; use "
                "azure.identity.get_bearer_token_provider, not azure.identity.aio"
            )
            raise ValueError(msg)
        if not self.environment:
            msg = "Settings.environment must not be empty"
            raise ValueError(msg)
        if unknown := set(self.gateway_routes) - GATEWAY_ROUTE_FAMILIES:
            msg = (
                f"No gateway route family named {sorted(unknown)}; "
                f"expected one of {sorted(GATEWAY_ROUTE_FAMILIES)}"
            )
            raise ValueError(msg)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        """Read settings from ``OL_LLM_*`` environment variables.

        ``OL_LLM_ENVIRONMENT`` is required. A gateway route for a family is set by
        ``OL_LLM_GATEWAY_<FAMILY>_BASE_URL`` and ``OL_LLM_GATEWAY_<FAMILY>_API_KEY``
        together. The decision model servers are ``OL_LLM_AZURE_DECISION_ENDPOINT``,
        ``OL_LLM_SYSTEMONE_BASE_URL`` and ``OL_LLM_SYSTEMONE_API_KEY``. The keys for
        anonymous user ids are ``OL_LLM_ANONYMOUS_ID_KEYRING``, a JSON object read
        by ``AnonymousIdKeyring.from_json``.

        :param environ: the environment to read; ``os.environ`` when omitted.
        :returns: the settings.
        :rtype: Settings
        :raises ValueError: if ``OL_LLM_ENVIRONMENT`` is unset, a route has a base
            URL without a key or the reverse, or the keyring is set but invalid
            (an empty value included).
        """
        env = os.environ if environ is None else environ
        if not (environment := env.get(f"{_ENV_PREFIX}_ENVIRONMENT")):
            msg = f"{_ENV_PREFIX}_ENVIRONMENT must be set"
            raise ValueError(msg)
        routes: dict[str, GatewayRoute] = {}
        for family in sorted(GATEWAY_ROUTE_FAMILIES):
            prefix = f"{_ENV_PREFIX}_GATEWAY_{family.upper()}"
            base_url = env.get(f"{prefix}_BASE_URL")
            api_key = env.get(f"{prefix}_API_KEY")
            if base_url is None and api_key is None:
                continue
            if not base_url or not api_key:
                msg = f"{prefix}_BASE_URL and {prefix}_API_KEY must be set together"
                raise ValueError(msg)
            routes[family] = GatewayRoute(base_url=base_url, api_key=api_key)
        return cls(
            environment=environment,
            gateway_routes=routes,
            azure_decision_endpoint=env.get(f"{_ENV_PREFIX}_AZURE_DECISION_ENDPOINT"),
            systemone_base_url=env.get(f"{_ENV_PREFIX}_SYSTEMONE_BASE_URL"),
            systemone_api_key=env.get(f"{_ENV_PREFIX}_SYSTEMONE_API_KEY"),
            anonymous_id_keyring=(
                AnonymousIdKeyring.from_json(keyring)
                if (keyring := env.get(f"{_ENV_PREFIX}_ANONYMOUS_ID_KEYRING"))
                is not None
                else None
            ),
        )


_lock = threading.Lock()
_settings: Settings | None = None


def _after_fork_in_child() -> None:
    # A parent thread may have held it at the fork, and won't release it here.
    global _lock  # noqa: PLW0603
    _lock = threading.Lock()


register_at_fork(after_in_child=_after_fork_in_child)


def configure(settings: Settings) -> None:
    """Set the settings for this process, in place of reading the environment.

    Call it once at startup, before the first model is built.

    :param settings: the settings to use.
    """
    global _settings  # noqa: PLW0603
    with _lock:
        _settings = settings


def get_settings() -> Settings:
    """Return the configured settings, reading the environment on first use.

    :returns: the settings.
    :rtype: Settings
    :raises ValueError: if nothing was configured and the environment is
        incomplete.
    """
    global _settings  # noqa: PLW0603
    with _lock:
        if _settings is None:
            _settings = Settings.from_env()
        return _settings
