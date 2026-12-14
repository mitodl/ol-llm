import json
import re
from typing import TYPE_CHECKING, cast

import pytest
from ol_llm.attribution import (
    Attribution,
    anonymous_user_id,
    degraded_metadata,
    trace_fields,
)
from ol_llm.policy import CallPolicy, UseCase
from ol_llm.settings import (
    AnonymousIdKeyring,
    GatewayRoute,
    Settings,
    configure,
    get_settings,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

TUTOR = UseCase(
    app="learn-ai", name="tutor", profile="request", model="openai:gpt-4o-mini"
)
POLICY = CallPolicy(timeout_seconds=60, max_retries=2, max_backoff_seconds=10)


def test_environment_is_required() -> None:
    with pytest.raises(ValueError, match="OL_LLM_ENVIRONMENT"):
        Settings.from_env({})


def test_gateway_routes_are_read_per_family() -> None:
    settings = Settings.from_env(
        {
            "OL_LLM_ENVIRONMENT": "qa",
            "OL_LLM_GATEWAY_OPENAI_BASE_URL": "https://gateway.example/openai/v1",
            "OL_LLM_GATEWAY_OPENAI_API_KEY": "app-key",
        }
    )

    assert settings.environment == "qa"
    assert settings.gateway_routes == {
        "openai": GatewayRoute(
            base_url="https://gateway.example/openai/v1", api_key="app-key"
        )
    }


def test_route_without_a_key_is_refused() -> None:
    with pytest.raises(ValueError, match="must be set together"):
        Settings.from_env(
            {
                "OL_LLM_ENVIRONMENT": "qa",
                "OL_LLM_GATEWAY_ANTHROPIC_BASE_URL": "https://gateway.example",
            }
        )


def test_route_for_an_unknown_family_is_refused() -> None:
    with pytest.raises(ValueError, match="No gateway route family"):
        Settings(
            environment="qa",
            gateway_routes={"bedrock": GatewayRoute(base_url="u", api_key="k")},
        )


def test_route_key_is_not_in_the_repr() -> None:
    assert "app-key" not in repr(GatewayRoute(base_url="u", api_key="app-key"))


def test_configured_settings_win_over_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OL_LLM_ENVIRONMENT", "production")
    configure(Settings(environment="qa"))

    assert get_settings().environment == "qa"


def test_trace_fields_follow_the_schema() -> None:
    fields = trace_fields(
        TUTOR,
        environment="production",
        policy=POLICY,
        attribution=Attribution(user_id="anon-abc", thread_id="t-1", run_id="r-1"),
    )

    assert fields.project_name == "learn-ai"
    assert fields.environment == "production"
    assert fields.thread_id == "t-1"
    assert fields.tags == ("app:learn-ai", "use_case:tutor", "env:production")
    assert fields.metadata == {
        "app": "learn-ai",
        "use_case": "tutor",
        "environment": "production",
        "policy_timeout_seconds": 60,
        "policy_max_retries": 2,
        "policy_max_backoff_seconds": 10,
        "user_id": "anon-abc",
        "run_id": "r-1",
    }


def test_identifiers_never_reach_tags() -> None:
    fields = trace_fields(
        TUTOR,
        environment="ci",
        policy=POLICY,
        attribution=Attribution(user_id="u-1", thread_id="t-1", run_id="r-1"),
    )

    assert not any(
        identifier in tag for tag in fields.tags for identifier in ("u-1", "t-1", "r-1")
    )


def test_unset_identifiers_are_left_out() -> None:
    fields = trace_fields(TUTOR, environment="ci", policy=POLICY)

    assert "user_id" not in fields.metadata
    assert "run_id" not in fields.metadata
    assert fields.thread_id is None


def test_degraded_metadata() -> None:
    assert degraded_metadata(()) == {}
    assert degraded_metadata(
        ("fallback_model", "partial_output", "fallback_model")
    ) == {
        "degraded": True,
        "degraded_reason": "fallback_model,partial_output",
    }


def test_an_async_azure_token_provider_is_refused() -> None:
    async def token() -> str:
        return "token"

    with pytest.raises(ValueError, match="must be synchronous"):
        Settings(environment="ci", azure_ad_token_provider=token)  # type: ignore[arg-type]


# The widely published HMAC-SHA256 example (key "key"), so the expected id does not
# come from the code under test
HMAC_VECTOR_MESSAGE = "The quick brown fox jumps over the lazy dog"
HMAC_VECTOR_DIGEST = "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8"


KEYRING = AnonymousIdKeyring(current="1", keys={"1": "key"})


def test_anonymous_user_id_is_a_keyed_hash_of_the_session() -> None:
    settings = Settings(environment="ci", anonymous_id_keyring=KEYRING)

    assert anonymous_user_id(HMAC_VECTOR_MESSAGE, settings=settings) == (
        f"anon-v1-{HMAC_VECTOR_DIGEST}"
    )


def test_anonymous_user_id_reads_the_configured_keyring() -> None:
    configure(Settings(environment="ci", anonymous_id_keyring=KEYRING))

    assert anonymous_user_id(HMAC_VECTOR_MESSAGE) == f"anon-v1-{HMAC_VECTOR_DIGEST}"


def test_anonymous_user_id_hashes_under_the_current_or_a_named_version() -> None:
    keyring = AnonymousIdKeyring(current="2", keys={"1": "key", "2": "next-key"})
    settings = Settings(environment="ci", anonymous_id_keyring=keyring)

    current = anonymous_user_id(HMAC_VECTOR_MESSAGE, settings=settings)
    previous = anonymous_user_id(HMAC_VECTOR_MESSAGE, version="1", settings=settings)

    assert current.startswith("anon-v2-")
    assert current != f"anon-v2-{HMAC_VECTOR_DIGEST}"
    assert previous == f"anon-v1-{HMAC_VECTOR_DIGEST}"


def test_anonymous_user_id_refuses_a_version_with_no_key() -> None:
    settings = Settings(environment="ci", anonymous_id_keyring=KEYRING)

    with pytest.raises(ValueError, match="no key version '3'"):
        anonymous_user_id("session", version="3", settings=settings)


def test_anonymous_id_keyring_is_read_from_the_environment() -> None:
    settings = Settings.from_env(
        {
            "OL_LLM_ENVIRONMENT": "qa",
            "OL_LLM_ANONYMOUS_ID_KEYRING": json.dumps(
                {"current": "2", "keys": {"1": "old-key", "2": "platform-key"}}
            ),
        }
    )

    assert settings.anonymous_id_keyring == AnonymousIdKeyring(
        current="2", keys={"1": "old-key", "2": "platform-key"}
    )
    assert "platform-key" not in repr(settings)
    assert "platform-key" not in repr(settings.anonymous_id_keyring)


def test_anonymous_user_id_needs_a_keyring() -> None:
    settings = Settings.from_env({"OL_LLM_ENVIRONMENT": "ci"})

    with pytest.raises(ValueError, match="OL_LLM_ANONYMOUS_ID_KEYRING"):
        anonymous_user_id("session", settings=settings)


def test_settings_from_env_refuse_an_empty_keyring() -> None:
    # Set but empty is a broken template or sops entry, not "unconfigured".
    with pytest.raises(ValueError, match="not valid JSON"):
        Settings.from_env(
            {"OL_LLM_ENVIRONMENT": "ci", "OL_LLM_ANONYMOUS_ID_KEYRING": ""}
        )


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("not json", "not valid JSON"),
        ('["1"]', "must be a JSON object, not list"),
        ('{"current": 1, "keys": {"1": "k"}}', '"current" must be a string, not int'),
        ('{"keys": {"1": "k"}}', '"current" must be a string, not null'),
        ('{"current": "1", "keys": null}', '"keys" must be an object, not null'),
        ('{"current": "1", "keys": {"1": 123456}}', r"versions \['1'\] are not"),
        ('{"current": "2", "keys": {"1": "k"}}', "names no key"),
        ('{"current": "a", "keys": {"a": "k"}}', "whole numbers"),
        ('{"current": "01", "keys": {"01": "k"}}', "whole numbers"),
        ('{"current": "1234567", "keys": {"1234567": "k"}}', "whole numbers"),
        ('{"current": "\u0663", "keys": {"\u0663": "k"}}', "whole numbers"),
        ('{"current": "1", "keys": {"1": ""}}', "must not be empty"),
    ],
)
def test_a_malformed_keyring_is_refused(text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        AnonymousIdKeyring.from_json(text)


def test_a_malformed_keyring_error_does_not_show_the_keys() -> None:
    with pytest.raises(ValueError, match="not valid JSON") as caught:
        AnonymousIdKeyring.from_json('{"current": 1, "keys": {"1": "secret-key"}')

    # The decode error keeps the text in .doc; tracebacks drop it with the context.
    assert "secret-key" not in str(caught.value)
    assert caught.value.__suppress_context__


@pytest.mark.parametrize(
    "text",
    [
        '{"current": "secret-key", "keys": {"secret-key": "1"}}',
        '{"current": "secret-key", "keys": {"1": "k"}}',
    ],
)
def test_a_keyring_error_does_not_show_a_misplaced_key(text: str) -> None:
    with pytest.raises(ValueError, match="AnonymousIdKeyring") as caught:
        AnonymousIdKeyring.from_json(text)

    assert "secret-key" not in str(caught.value)


@pytest.mark.parametrize(
    ("keys", "match"),
    [({"1": 123}, r"versions \['1'\] are not"), (["1"], "must be a mapping, not list")],
)
def test_a_keyring_built_in_code_is_checked_too(keys: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        AnonymousIdKeyring(current="1", keys=cast("Mapping[str, str]", keys))


def test_settings_from_env_refuse_a_malformed_keyring() -> None:
    with pytest.raises(ValueError, match='"current" must be a string'):
        Settings.from_env(
            {
                "OL_LLM_ENVIRONMENT": "qa",
                "OL_LLM_ANONYMOUS_ID_KEYRING": '{"current": 1, "keys": {"1": "k"}}',
            }
        )


def test_the_keyring_keeps_its_own_copy_of_the_keys() -> None:
    keys = {"1": "key"}
    keyring = AnonymousIdKeyring(current="1", keys=keys)

    keys["1"] = "changed"

    assert keyring.keys["1"] == "key"


def test_an_anonymous_user_id_fits_a_channels_group_name() -> None:
    keyring = AnonymousIdKeyring(current="999999", keys={"999999": "key"})
    settings = Settings(environment="ci", anonymous_id_keyring=keyring)

    user_id = anonymous_user_id("session", settings=settings)

    assert re.fullmatch(r"[A-Za-z0-9_.-]+", user_id)
    assert len(user_id) < 100
