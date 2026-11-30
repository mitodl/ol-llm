"""Decision models through ol-llm's model path: PydanticAI's decision models,
built by ``build_model`` under the use case's policy."""

import asyncio
import json
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import Any, Literal

import httpx2
import pytest
from conftest import serving
from ol_llm import LLMRejected, LLMUnavailable, UseCase, complete_sync, models
from ol_llm.catalog import load_catalog, model_kind
from ol_llm.models import build_model, classify_failure, override_models
from ol_llm.settings import Settings, configure
from pydantic import BaseModel, Field
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.decision import UnsureRoute
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.google_decisions import GoogleDecisionsModel
from pydantic_ai.models.openai_decisions import OpenAIDecisionsModel
from pydantic_ai.models.system_one import SystemOneModel
from pydantic_ai.providers.system_one import SystemOneProvider


class Reading(BaseModel):
    """How the learner replied to an answer."""

    reply: Literal["finished", "follow_up", "wants_a_person"] = Field(
        description="What does the learner's reply do?"
    )


ANSWER = {
    "type": "choice",
    "choice": "finished",
    "confidence": 0.9,
    "probabilities": {"finished": 0.93, "follow_up": 0.05, "wants_a_person": 0.02},
}


@dataclass
class Server:
    """A System One server that records each request and answers from a script."""

    url: str = ""
    requests: list[dict[str, Any]] = field(default_factory=list)
    statuses: list[int] = field(default_factory=list)


@pytest.fixture
def server() -> Iterator[Server]:
    state = Server()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            state.requests.append(
                {"path": self.path, "headers": dict(self.headers), "body": body}
            )
            status = state.statuses.pop(0) if state.statuses else 200
            reply: dict[str, Any] = {"detail": "unavailable"}
            if status == 200:
                reply = {
                    "model": "microsoft-decision-1.1",
                    "answers": dict.fromkeys(body["questions"], ANSWER),
                    "usage": {"input_tokens": 40, "output_tokens": 0},
                }
            payload = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    with serving(Handler) as state.url:
        yield state


def use_case(model: str, **kwargs: Any) -> UseCase:  # noqa: ANN401
    return UseCase(
        app="learn-ai", name="support-reply", profile="request", model=model, **kwargs
    )


def test_a_system_one_model_answers_the_output_type(server: Server) -> None:
    configure(
        Settings(
            environment="ci", systemone_base_url=server.url, systemone_api_key="key"
        )
    )

    result = complete_sync(
        use_case("system-one:laya"),
        "thanks, that worked perfectly!",
        output_type=Reading,
    )

    assert result.output == Reading(reply="finished")
    assert result.provider_details is not None
    assert result.provider_details["confidence"] == {"reply": 0.9}
    assert result.provider_details["probabilities"]["reply"]["finished"] == 0.93
    [request] = server.requests
    assert request["path"] == "/v1/systemone"
    assert request["headers"]["Authorization"] == "Bearer key"
    assert request["body"]["model"] == "laya"
    assert request["body"]["state"] == "thanks, that worked perfectly!"
    assert request["body"]["questions"]["reply"]["type"] == "choice"


def test_an_azure_decision_model_gets_a_new_entra_token_for_each_attempt(
    server: Server, sleeps: list[float]
) -> None:
    tokens = iter(["first", "second"])
    configure(
        Settings(
            environment="ci",
            azure_decision_endpoint=f"{server.url}/",
            azure_ad_token_provider=lambda: next(tokens),
        )
    )
    server.statuses = [503]

    result = complete_sync(
        use_case("azure-decision:Microsoft-Decision-1.1"), "x", output_type=Reading
    )

    assert result.output.reply == "finished"
    assert [r["path"] for r in server.requests] == [
        "/providers/microsoft/v1/systemone"
    ] * 2
    assert [r["headers"]["Authorization"] for r in server.requests] == [
        "Bearer first",
        "Bearer second",
    ]
    assert server.requests[0]["body"]["model"] == "Microsoft-Decision-1.1"
    assert len(sleeps) == 1


def test_a_stalled_entra_token_fetch_fails_at_the_policy_timeout(
    server: Server, sleeps: list[float]
) -> None:
    released = threading.Event()
    calls: list[str] = []

    def stalls() -> str:
        calls.append(threading.current_thread().name)
        released.wait(5)
        return "late"

    configure(
        Settings(
            environment="ci",
            azure_decision_endpoint=server.url,
            azure_ad_token_provider=stalls,
        )
    )
    started = time.monotonic()

    try:
        with pytest.raises(LLMUnavailable):
            complete_sync(
                use_case(
                    "azure-decision:Microsoft-Decision-1.1",
                    timeout_seconds=0.2,
                    max_retries=1,
                    policy_reason="a short timeout to keep the test fast",
                ),
                "x",
                output_type=Reading,
            )
    finally:
        released.set()

    # Two attempts at 0.2s each, not the provider's own 5s.
    assert time.monotonic() - started < 2
    assert server.requests == []
    assert len(sleeps) == 1
    # The retry waits on the fetch still running, so an Entra outage holds one
    # thread per provider, and not one of the loop's default executor, which also
    # resolves DNS.
    assert len(calls) == 1
    assert calls[0].startswith("ol-llm-entra-token")


def test_a_cancelled_request_leaves_the_shared_entra_fetch_to_the_others() -> None:
    released = threading.Event()
    calls: list[int] = []

    def slow() -> str:
        calls.append(1)
        released.wait(5)
        return "token"

    auth = models._TokenProviderAuth(slow)  # noqa: SLF001

    async def authorize() -> str:
        flow = auth.async_auth_flow(httpx2.Request("POST", "http://x"))
        request = await anext(flow)
        return request.headers["Authorization"]

    async def scenario() -> str:
        cancelled = asyncio.create_task(authorize())
        waiting = asyncio.create_task(authorize())
        await asyncio.sleep(0.05)
        cancelled.cancel()
        released.set()
        return await waiting

    assert asyncio.run(scenario()) == "Bearer token"
    assert calls == [1]


def test_a_forked_child_drops_the_entra_fetch_its_parent_was_running() -> None:
    released = threading.Event()

    def slow() -> str:
        released.wait(5)
        return "token"

    auth = models._TokenProviderAuth(slow)  # noqa: SLF001
    in_flight = auth._current_fetch()  # noqa: SLF001

    models._reset_token_auths_after_fork()  # noqa: SLF001

    assert auth._current_fetch() is not in_flight  # noqa: SLF001
    released.set()


def test_a_server_that_keeps_sending_bytes_is_cut_off_at_the_policy_timeout(
    sleeps: list[float],
) -> None:
    done = threading.Event()

    class Trickles(BaseHTTPRequestHandler):
        """Sends a byte well inside each read timeout, and never the whole body."""

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["content-length"]))
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", "1000")
            self.end_headers()
            try:
                while not done.wait(0.05):
                    self.wfile.write(b" ")
                    self.wfile.flush()
            except OSError:
                return

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass

    started = time.monotonic()
    with serving(Trickles) as url:
        configure(Settings(environment="ci", systemone_base_url=url))
        try:
            with pytest.raises(LLMUnavailable):
                complete_sync(
                    use_case(
                        "system-one:laya",
                        timeout_seconds=0.3,
                        max_retries=1,
                        policy_reason="a short timeout to keep the test fast",
                    ),
                    "x",
                    output_type=Reading,
                )
        finally:
            done.set()

    # Two attempts at 0.3s each; each read alone never times out.
    assert time.monotonic() - started < 2
    assert len(sleeps) == 1


def test_a_rejected_decision_request_is_not_retried(server: Server) -> None:
    configure(Settings(environment="ci", systemone_base_url=server.url))
    server.statuses = [422]

    with pytest.raises(LLMRejected) as raised:
        complete_sync(use_case("system-one:laya"), "x", output_type=Reading)

    assert raised.value.status_code == 422
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    ("model", "settings", "message"),
    [
        ("system-one:laya", Settings(environment="ci"), "systemone_base_url"),
        (
            "azure-decision:Microsoft-Decision-1.1",
            Settings(environment="ci"),
            "azure_decision_endpoint",
        ),
        (
            "azure-decision:Microsoft-Decision-1.1",
            Settings(environment="ci", azure_decision_endpoint="https://x"),
            "azure_ad_token_provider",
        ),
    ],
)
def test_an_unconfigured_decision_server_fails_at_build(
    model: str, settings: Settings, message: str
) -> None:
    configure(settings)

    with pytest.raises(ValueError, match=message):
        build_model(use_case(model))


@pytest.mark.parametrize(
    ("model", "settings", "kind", "base_url"),
    [
        (
            "typesafe:jev-latest",
            Settings(environment="ci", typesafe_api_key="ts"),
            SystemOneModel,
            "https://api.typesafe.ai",
        ),
        (
            "openai-decisions:gpt-6-luna",
            Settings(environment="ci"),
            OpenAIDecisionsModel,
            None,
        ),
        (
            "google-decisions:gemini-decision-1",
            Settings(environment="ci"),
            GoogleDecisionsModel,
            None,
        ),
    ],
)
@pytest.mark.usefixtures("provider_env")
def test_each_decision_provider_builds_its_model(
    model: str, settings: Settings, kind: type, base_url: str | None
) -> None:
    configure(settings)

    built = build_model(use_case(model))

    assert isinstance(built.wrapped, kind)  # type: ignore[attr-defined]
    if base_url is not None:
        assert built.wrapped.base_url == base_url  # type: ignore[attr-defined]


PRIMARY = "system-one:laya"
FALLBACK = "typesafe:jev-latest"


def decision_chain(**kwargs: Any) -> UseCase:  # noqa: ANN401
    return use_case(
        PRIMARY,
        fallback_models=(FALLBACK,),
        max_retries=0,
        policy_reason="fail over on the first outage",
        **kwargs,
    )


def raising(exc: Exception) -> FunctionModel:
    def fail(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise exc

    return FunctionModel(fail)


def unsure(model: str) -> UnsureRoute:
    return UnsureRoute(model, "finished", {"finished": 0.4, "follow_up": 0.6}, 0.8)


def test_a_decision_model_falls_back_to_a_decision_model(
    provider_env: None,  # noqa: ARG001
) -> None:
    configure(
        Settings(
            environment="ci",
            systemone_base_url="http://localhost:1",
            typesafe_api_key="ts",
        )
    )

    built = build_model(decision_chain())

    assert [m.catalog_id for m in built.models] == [PRIMARY, FALLBACK]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("primary", "fallback"),
    [(PRIMARY, "openai:gpt-4o-mini"), ("openai:gpt-4o-mini", PRIMARY)],
)
def test_a_chain_does_not_mix_chat_and_decision_models(
    primary: str, fallback: str
) -> None:
    with pytest.raises(ValueError, match="fallbacks of another kind"):
        build_model(use_case(primary, fallback_models=(fallback,)))


@pytest.mark.parametrize(
    "fails",
    [raising(ModelHTTPError(503, "laya")), raising(unsure("laya"))],
    ids=["outage", "hand-off"],
)
def test_the_next_decision_model_answers_an_outage_or_a_hand_off(
    server: Server, fails: FunctionModel
) -> None:
    configure(Settings(environment="ci"))
    fallback = SystemOneModel("jev", provider=SystemOneProvider(base_url=server.url))

    with override_models({PRIMARY: fails, FALLBACK: fallback}):
        result = complete_sync(decision_chain(), "x", output_type=Reading)

    assert result.output == Reading(reply="finished")
    assert result.model == FALLBACK
    assert "fallback_model" in result.degraded_reasons
    assert result.provider_details is not None
    assert result.provider_details["probabilities"]["reply"]["finished"] == 0.93


@pytest.mark.parametrize(
    "fails",
    [raising(ModelHTTPError(503, "laya")), raising(unsure("laya"))],
    ids=["outage", "hand-off"],
)
def test_a_decision_chain_that_gives_up_raises_the_last_hand_off(
    fails: FunctionModel,
) -> None:
    configure(Settings(environment="ci"))
    last = unsure("jev")

    with (
        override_models({PRIMARY: fails, FALLBACK: raising(last)}),
        pytest.raises(UnsureRoute) as raised,
    ):
        complete_sync(decision_chain(), "x", output_type=Reading)

    assert raised.value is last


def test_the_catalog_reads_a_decision_provider_as_a_decision_model() -> None:
    assert model_kind("azure-decision:Microsoft-Decision-1.1") == "decision"
    assert model_kind("openai:gpt-4o-mini") == "chat"
    entry = load_catalog().get("azure-decision:Microsoft-Decision-1.1")
    assert entry is not None
    assert entry.kind == "decision"


def test_a_decision_hand_off_is_not_retried_as_an_outage() -> None:
    unsure = UnsureRoute("laya", "reply", {"reply": 0.4, "other": 0.6}, 0.8)

    assert classify_failure(unsure, use_case="support-reply", model="laya") is None
