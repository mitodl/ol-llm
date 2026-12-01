import asyncio
import gc
import gzip
import json
import os
import re
import threading
import time
import uuid
import weakref
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import parse_qs, urlsplit

import ol_llm.catalog as catalog_module
import pytest
from ol_llm import (
    GatewayRoute,
    UseCase,
    loops,
    models,
    prompts,
    trace_destinations,
    tracing,
)
from ol_llm.catalog import CachedCheck, Catalog, CatalogEntry, load_catalog
from ol_llm.experiments import configure_experiment_backend
from ol_llm.models import build_agent, override_models
from ol_llm.prompt_registry import configure_prompt_registry
from ol_llm.settings import Settings, configure
from ol_llm.trace_destinations import opik_destination
from ol_llm.tracing import KeycloakClient, TracingConfig, configure_tracing
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opik import context_storage
from opik.api_objects.opik_client import reset_global_client
from opik.message_processing.emulation.models import TraceModel
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

LEARNER_TOKEN_CLAIMS = {
    "sub": "0b7e1c52-9a52-4c43-8f0e-6a1f3f2f9d11",
    "azp": "ol-learn-ai-client",
    "sid": "session-1",
}
"""An exchanged learner token's claims: a Keycloak user id and the learner's
session. A client-credentials token has a ``client_id`` claim and no ``sid``."""

_PROMPTS = "/api/v1/private/prompts/versions"
_ENVIRONMENTS = re.compile(rf"{_PROMPTS}/(?P<id>[^/]+)/environments")
_WORKSPACE_ENVIRONMENTS = "/api/v1/private/environments"
_PROJECTS_RETRIEVE = "/api/v1/private/projects/retrieve"
_PROMPT_CONTAINERS = "/api/v1/private/prompts"


def _decoded(body: bytes) -> bytes:
    return gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body


class PromptLibrary:
    """Opik's prompt-version endpoints: what the SDK's fetch, create, and label use.

    Versions are kept per project and prompt name, newest last.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.prompts: dict[tuple[str | None, str], list[dict[str, Any]]] = {}
            self.environments = {"development", "staging", "production"}
            self.environment_ids: dict[str, str] = {}
            self.retrievals = 0
            self.delay_seconds = 0.0
            self.authorizations: list[str | None] = []
            # An Opik that ignored project_id on the prompt list.
            self.list_ignores_project = False

    def add(  # noqa: PLR0913
        self,
        name: str,
        template: str | list[dict[str, Any]],
        *,
        project_name: str = "mit-learn",
        environments: tuple[str, ...] = (),
        type: str = "mustache",  # noqa: A002
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Add a version, as someone editing in the Opik UI would."""
        chat = not isinstance(template, str)
        with self._lock:
            return self._create(
                project_name,
                name,
                json.dumps(template) if chat else template,
                type_=type,
                structure="chat" if chat else "text",
                metadata=metadata,
                environments=list(environments),
            )

    def versions(self, name: str, project_name: str = "mit-learn") -> list[str]:
        with self._lock:
            return [v["version_number"] for v in self.prompts[project_name, name]]

    def labels(
        self, name: str, project_name: str = "mit-learn"
    ) -> dict[str, list[str]]:
        with self._lock:
            return {
                v["version_number"]: v["environments"]
                for v in self.prompts[project_name, name]
            }

    def handle(  # noqa: PLR0911 - one branch per endpoint
        self, method: str, path: str, body: bytes, authorization: str | None
    ) -> tuple[int, Any] | None:
        """Answer a prompt request, or return ``None`` for any other path."""
        if path.startswith(_WORKSPACE_ENVIRONMENTS):
            return self._environment(method, path, body)
        if method == "POST" and path == _PROJECTS_RETRIEVE:
            return self._project(json.loads(_decoded(body))["name"])
        if method == "GET" and path.startswith(f"{_PROMPT_CONTAINERS}?"):
            return self._containers(parse_qs(urlsplit(path).query))
        if not path.startswith(_PROMPTS):
            return None
        with self._lock:
            self.authorizations.append(authorization)
        request = json.loads(_decoded(body)) if body else {}
        if method == "POST" and path == f"{_PROMPTS}/retrieve":
            time.sleep(self.delay_seconds)
            with self._lock:
                self.retrievals += 1
                return self._retrieve(request)
        with self._lock:
            if method == "POST" and path == _PROMPTS:
                return 200, self._create(
                    request.get("project_name"),
                    request["name"],
                    request["version"]["template"],
                    type_=request["version"].get("type") or "mustache",
                    structure=request.get("template_structure") or "text",
                    metadata=request["version"].get("metadata"),
                    environments=[],
                )
            if method == "PATCH" and (match := _ENVIRONMENTS.fullmatch(path)):
                return self._label(match["id"], request["environments"])
            if method == "GET":
                return self._by_id(path.removeprefix(f"{_PROMPTS}/"))
        return 404, {"errors": [f"no fake for {method} {path}"]}

    def _create(  # noqa: PLR0913
        self,
        project_name: str | None,
        name: str,
        template: str,
        *,
        type_: str,
        structure: str,
        metadata: dict[str, Any] | None,
        environments: list[str],
    ) -> dict[str, Any]:
        versions = self.prompts.setdefault((project_name, name), [])
        version_id = str(uuid.uuid4())
        detail = {
            "id": version_id,
            "prompt_id": versions[0]["prompt_id"] if versions else str(uuid.uuid4()),
            "commit": version_id[:8],
            "version_number": f"v{len(versions) + 1}",
            "template": template,
            "type": type_,
            "template_structure": versions[0]["template_structure"]
            if versions
            else structure,
            "metadata": metadata,
            "environments": [],
        }
        versions.append(detail)
        self._label(version_id, environments)
        return detail

    def _project(self, name: str) -> tuple[int, Any]:
        """Answer a project lookup: a project exists once it holds a prompt."""
        with self._lock:
            if any(project == name for project, _ in self.prompts):
                return 200, {"id": f"project-{name}", "name": name}
        return 404, {"errors": ["project not found"]}

    def _containers(self, query: dict[str, list[str]]) -> tuple[int, Any]:
        """List one project's prompts a page at a time, as Opik's prompt list does."""
        [project_id] = query["project_id"]
        page, size = int(query["page"][0]), int(query["size"][0])
        with self._lock:
            rows = sorted(
                (name, f"project-{project}")
                for project, name in self.prompts
                if self.list_ignores_project or f"project-{project}" == project_id
            )
        content = [
            {"name": name, "project_id": owner}
            for name, owner in rows[(page - 1) * size : page * size]
        ]
        return 200, {
            "page": page,
            "size": size,
            "total": len(rows),
            "content": content,
        }

    def _environment(self, method: str, path: str, body: bytes) -> tuple[int, Any]:
        """Register an environment, or read one back by id, as the SDK does."""
        with self._lock:
            if method == "POST" and path == _WORKSPACE_ENVIRONMENTS:
                request = json.loads(body)
                if request["name"] in self.environments:
                    return 409, {"errors": ["environment exists"]}
                self.environments.add(request["name"])
                self.environment_ids[request["id"]] = request["name"]
                return 201, None
            environment_id = path.removeprefix(f"{_WORKSPACE_ENVIRONMENTS}/")
            if method == "GET" and environment_id in self.environment_ids:
                return 200, {
                    "id": environment_id,
                    "name": self.environment_ids[environment_id],
                }
        return 404, {"errors": [f"no fake for {method} {path}"]}

    def _by_id(self, version_id: str) -> tuple[int, Any]:
        # Without template_structure: the SDK treats it as the prompt's field,
        # which a version read by id may not carry.
        for versions in self.prompts.values():
            for version in versions:
                if version["id"] == version_id:
                    return 200, {
                        k: v for k, v in version.items() if k != "template_structure"
                    }
        return 404, {"errors": ["version not found"]}

    def _retrieve(self, request: dict[str, Any]) -> tuple[int, Any]:
        versions = self.prompts.get((request.get("project_name"), request["name"]), [])
        if environment := request.get("environment"):
            found = [v for v in versions if environment in v["environments"]]
        elif number := request.get("version_number"):
            found = [v for v in versions if v["version_number"] == number]
        else:
            found = versions[-1:]
        if not found:
            return 404, {"errors": ["not found"]}
        return 200, found[0]

    def _label(self, version_id: str, environments: list[str]) -> tuple[int, Any]:
        if set(environments) - self.environments:
            return 404, {"errors": ["environment not found"]}
        for versions in self.prompts.values():
            if not any(v["id"] == version_id for v in versions):
                continue
            for version in versions:
                if version["id"] == version_id:
                    version["environments"] = list(environments)
                else:
                    version["environments"] = [
                        e for e in version["environments"] if e not in environments
                    ]
            return 204, None
        return 404, {"errors": ["version not found"]}


PROMPTS = PromptLibrary()


class AcceptingOpik(BaseHTTPRequestHandler):
    """Accepts every SDK request, so the SDK has nothing to queue and replay.

    Also answers Keycloak token requests at ``KEYCLOAK_PATH``.
    """

    def _accept(self) -> None:
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        answer = (
            (200, TOKEN_REPLY)
            if self.path == KEYCLOAK_PATH
            else PROMPTS.handle(
                self.command, self.path, body, self.headers.get("Authorization")
            )
        )
        if answer is not None:
            status, payload = answer
            data = json.dumps(payload).encode() if payload is not None else b""
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(204 if self.command != "GET" else 200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        self._accept()

    def do_POST(self) -> None:
        self._accept()

    def do_PATCH(self) -> None:
        self._accept()

    def do_PUT(self) -> None:
        self._accept()

    def log_message(self, *_args: object) -> None:
        pass


_opik = ThreadingHTTPServer(("127.0.0.1", 0), AcceptingOpik)
threading.Thread(target=_opik.serve_forever, daemon=True).start()
OPIK_URL = f"http://127.0.0.1:{_opik.server_address[1]}/api"
KEYCLOAK_PATH = "/keycloak/token"
OPIK_KEYCLOAK = KeycloakClient(
    token_url=f"http://127.0.0.1:{_opik.server_address[1]}{KEYCLOAK_PATH}",
    client_id="ol-opik-client",
    client_secret="secret",
)

# The SDK reads these when it first builds its client, which no import does.
# Tests read root traces with opik.record_traces_locally and model spans from the
# in-memory exporter below.
os.environ["OPIK_URL_OVERRIDE"] = OPIK_URL
os.environ["OPIK_WORKSPACE"] = "default"


TRACING = TracingConfig()

# A frame of a traceback that names where each frame is and quotes nothing.
_FRAME = re.compile(r'  File ".+", line \d+, in \S+')


RELEASE_TIMEOUT_SECONDS = 5


def released(ref: weakref.ref[Any]) -> bool:
    """Return whether ``ref``'s object is collected within a few seconds.

    An anyio worker thread (Bedrock's requests run on one) keeps its loop until
    the thread has finished unwinding, a moment after the run returns.
    """
    deadline = time.monotonic() + RELEASE_TIMEOUT_SECONDS
    while True:
        gc.collect()
        if ref() is None:
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)


def runner_loop() -> asyncio.AbstractEventLoop:
    """Return the calling thread's ol-llm loop, the one its sync calls ran on."""
    loop = loops._thread.loop  # noqa: SLF001
    assert loop is not None
    return loop


def opik_context_is_empty() -> bool:
    return (
        context_storage.get_trace_data() is None
        and context_storage.span_data_stack_empty()
    )


def assert_error_kept_without_content(
    trace: TraceModel, spans: Sequence[ReadableSpan], text: str
) -> None:
    """Check a failed call recorded its error's type and frames, and not ``text``.

    :param trace: the call's root trace, from ``opik.record_traces_locally``.
    :param spans: the model spans the call exported.
    :param text: what the error's message carries, e.g. a provider's response body.
    """
    error = trace.error_info
    assert error is not None
    assert error["exception_type"]
    assert error.get("message") is None
    frames = error["traceback"].splitlines()
    assert frames
    assert all(_FRAME.fullmatch(frame) for frame in frames), frames
    assert text not in repr(trace)
    assert spans
    assert not [span.name for span in spans if text in span.to_json()]


def wait_for_fetches() -> None:
    """Wait up to five seconds for every prompt fetch in flight to finish."""
    deadline = time.monotonic() + 5
    while prompts._inflight and time.monotonic() < deadline:  # noqa: SLF001
        time.sleep(0.01)


@pytest.fixture(autouse=True)
def default_prompt_registry() -> Generator[None]:
    """Each test starts on the environment's registry (Opik) with nothing cached.

    A fetch that outlived its test's deadline is waited for, so it cannot reach
    the next test's fake Opik.
    """
    configure_prompt_registry(None)
    prompts._cache.clear()  # noqa: SLF001
    yield
    wait_for_fetches()
    configure_prompt_registry(None)
    prompts._cache.clear()  # noqa: SLF001


@pytest.fixture(autouse=True)
def default_experiment_backend() -> Generator[None]:
    """Each test starts on the environment's experiment backend (Opik)."""
    configure_experiment_backend(None)
    yield
    configure_experiment_backend(None)


@pytest.fixture(autouse=True)
def test_settings() -> Generator[Settings]:
    settings = Settings(environment="ci")
    configure(settings)
    yield settings
    configure(settings)


@pytest.fixture(autouse=True)
def clear_policy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(("OL_LLM_", "OPIK_KEYCLOAK_")):
            monkeypatch.delenv(name)


def fresh_checks(check: CachedCheck[Any]) -> Generator[None]:
    """Check each test's use cases against the catalog it patches in.

    For an autouse fixture: ``yield from fresh_checks(check_chat_model)``.
    """
    check.cache_clear()
    yield
    check.cache_clear()


def record_sleeps(monkeypatch: pytest.MonkeyPatch, module: ModuleType) -> list[float]:
    """Replace ``module._sleep`` so backoff waits are recorded instead of slept."""
    recorded: list[float] = []

    async def record(delay: float) -> None:
        recorded.append(delay)

    monkeypatch.setattr(module, "_sleep", record)
    return recorded


@pytest.fixture(autouse=True)
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record backoff waits instead of sleeping."""
    return record_sleeps(monkeypatch, models)


@pytest.fixture
def provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "OPENAI_API_KEY": "test-key",
        "ANTHROPIC_API_KEY": "test-key",
        "AZURE_OPENAI_API_KEY": "test-key",
        "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com",
        "OPENAI_API_VERSION": "2024-10-21",
        "GOOGLE_API_KEY": "test-key",
        "MISTRAL_API_KEY": "test-key",
        "TOGETHER_API_KEY": "test-key",
        "AWS_DEFAULT_REGION": "us-east-1",
        "AWS_ACCESS_KEY_ID": "test",
        "AWS_SECRET_ACCESS_KEY": "test",
    }.items():
        monkeypatch.setenv(name, value)


@pytest.fixture(autouse=True)
def exported(monkeypatch: pytest.MonkeyPatch) -> Generator[InMemorySpanExporter]:
    """Keep the spans the Opik destination exports in memory, mapped as Opik gets
    them, in place of sending them.

    Call ``tracing.flush`` before reading: the batch processor sends in the
    background.
    """
    exporter = InMemorySpanExporter()

    def in_memory(_destination: object, _app: str) -> SpanExporter:
        return exporter

    monkeypatch.setattr(opik_destination, "_exporter", in_memory)
    tracing.reset()
    configure_tracing(TRACING)
    yield exporter
    # Send what the test queued, so a later test's recording does not see it.
    tracing.flush()
    tracing.reset()


# A real provider client against a local server that keeps connections alive, so
# a second call reuses the first call's pooled connection.

RESPONSES_REPLY = {
    "id": "resp_1",
    "object": "response",
    "created_at": 0,
    "status": "completed",
    "model": "gpt-4o-mini",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}
GEMINI_REPLY = {
    "candidates": [
        {
            "content": {"role": "model", "parts": [{"text": "ok"}]},
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 1,
        "candidatesTokenCount": 1,
        "totalTokenCount": 2,
    },
}
EMBEDDINGS_REPLY = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "model": "text-embedding-3-small",
    "usage": {"prompt_tokens": 1, "total_tokens": 1},
}
TOKEN_REPLY = {"access_token": "token", "expires_in": 300}
# Hindsight's answer to a recall that finds nothing.
RECALL_REPLY: dict[str, object] = {"results": []}
DECISION_REPLY = {
    "model": "laya",
    "answers": {"done": {"type": "noul", "noul": 0.9}},
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
PRIMARY = "openai:gpt-4o-mini"
# Not in the released catalog; the fixture adds it.
GEMINI = "google:gemini-3.1-pro-preview"


class KeepAliveProvider(BaseHTTPRequestHandler):
    """Answers OpenAI Responses and embeddings, Gemini, Keycloak token requests,
    Hindsight recalls, and System One decisions.

    Over persistent connections. Paths under ``/unavailable`` answer 503, so a
    chain falls back. Gemini's streaming endpoint answers with one server-sent
    event.
    """

    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("content-length", 0)))
        status, content_type = 200, "application/json"
        if self.path.startswith("/unavailable"):
            status, body = 503, b"{}"
        elif "streamGenerateContent" in self.path:
            content_type = "text/event-stream"
            body = f"data: {json.dumps(GEMINI_REPLY)}\r\n\r\n".encode()
        else:
            reply: Mapping[str, object]
            if self.path.endswith("/embeddings"):
                reply = EMBEDDINGS_REPLY
            elif self.path.endswith("/memories/recall"):
                reply = RECALL_REPLY
            elif self.path.endswith("/systemone"):
                reply = DECISION_REPLY
            elif self.path.endswith("/token"):
                reply = TOKEN_REPLY
            elif "generateContent" in self.path:
                reply = GEMINI_REPLY
            else:
                reply = RESPONSES_REPLY
            body = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        pass


@contextmanager
def serving(handler: type[BaseHTTPRequestHandler]) -> Generator[str]:
    """Serve ``handler`` on a local port and yield the server's URL."""
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture
def keepalive_url(provider_env: None) -> Generator[str]:  # noqa: ARG001
    """Serve ``KeepAliveProvider`` and return its base URL."""
    with serving(KeepAliveProvider) as url:
        yield url


@pytest.fixture(
    params=[(PRIMARY,), (GEMINI,), (PRIMARY, GEMINI)],
    ids=["openai", "google", "openai-then-google"],
)
def real_client(
    keepalive_url: str,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> UseCase:
    url = keepalive_url
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
    gemini = CatalogEntry(
        id=GEMINI,
        kind="chat",
        input_usd_per_mtok=Decimal(1),
        output_usd_per_mtok=Decimal(1),
    )
    catalog = Catalog({**load_catalog().entries, GEMINI: gemini})
    monkeypatch.setattr(catalog_module, "load_catalog", lambda: catalog)
    model, *fallbacks = request.param
    # A chain's primary is unavailable, so every call is answered by a fallback.
    prefix = "/unavailable" if fallbacks else ""
    route = GatewayRoute(base_url=f"{url}{prefix}/v1", api_key="app-key")
    configure(Settings(environment="ci", gateway_routes={"openai": route}))
    return UseCase(
        app="mit-learn",
        name="summary",
        profile="request",
        model=model,
        fallback_models=tuple(fallbacks),
    )


@pytest.fixture
def prompt_library() -> Generator[PromptLibrary]:
    """Opik's prompt library, empty."""
    PROMPTS.reset()
    yield PROMPTS
    PROMPTS.reset()


def preferring(word: str, seen: list[str] | None = None) -> FunctionModel:
    """A judge that prefers the answer with ``word``, and the first when both or
    neither has it, so position decides a pair it cannot tell apart."""

    def reply(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        [request] = messages
        assert isinstance(request, ModelRequest)
        [part] = request.parts
        assert isinstance(part, UserPromptPart)
        text = str(part.content)
        if seen is not None:
            seen.append(text)
        a, b = text.split("Answer A:")[1].split("Answer B:")
        better = "B" if word in b and word not in a else "A"
        [tool] = info.output_tools
        return ModelResponse(
            parts=[
                ToolCallPart(tool.name, {"reason": f"{better} is it", "better": better})
            ]
        )

    return FunctionModel(reply)


def replying(text: str) -> FunctionModel:
    """A model that answers every request with ``text``."""

    def reply(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(text)])

    return FunctionModel(reply)


def failing(status: int, body: str = "provider said no") -> FunctionModel:
    """A model whose provider answers every request with HTTP ``status``."""

    def fail(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(status, "gpt-4o-mini", body=body)

    return FunctionModel(fail)


def agent_for(use_case: UseCase, model: object, **kwargs: object) -> Agent[None, str]:
    with override_models(model):  # type: ignore[arg-type]
        return build_agent(use_case, **kwargs)  # type: ignore[call-overload,no-any-return]


class RecordingOpik(BaseHTTPRequestHandler):
    """Records every request body by path, and answers Keycloak token requests."""

    protocol_version = "HTTP/1.1"
    received: list[tuple[str, bytes]]

    def _answer(self) -> None:
        body = self.rfile.read(int(self.headers.get("content-length", 0)))
        if self.headers.get("content-encoding") == "gzip":
            body = gzip.decompress(body)
        self.received.append((self.path, body))
        reply = (
            json.dumps({"access_token": "token", "expires_in": 300}).encode()
            if self.path.endswith("/token")
            else b"{}"
        )
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    do_GET = do_POST = do_PATCH = do_PUT = _answer  # noqa: N815

    def log_message(self, *_args: object) -> None:
        pass


_REAL_EXPORTER = opik_destination._exporter  # noqa: SLF001


@pytest.fixture
def recording_opik(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[list[tuple[str, bytes]]]:
    """Send Opik's traffic to a server that records it, and return what it got.

    The server's base URL is ``OPIK_URL_OVERRIDE`` without its ``/api``.
    """
    received: list[tuple[str, bytes]] = []
    handler = type("Handler", (RecordingOpik,), {"received": received})
    with serving(handler) as url:
        monkeypatch.setattr(opik_destination, "_exporter", _REAL_EXPORTER)
        # Set and restored here rather than by monkeypatch, which restores after
        # the autouse ``exported`` fixture's flush has built the SDK's next client.
        previous = os.environ["OPIK_URL_OVERRIDE"]
        os.environ["OPIK_URL_OVERRIDE"] = f"{url}/api"
        # The SDK's client reads its URL when it is built.
        reset_global_client()
        yield received
        os.environ["OPIK_URL_OVERRIDE"] = previous
        tracing.reset()
        reset_global_client()


@pytest.fixture
def unconfigured_opik(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Generator[None]:
    """No Opik instance named: no URL or API key in the environment, and an empty
    SDK config file, so a developer's ``~/.opik.config`` cannot leak in."""
    config = tmp_path / "opik.config"
    config.write_text("")
    monkeypatch.delenv("OPIK_URL_OVERRIDE")
    monkeypatch.delenv("OPIK_API_KEY", raising=False)
    monkeypatch.setenv("OPIK_CONFIG_PATH", str(config))
    monkeypatch.setattr(trace_destinations, "_warned", set())
    tracing.reset()
    yield
    tracing.reset()
