import json
import re
import sys
import textwrap
import uuid
from collections.abc import Callable, Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ol_llm.gate as gate_module
import opik
import pydantic
import pytest
from conftest import PromptLibrary, preferring
from ol_llm import fetch_prompt, tracing
from ol_llm.errors import LLMError, LLMRejected
from ol_llm.evaluation import (
    PAIRWISE_METRIC,
    Metric,
    Score,
    Threshold,
    ValidatorMetric,
    evaluate,
    main,
)
from ol_llm.experiments import DatasetVersionNotFoundError
from ol_llm.gate import (
    BASELINE_TAG,
    GATE_ERROR_STATUS,
    GateConfigurationError,
    GateContext,
    GateDeclaration,
    PairwiseDeclaration,
    Suite,
    load_suite,
    run_gate,
)
from ol_llm.models import override_models
from ol_llm.pointers import PointerError
from ol_llm.settings import Settings
from ol_llm.tracing import TracingConfig
from opik.api_objects.dataset.dataset_item import DatasetItem
from opik.api_objects.experiment.experiment_item import ExperimentItemContent
from opik.evaluation import test_case, test_result
from opik.evaluation.evaluation_result import EvaluationResult
from opik.exceptions import DatasetVersionNotFound
from opik.rest_api.core import ApiError
from opik.rest_api.types import (
    DatasetVersionSummaryPublic,
    ExperimentPublic,
    FeedbackScoreAveragePublic,
    PromptVersionLinkPublic,
)
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

APP = "dagster-ml"
USE_CASE = "feedback-summary"
DATASET = "feedback-summary-golden"
GOLDEN = [
    {"text": "The course was {great}.", "expected": "{great}"},
    {"text": "Too long; {lectures} dragged.", "expected": "{lectures}"},
]

GATE_TOML = f"""
app = "{APP}"
use_case = "{USE_CASE}"
suite = "unused:suite"
pointers = "prompts.toml"
prompts = ["{USE_CASE}"]

[dataset]
name = "{DATASET}"
version = "v1"

[[thresholds]]
metric = "placeholders"
minimum = 1.0

[[thresholds]]
metric = "brevity"
tolerance = 0.1
direction = "higher"
"""


def write_gate(directory: Path, gate: str = GATE_TOML, *, version: str = "v2") -> Path:
    """Write a declaration and the pointer file it names into a directory."""
    (directory / "prompts.toml").write_text(
        f'app = "{APP}"\nexports = "prompts"\n\n[prompts]\n{USE_CASE} = "{version}"\n',
        encoding="utf-8",
    )
    path = directory / "gate.toml"
    path.write_text(gate, encoding="utf-8")
    return path


class FakeDataset:
    """An Opik dataset whose versions hold every item inserted up to them."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.id = f"ds-{name}"
        self.versions: list[dict[str, dict[str, Any]]] = []

    def insert(self, items: list[dict[str, Any]], deduplication: bool = True) -> None:  # noqa: FBT001, FBT002
        assert deduplication
        current = dict(self.versions[-1]) if self.versions else {}
        new = {DatasetItem(**item).content_hash(): item for item in items}
        if any(key not in current for key in new):
            self.versions.append(current | new)

    def get_current_version_name(self) -> str | None:
        return f"v{len(self.versions)}" if self.versions else None

    def get_version_view(self, version_name: str) -> "FakeVersion":
        number = int(version_name.removeprefix("v"))
        if not 0 < number <= len(self.versions):
            raise DatasetVersionNotFound(version_name)
        return FakeVersion(self.versions[number - 1].values())


class FakeVersion(list[dict[str, Any]]):
    """A version view: ``opik.evaluate`` iterates it, and ``get_items`` lists it."""

    def get_items(self) -> list[dict[str, Any]]:
        """Each item's data plus its ``id``, as the SDK returns them."""
        return [{**item, "id": str(uuid.uuid4())} for item in self]


class FakeExperiments:
    def __init__(self) -> None:
        self.stored: list[ExperimentPublic] = []
        self.updates: list[tuple[str, dict[str, Any]]] = []
        self.queries: list[list[dict[str, str]]] = []

    def get_experiment_by_id(self, id: str) -> ExperimentPublic:  # noqa: A002
        """A stored experiment, or one ``fake_result`` ran on dataset v1."""
        stored = {e.id: e for e in self.stored}
        return stored.get(
            id,
            ExperimentPublic(
                id=id, dataset_id=f"ds-{DATASET}", dataset_version_id="dv-v1"
            ),
        )

    def find_experiments(
        self, *, page: int, size: int, dataset_id: str, filters: str
    ) -> SimpleNamespace:
        """Filter on tags with ``=`` as Opik does, newest first as its id order is."""
        self.queries.append(json.loads(filters))
        tags = {f["value"] for f in json.loads(filters) if f["field"] == "tags"}
        assert all(f["operator"] == "=" for f in json.loads(filters))
        matching = sorted(
            (
                e
                for e in self.stored
                if e.dataset_id == dataset_id and tags <= set(e.tags or [])
            ),
            key=lambda e: e.created_at,
            reverse=True,
        )
        return SimpleNamespace(content=matching[(page - 1) * size : page * size])

    def update_experiment(self, experiment_id: str, **fields: Any) -> None:  # noqa: ANN401
        self.updates.append((experiment_id, fields))


class FakeClient:
    """Datasets and experiments; prompts go to the SDK's real client."""

    def __init__(self, real: Callable[[], opik.Opik]) -> None:
        self._real = real
        self.datasets: dict[tuple[str, str], FakeDataset] = {}
        self.rest_client = SimpleNamespace(experiments=FakeExperiments())
        self.experiment_items: dict[str, list[ExperimentItemContent]] = {}
        self.feedback_scores: list[dict[str, Any]] = []

    def get_experiment_by_id(self, experiment_id: str) -> SimpleNamespace:
        items = self.experiment_items[experiment_id]
        return SimpleNamespace(
            name=experiment_id, get_items=lambda max_results: items[:max_results]
        )

    def log_traces_feedback_scores(self, scores: list[dict[str, Any]]) -> None:
        self.feedback_scores.extend(scores)

    def get_or_create_dataset(
        self, name: str, description: str | None, project_name: str
    ) -> FakeDataset:
        del description
        return self.datasets.setdefault((project_name, name), FakeDataset(name))

    def get_dataset(self, name: str, project_name: str) -> FakeDataset:
        if (project_name, name) not in self.datasets:
            raise ApiError(status_code=404, body={"errors": ["not found"]})
        return self.datasets[project_name, name]

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        return getattr(self._real(), name)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> FakeClient:
    fake = FakeClient(tracing.opik_client)
    monkeypatch.setattr(tracing, "opik_client", lambda: fake)
    return fake


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """``opik.evaluate``, scoring each item with the task and metrics in turn."""
    calls: list[dict[str, Any]] = []

    def fake_evaluate(**kwargs: Any) -> EvaluationResult:  # noqa: ANN401
        calls.append(kwargs)
        return fake_result(kwargs, number=len(calls))

    monkeypatch.setattr(opik, "evaluate", fake_evaluate)
    return calls


def fake_result(kwargs: dict[str, Any], *, number: int = 1) -> EvaluationResult:
    """Score each item with the task and metrics ``opik.evaluate`` was given."""
    results = []
    for i, item in enumerate(kwargs["dataset"]):
        output = kwargs["task"](item)
        inputs = {**item, **output}
        results.append(
            test_result.TestResult(
                test_case=test_case.TestCase(
                    trace_id=f"t{i}", dataset_item_id=f"i{i}", task_output=output
                ),
                score_results=[m.score(**inputs) for m in kwargs["scoring_metrics"]],
                trial_id=0,
            )
        )
    return EvaluationResult(
        experiment_id=f"exp-{number}",
        dataset_id=f"ds-{DATASET}",
        experiment_name=kwargs["experiment_name"],
        test_results=results,
        experiment_url=f"https://opik.example/exp-{number}",
        trial_count=1,
    )


@pytest.fixture
def prompts(prompt_library: PromptLibrary) -> PromptLibrary:
    """v1 in production, v2 under review, v3 a later draft."""
    prompt_library.add(
        USE_CASE, "Summarize {{text}}.", project_name=APP, environments=("production",)
    )
    prompt_library.add(USE_CASE, "Summarize {{text}}, briefly.", project_name=APP)
    prompt_library.add(USE_CASE, "Summarize {{text}} in a word.", project_name=APP)
    return prompt_library


def braces(text: str) -> set[str]:
    return {part.split("}")[0] for part in text.split("{")[1:]}


def suite(context: GateContext) -> Suite:
    prompt = context.prompts[USE_CASE]

    def task(item: dict[str, Any]) -> dict[str, Any]:
        return {"output": f"{prompt.version}: {item['expected']}"}

    return Suite(
        task=task,
        metrics=[
            ValidatorMetric(
                "placeholders",
                lambda text, output: braces(text) == braces(output),
                track=False,
            ),
            ValidatorMetric("brevity", lambda output: len(output) < 14, track=False),
        ],
        experiment_config={"model": "anthropic:claude-haiku-4-5"},
    )


def declaration(**changes: Any) -> GateDeclaration:  # noqa: ANN401
    data = {
        "app": APP,
        "use_case": USE_CASE,
        "suite": "unused:suite",
        "prompts": {USE_CASE: "v2"},
        "dataset": {"name": DATASET, "version": "v1"},
        "thresholds": [
            {"metric": "placeholders", "minimum": 1.0},
            {"metric": "brevity", "tolerance": 0.1, "direction": "higher"},
        ],
    }
    return GateDeclaration.model_validate(data | changes)


def seeded(client: FakeClient) -> FakeDataset:
    dataset = client.get_or_create_dataset(DATASET, None, APP)
    dataset.insert(GOLDEN)
    return dataset


def experiment(  # noqa: PLR0913
    prompt_library: PromptLibrary,
    *,
    version: str = "v1",
    tags: tuple[str, ...] = (f"gate:{USE_CASE}", BASELINE_TAG),
    dataset_version: str = "v1",
    brevity: float = 1.0,
    age_hours: int = 1,
    name: str | None = None,
    pairwise_score: float | None = None,
) -> ExperimentPublic:
    detail = next(
        v
        for v in prompt_library.prompts[APP, USE_CASE]
        if v["version_number"] == version
    )
    return ExperimentPublic(
        id=str(uuid.uuid4()),
        name=name,
        dataset_id=f"ds-{DATASET}",
        tags=list(tags),
        created_at=datetime.now(UTC) - timedelta(hours=age_hours),
        prompt_versions=[
            PromptVersionLinkPublic(
                prompt_version_id=detail["id"], prompt_id=detail["prompt_id"]
            )
        ],
        dataset_version_id=f"dv-{dataset_version}",
        dataset_version_summary=DatasetVersionSummaryPublic(
            version_name=dataset_version
        ),
        feedback_scores=[
            FeedbackScoreAveragePublic(name="placeholders", value=1.0),
            FeedbackScoreAveragePublic(name="brevity", value=brevity),
            *(
                []
                if pairwise_score is None
                else [
                    FeedbackScoreAveragePublic(
                        name=PAIRWISE_METRIC, value=pairwise_score
                    )
                ]
            ),
        ],
    )


# The declaration


def test_the_documented_declarations_are_valid(tmp_path: Path) -> None:
    doc = (WORKFLOW.parents[2] / "docs" / "evaluation-gate.md").read_text()
    # The second example adds pairwise judging to the first.
    pointers, first, second = re.findall(r"```toml\n(.*?)```", doc, flags=re.DOTALL)
    docstring = (gate_module.__doc__ or "").split("::\n", 1)[1].split("``suite``")[0]
    # Each example names the pointer file one directory up.
    (tmp_path / "prompts.toml").write_text(pointers, encoding="utf-8")
    (tmp_path / "evaluation").mkdir()
    path = tmp_path / "evaluation" / "gate.toml"

    for text in (first, first + second, textwrap.dedent(docstring)):
        path.write_text(text, encoding="utf-8")
        assert GateDeclaration.load(path).prompts == {USE_CASE: "v4"}


def test_a_declaration_loads_from_toml(tmp_path: Path) -> None:
    path = write_gate(tmp_path, GATE_TOML + "\n[dataset.extra]\n")
    with pytest.raises(pydantic.ValidationError, match="extra"):
        GateDeclaration.load(path)

    path.write_text(
        GATE_TOML.replace('version = "v1"', 'version = "v1"\nfile = "golden.json"'),
        encoding="utf-8",
    )
    loaded = GateDeclaration.load(path)

    assert loaded.mode == "advisory"
    assert loaded.prompts == {USE_CASE: "v2"}
    assert loaded.dataset.file == tmp_path / "golden.json"
    assert loaded.thresholds == [
        Threshold(metric="placeholders", minimum=1.0),
        Threshold(metric="brevity", tolerance=0.1, direction="higher"),
    ]


@pytest.mark.parametrize(
    ("gate", "pointers", "message"),
    [
        (
            GATE_TOML.replace(
                f'pointers = "prompts.toml"\nprompts = ["{USE_CASE}"]',
                f'[prompts]\n{USE_CASE} = "v2"',
            ),
            None,
            "reads its prompts' versions from the app's pointer file",
        ),
        (
            GATE_TOML,
            f'app = "other"\nexports = "p"\n[prompts]\n{USE_CASE} = "v2"\n',
            "other",
        ),
        (
            GATE_TOML,
            f'app = "{APP}"\nexports = "p"\n[prompts]\nanother = "v2"\n',
            "no pointer",
        ),
        (GATE_TOML.replace('"prompts.toml"', '"missing.toml"'), None, "missing.toml"),
        (
            GATE_TOML.replace(
                f'prompts = ["{USE_CASE}"]', f'prompts = [["{USE_CASE}"]]'
            ),
            None,
            "reads its prompts' versions from the app's pointer file",
        ),
    ],
)
def test_a_declaration_takes_its_versions_from_the_pointer_file(
    tmp_path: Path, gate: str, pointers: str | None, message: str
) -> None:
    path = write_gate(tmp_path, gate)
    if pointers is not None:
        (tmp_path / "prompts.toml").write_text(pointers, encoding="utf-8")

    with pytest.raises(PointerError, match=message):
        GateDeclaration.load(path)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"prompts": {USE_CASE: "2"}}, "should match pattern"),
        ({"prompts": {}}, "at least 1 item"),
        ({"dataset": {"name": DATASET, "version": "latest"}}, "should match pattern"),
        ({"thresholds": []}, "at least 1 item"),
        ({"thresholds": [{"metric": "brevity"}]}, "a minimum, a maximum, or a"),
        (
            {"thresholds": [{"metric": "brevity", "minimum": float("nan")}]},
            "not a finite number",
        ),
        (
            {"thresholds": [{"metric": "hallucination_metric", "tolerance": 0.05}]},
            'needs direction = "higher" or "lower"',
        ),
        (
            {
                "thresholds": [
                    {"metric": "b", "minimum": 1},
                    {"metric": "b", "maximum": 1},
                ]
            },
            "one threshold",
        ),
        ({"mode": "strict"}, "'advisory' or 'blocking'"),
        ({"judge_max_tokens": 512}, "judge_max_tokens needs judge_model"),
        (
            {"judge_model": "openai:gpt-4o-mini", "judge_max_tokens": 0},
            "greater than 0",
        ),
        ({"suite": "no_attribute"}, "should match pattern"),
        (
            {"pairwise": {"criteria": "Better."}, "judge_model": "openai:gpt-4o-mini"},
            f"needs a threshold on {PAIRWISE_METRIC}",
        ),
        (
            {
                "pairwise": {"criteria": "Better."},
                "thresholds": [{"metric": PAIRWISE_METRIC, "minimum": 0.45}],
            },
            "needs judge_model",
        ),
        (
            {"thresholds": [{"metric": PAIRWISE_METRIC, "minimum": 0.45}]},
            r"needs \[pairwise\] declared",
        ),
        (
            {
                "pairwise": {"criteria": "Better."},
                "judge_model": "openai:gpt-4o-mini",
                "thresholds": [
                    {"metric": PAIRWISE_METRIC, "minimum": 0.4, "tolerance": 0.05}
                ],
            },
            "not a tolerance",
        ),
        (
            {
                "pairwise": {"criteria": "  "},
                "judge_model": "openai:gpt-4o-mini",
                "thresholds": [{"metric": PAIRWISE_METRIC, "minimum": 0.45}],
            },
            "at least 1 character",
        ),
    ],
)
def test_a_declaration_refuses_what_cannot_gate(
    changes: dict[str, Any], message: str
) -> None:
    with pytest.raises(pydantic.ValidationError, match=message):
        declaration(**changes)


# Running


@pytest.mark.usefixtures("prompts")
def test_a_gate_runs_the_pinned_versions_and_tags_the_change(
    client: FakeClient, runs: list[dict[str, Any]]
) -> None:
    seeded(client)
    seeded(client).insert([{"text": "{later}", "expected": "{later}"}])

    outcome = run_gate(declaration(), suite=suite, change="pr-12")

    [call] = runs
    assert [p.version for p in call["prompts"]] == ["v2"]
    assert len(call["dataset"]) == len(GOLDEN)
    assert call["experiment_name"] == f"{USE_CASE} pr-12"
    assert call["experiment_tags"] == [
        f"app:{APP}",
        "env:ci",
        f"gate:{USE_CASE}",
        "change:pr-12",
    ]
    assert call["experiment_config"] == {
        "environment": "ci",
        "model": "anthropic:claude-haiku-4-5",
        "gate": USE_CASE,
        "gate_mode": "advisory",
        "change": "pr-12",
        "judge_model": None,
    }
    assert outcome.report.passed
    assert not outcome.failed
    assert outcome.exit_status == 0
    assert outcome.prompt_versions == {USE_CASE: "v2"}
    assert outcome.baseline is None
    assert "no default-branch run" in (outcome.baseline_note or "")
    assert not client.rest_client.experiments.updates
    # brevity has only a tolerance, so with no baseline its 0.5 is not compared.
    _, brevity = outcome.report.outcomes
    assert brevity.status == "not compared"
    markdown = outcome.markdown()
    assert "no threshold missed, 1 not compared (advisory)" in markdown
    assert "| 2 of 2 | not compared |" in markdown


@pytest.mark.usefixtures("prompts", "unconfigured_opik")
def test_a_gate_without_an_opik_url_cannot_run() -> None:
    with pytest.raises(GateConfigurationError, match="OPIK_URL_OVERRIDE"):
        run_gate(declaration(), suite=suite, change="pr-12")


@pytest.mark.usefixtures("prompts")
def test_a_missing_dataset_fails_with_how_to_create_it(
    client: FakeClient, runs: list[dict[str, Any]]
) -> None:
    del client
    with pytest.raises(GateConfigurationError, match="ol-llm-eval seed"):
        run_gate(declaration(), suite=suite, change="pr-12")
    assert not runs


@pytest.mark.usefixtures("prompts")
def test_a_missing_dataset_version_fails(
    client: FakeClient, runs: list[dict[str, Any]]
) -> None:
    seeded(client)
    pin = {"name": DATASET, "version": "v4"}

    with pytest.raises(GateConfigurationError, match="no version v4; its latest is v1"):
        run_gate(declaration(dataset=pin), suite=suite, change="pr-12")
    assert not runs


def test_evaluating_a_missing_dataset_version_raises_the_libraries_error(
    client: FakeClient, prompt_library: PromptLibrary
) -> None:
    seeded(client)
    prompt_library.add(USE_CASE, "Summarize {{text}}.", project_name=APP)
    prompt = fetch_prompt(USE_CASE, app=APP, version="v1")
    assert prompt is not None

    with pytest.raises(DatasetVersionNotFoundError) as caught:
        evaluate(
            lambda item: item,
            dataset=DATASET,
            app=APP,
            metrics=[],
            prompts=[prompt],
            dataset_version="v9",
        )
    assert caught.value.latest == "v1"


@pytest.mark.usefixtures("client", "prompts")
def test_a_declared_file_seeds_the_dataset(
    tmp_path: Path, runs: list[dict[str, Any]]
) -> None:
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps(GOLDEN), encoding="utf-8")
    pin = {"name": DATASET, "version": "v1", "file": str(golden)}

    run_gate(declaration(dataset=pin), suite=suite, change="pr-12")
    run_gate(declaration(dataset=pin), suite=suite, change="pr-12")

    assert [len(call["dataset"]) for call in runs] == [2, 2]


@pytest.mark.usefixtures("prompts")
def test_seeding_new_items_under_an_old_pin_fails(
    client: FakeClient, tmp_path: Path, runs: list[dict[str, Any]]
) -> None:
    seeded(client)
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps([*GOLDEN, {"text": "{x}", "expected": "{x}"}]))
    pin = {"name": DATASET, "version": "v1", "file": str(golden)}

    with pytest.raises(GateConfigurationError, match=r'dataset\.version = "v2"'):
        run_gate(declaration(dataset=pin), suite=suite, change="pr-12")
    assert not runs


@pytest.mark.usefixtures("prompts")
def test_a_retry_under_the_old_pin_still_fails(
    client: FakeClient, tmp_path: Path, runs: list[dict[str, Any]]
) -> None:
    # The first run seeds v2 and fails; the retry seeds nothing new, so v1 stays
    # the pin it rejected.
    seeded(client)
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps([*GOLDEN, {"text": "{x}", "expected": "{x}"}]))
    pin = {"name": DATASET, "version": "v1", "file": str(golden)}

    for _ in range(2):
        with pytest.raises(GateConfigurationError, match="v1 lacks 1 of the items"):
            run_gate(declaration(dataset=pin), suite=suite, change="pr-12")
    assert not runs


@pytest.mark.usefixtures("prompts")
def test_an_old_pin_holding_every_file_item_runs(
    client: FakeClient, tmp_path: Path, runs: list[dict[str, Any]]
) -> None:
    # Another branch seeded v2; this branch's file only has v1's items.
    seeded(client).insert([{"text": "{x}", "expected": "{x}"}])
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps(GOLDEN))
    pin = {"name": DATASET, "version": "v1", "file": str(golden)}

    run_gate(declaration(dataset=pin), suite=suite, change="pr-12")

    assert [len(call["dataset"]) for call in runs] == [2]


@pytest.mark.usefixtures("prompts")
def test_a_missing_prompt_version_fails(
    client: FakeClient, runs: list[dict[str, Any]]
) -> None:
    seeded(client)

    with pytest.raises(
        GateConfigurationError, match="no prompt 'feedback-summary' at v9"
    ):
        run_gate(declaration(prompts={USE_CASE: "v9"}), suite=suite, change="pr-12")
    assert not runs


@pytest.mark.usefixtures("prompts")
def test_a_suite_that_needs_a_judge_says_so(client: FakeClient) -> None:
    seeded(client)

    def judged(context: GateContext) -> Suite:
        context.require_judge()
        raise AssertionError

    with pytest.raises(GateConfigurationError, match="set judge_model"):
        run_gate(declaration(), suite=judged, change="pr-12")


@pytest.mark.usefixtures("prompts")
def test_the_judge_is_built_through_the_library(client: FakeClient) -> None:
    seeded(client)
    judges = []

    def judged(context: GateContext) -> Suite:
        judges.append(context.require_judge())
        msg = "stop"
        raise GateConfigurationError(msg)

    with pytest.raises(GateConfigurationError, match="stop"):
        run_gate(
            declaration(judge_model="openai:gpt-4o-mini"), suite=judged, change="pr-1"
        )

    [judge] = judges
    assert (judge.use_case.app, judge.use_case.name) == (APP, "eval-judge")


@pytest.mark.usefixtures("prompts")
def test_the_declared_judge_max_tokens_reaches_the_judge(client: FakeClient) -> None:
    seeded(client)
    judges = []

    def judged(context: GateContext) -> Suite:
        judges.append(context.require_judge())
        msg = "stop"
        raise GateConfigurationError(msg)

    with pytest.raises(GateConfigurationError, match="stop"):
        run_gate(
            declaration(judge_model="openai:gpt-4o-mini", judge_max_tokens=512),
            suite=judged,
            change="pr-1",
        )

    [judge] = judges
    assert judge.max_tokens == 512


@pytest.mark.usefixtures("prompts")
def test_the_judge_max_tokens_is_part_of_the_experiment_config(
    client: FakeClient, runs: list[dict[str, Any]]
) -> None:
    seeded(client)
    run_gate(
        declaration(judge_model="openai:gpt-4o-mini", judge_max_tokens=512),
        suite=suite,
        change="pr-1",
    )
    [call] = runs
    assert call["experiment_config"]["judge_max_tokens"] == 512


@pytest.mark.usefixtures("prompts")
def test_an_uncataloged_judge_cannot_run(client: FakeClient) -> None:
    seeded(client)

    with pytest.raises(GateConfigurationError, match="not in the model catalog"):
        run_gate(
            declaration(judge_model="openai:gpt-9-judge"), suite=suite, change="pr-1"
        )


@pytest.mark.usefixtures("client", "prompts")
@pytest.mark.parametrize(
    ("content", "message"),
    [(None, "No such file"), ('{"a": []}', "pick one with group")],
)
def test_a_golden_file_that_cannot_be_read_cannot_run(
    tmp_path: Path, content: str | None, message: str
) -> None:
    golden = tmp_path / "golden.json"
    if content is not None:
        golden.write_text(content)
    pin = {"name": DATASET, "version": "v1", "file": str(golden)}

    with pytest.raises(GateConfigurationError, match=message):
        run_gate(declaration(dataset=pin), suite=suite, change="pr-1")


def failing_suite(error: Callable[[str], LLMError]) -> Callable[[GateContext], Suite]:
    def build(context: GateContext) -> Suite:
        built = suite(context)

        def task(item: dict[str, Any]) -> dict[str, Any]:
            raise error(item["text"])

        return Suite(task=task, metrics=built.metrics)

    return build


@pytest.mark.usefixtures("prompts", "runs")
@pytest.mark.parametrize("mode", ["advisory", "blocking"])
def test_a_gate_whose_every_task_raised_could_not_run(
    client: FakeClient, mode: str
) -> None:
    seeded(client)

    # evaluate's guard turns each LLMError into an output naming it.
    outcome = run_gate(
        declaration(mode=mode),
        suite=failing_suite(
            lambda text: LLMRejected(
                text, use_case=USE_CASE, model="bedrock:m", status_code=401
            )
        ),
        change="main",
        record_baseline=True,
    )

    assert outcome.not_run == (
        "the task raised an LLMError on every item (LLMRejected x2); the job log "
        "has each one."
    )
    assert outcome.exit_status == GATE_ERROR_STATUS
    assert not client.rest_client.experiments.updates
    assert not outcome.recorded_baseline
    assert outcome.markdown().startswith(
        f"### Evaluation gate `{USE_CASE}`: could not run ({mode})"
    )
    assert "Advisory" not in outcome.markdown()


@pytest.mark.usefixtures("prompts", "runs")
def test_a_metric_that_scored_no_item_could_not_run(client: FakeClient) -> None:
    seeded(client)

    def unscored(context: GateContext) -> Suite:
        built = suite(context)
        return Suite(task=built.task, metrics=built.metrics[:1])

    outcome = run_gate(declaration(), suite=unscored, change="pr-1")

    assert outcome.not_run is not None
    assert "no item has a score for ['brevity']" in outcome.not_run
    assert outcome.exit_status == GATE_ERROR_STATUS


class Grounded(Metric):
    """A metric that does not apply to an item whose expected text it skips."""

    def __init__(self, *skipped: str) -> None:
        super().__init__("grounded", track=False)
        self.skipped = skipped

    def score(self, expected: str, **_: object) -> Score:  # type: ignore[override]
        if expected in self.skipped:
            return Score(
                name=self.name, value=0.0, not_applicable=True, reason="no context"
            )
        return Score(name=self.name, value=1.0)


def grounded_suite(*skipped: str) -> Callable[[GateContext], Suite]:
    def build(context: GateContext) -> Suite:
        built = suite(context)
        return Suite(task=built.task, metrics=[*built.metrics, Grounded(*skipped)])

    return build


GROUNDED = {"metric": "grounded", "minimum": 1.0}


@pytest.mark.usefixtures("prompts", "runs")
def test_a_not_applicable_item_is_counted_apart_from_the_scored_ones(
    client: FakeClient,
) -> None:
    seeded(client)
    thresholds = [{"metric": "placeholders", "minimum": 1.0}, GROUNDED]

    outcome = run_gate(
        declaration(thresholds=thresholds),
        suite=grounded_suite("{lectures}"),
        change="pr-1",
    )

    assert outcome.not_run is None
    _, grounded = outcome.report.outcomes
    assert (grounded.mean, grounded.scored, grounded.unscored) == (1.0, 1, 0)
    assert (grounded.not_applicable, grounded.status) == (1, "pass")
    assert "PASS grounded: mean 1.00, needs >= 1.00 (1 scored, 1 not applicable)" in (
        outcome.describe()
    )
    assert "| 1 of 1, 1 not applicable | pass |" in outcome.markdown()


@pytest.mark.usefixtures("prompts", "runs")
@pytest.mark.parametrize(("mode", "exit_status"), [("advisory", 0), ("blocking", 1)])
def test_a_metric_that_applied_to_no_item_misses_its_threshold(
    client: FakeClient, mode: str, exit_status: int
) -> None:
    """Nothing to measure is a miss the gate reports, not a run that broke."""
    seeded(client)
    thresholds = [{"metric": "placeholders", "minimum": 1.0}, GROUNDED]

    outcome = run_gate(
        declaration(thresholds=thresholds, mode=mode),
        suite=grounded_suite("{great}", "{lectures}"),
        change="pr-1",
        record_baseline=True,
    )

    placeholders, grounded = outcome.report.outcomes
    assert outcome.not_run is None
    assert placeholders.status == "pass"
    assert (grounded.scored, grounded.not_applicable, grounded.status) == (0, 2, "fail")
    assert outcome.exit_status == exit_status
    assert "FAIL grounded: applied to no item, needs >= 1.00" in outcome.describe()
    markdown = outcome.markdown()
    assert (
        "| `grounded` | applied to no item | >= 1.00 |  | 0 of 0, 2 not applicable "
        "| fail |"
    ) in markdown
    assert "1 of 2 thresholds not met" in markdown
    assert ("Advisory: this gate reports and does not fail" in markdown) == (
        mode == "advisory"
    )
    # Without a mean for grounded it would shadow a baseline that has one.
    assert not outcome.recorded_baseline


@pytest.mark.usefixtures("prompts", "runs")
def test_a_metric_that_failed_on_every_item_it_applied_to_could_not_run(
    client: FakeClient,
) -> None:
    """A judge that raised on every applicable item is still a broken run."""

    class Broken(Grounded):
        def score(self, expected: str, **_: object) -> Score:  # type: ignore[override]
            if expected in self.skipped:
                return super().score(expected)
            return Score(name=self.name, value=0.0, failed=True, reason="judge raised")

    seeded(client)

    def build(context: GateContext) -> Suite:
        built = suite(context)
        return Suite(task=built.task, metrics=[*built.metrics, Broken("{lectures}")])

    outcome = run_gate(declaration(thresholds=[GROUNDED]), suite=build, change="pr-1")

    assert outcome.not_run is not None
    assert "no item has a score for ['grounded']" in outcome.not_run
    assert outcome.exit_status == GATE_ERROR_STATUS


# Baselines


@pytest.mark.usefixtures("runs")
def test_a_tolerance_is_measured_from_the_newest_baseline(
    client: FakeClient, prompts: PromptLibrary
) -> None:
    seeded(client)
    stored = client.rest_client.experiments.stored
    newest = experiment(prompts, brevity=1.0, age_hours=1, name="main abc123")
    stored.extend(
        [
            experiment(prompts, brevity=0.5, age_hours=5),
            newest,
            # Not baselines: a pull request's run, another gate, another prompt
            # version, another dataset version, all newer.
            experiment(
                prompts,
                tags=(f"gate:{USE_CASE}", "change:pr-11"),
                brevity=0.5,
                age_hours=0,
            ),
            experiment(
                prompts, tags=("gate:other", BASELINE_TAG), brevity=0.5, age_hours=0
            ),
            experiment(prompts, version="v3", brevity=0.5, age_hours=0),
            experiment(prompts, dataset_version="v2", brevity=0.5, age_hours=0),
        ]
    )

    outcome = run_gate(declaration(), suite=suite, change="pr-12")

    assert outcome.baseline is not None
    assert outcome.baseline.experiment_id == newest.id
    assert client.rest_client.experiments.queries == [
        [
            {"field": "tags", "operator": "=", "value": f"gate:{USE_CASE}"},
            {"field": "tags", "operator": "=", "value": BASELINE_TAG},
        ]
    ]
    assert outcome.baseline.prompt_versions == {USE_CASE: "v1"}
    # "v2: {great}" is short enough; "v2: {lectures}" is not, so brevity is 0.5,
    # more than 0.1 below the baseline's 1.0.
    placeholders, brevity = outcome.report.outcomes
    assert placeholders.passed
    assert (brevity.mean, brevity.baseline, brevity.passed) == (0.5, 1.0, False)
    assert not outcome.failed
    markdown = outcome.markdown()
    assert "1 of 2 thresholds not met (advisory)" in markdown
    assert (
        "| `brevity` | 0.50 | at most 0.10 below baseline | 1.00 | 2 of 2 | fail |"
        in markdown
    )
    assert "Baseline: [main abc123](" in markdown
    assert "Advisory: this gate reports and does not fail the check" in markdown


@pytest.mark.usefixtures("runs")
def test_a_blocking_gate_fails_below_the_baseline(
    client: FakeClient, prompts: PromptLibrary
) -> None:
    seeded(client)
    client.rest_client.experiments.stored.append(experiment(prompts, brevity=1.0))

    outcome = run_gate(declaration(mode="blocking"), suite=suite, change="pr-12")

    assert outcome.failed
    assert "Advisory" not in outcome.markdown()


@pytest.mark.usefixtures("runs")
def test_no_production_label_means_no_baseline(
    client: FakeClient, prompt_library: PromptLibrary
) -> None:
    prompt_library.add(USE_CASE, "Summarize {{text}}.", project_name=APP)
    prompt_library.add(USE_CASE, "Summarize {{text}}, briefly.", project_name=APP)
    seeded(client)

    outcome = run_gate(declaration(), suite=suite, change="pr-12")

    assert outcome.baseline is None
    assert outcome.baseline_note == (
        "no version of `feedback-summary` carries the production label."
    )
    assert "No baseline: no version" in outcome.markdown()


@pytest.mark.usefixtures("prompts", "runs")
def test_a_default_branch_run_records_itself_as_the_baseline(
    client: FakeClient,
) -> None:
    seeded(client)

    outcome = run_gate(
        declaration(prompts={USE_CASE: "v1"}),
        suite=suite,
        change="main",
        record_baseline=True,
    )

    assert client.rest_client.experiments.updates == [
        ("exp-1", {"tags_to_add": [BASELINE_TAG]})
    ]
    assert outcome.recorded_baseline
    assert "recorded as the baseline" in outcome.markdown()


# Pairwise


def pairwise(**changes: Any) -> GateDeclaration:  # noqa: ANN401
    return declaration(
        judge_model="openai:gpt-4o-mini",
        pairwise={"criteria": "Prefer the answer that keeps the placeholder."},
        thresholds=[
            {"metric": "placeholders", "minimum": 1.0},
            {"metric": PAIRWISE_METRIC, "minimum": 0.45},
        ],
        **changes,
    )


def baseline_answers(client: FakeClient, baseline: ExperimentPublic) -> None:
    """The baseline answered the first item without its placeholder."""
    assert baseline.id is not None
    client.experiment_items[baseline.id] = [
        ExperimentItemContent(
            id=f"b{i}",
            dataset_item_id=f"i{i}",
            trace_id=f"bt{i}",
            dataset_item_data=item,
            evaluation_task_output={"output": output},
            feedback_scores=[],
        )
        for i, (item, output) in enumerate(
            zip(GOLDEN, ["v1: great", "v1: {lectures}"], strict=True)
        )
    ]


@pytest.mark.usefixtures("prompts", "runs")
def test_pairwise_with_no_baseline_is_not_compared(client: FakeClient) -> None:
    seeded(client)

    outcome = run_gate(pairwise(), suite=suite, change="pr-12")

    assert outcome.pairwise is None
    assert not client.feedback_scores
    assert outcome.not_run is None
    assert outcome.exit_status == 0
    _, win_rate = outcome.report.outcomes
    assert win_rate.status == "not compared"
    markdown = outcome.markdown()
    assert (
        f"| `{PAIRWISE_METRIC}` | none | >= 0.45 |  | 0 of 0 | not compared |"
        in markdown
    )
    assert "or on the pairwise win rate, is not compared" in markdown


@pytest.mark.usefixtures("runs")
@pytest.mark.parametrize("minimum", [0.45, 0.8])
def test_pairwise_judges_the_run_against_the_baseline(
    client: FakeClient, prompts: PromptLibrary, minimum: float
) -> None:
    seeded(client)
    baseline = experiment(prompts, pairwise_score=0.9)
    client.rest_client.experiments.stored.append(baseline)
    baseline_answers(client, baseline)
    gate = pairwise(mode="blocking").model_copy(
        update={
            "thresholds": [
                Threshold(metric="placeholders", minimum=1.0),
                Threshold(metric=PAIRWISE_METRIC, minimum=minimum),
            ]
        }
    )

    with override_models(preferring("{great}")):
        outcome = run_gate(gate, suite=suite, change="pr-12")

    assert outcome.pairwise is not None
    assert outcome.pairwise.reference == baseline.id
    # The run kept {great} where the baseline dropped it, a win; both kept
    # {lectures}, so the judge's position decides each order, a tie.
    assert [
        (s["id"], s["value"], s["category_name"]) for s in client.feedback_scores
    ] == [
        ("t0", 1.0, "win"),
        ("t1", 0.5, "tie"),
    ]
    _, win_rate = outcome.report.outcomes
    assert (win_rate.mean, win_rate.scored, win_rate.baseline) == (0.75, 2, None)
    assert outcome.failed is (minimum > win_rate.mean)
    markdown = outcome.markdown()
    assert (
        f"| `{PAIRWISE_METRIC}` | 0.75 | >= {minimum:.2f} |  | 2 of 2 | "
        f"{win_rate.status} |"
    ) in markdown
    assert (
        "Pairwise against the baseline: Judged 2 pair(s) in both answer orders: 1 "
        "won, 1 tied (1 because the orders disagreed), 0 lost. A tie counts as half "
        "a win."
    ) in markdown


@pytest.mark.usefixtures("runs")
def test_a_pairwise_judge_that_judged_nothing_could_not_run(
    client: FakeClient, prompts: PromptLibrary
) -> None:
    seeded(client)
    baseline = experiment(prompts)
    client.rest_client.experiments.stored.append(baseline)
    baseline_answers(client, baseline)

    def refuse(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ModelHTTPError(400, "gpt-4o-mini", body="no")

    with override_models(FunctionModel(refuse)):
        outcome = run_gate(
            pairwise(prompts={USE_CASE: "v1"}),
            suite=suite,
            change="main",
            record_baseline=True,
        )

    assert outcome.not_run is not None
    assert outcome.not_run.startswith("the pairwise judge judged no pair.")
    assert "2 not judged (the judge raised LLMRejected x2)" in outcome.not_run
    assert outcome.exit_status == GATE_ERROR_STATUS
    assert not outcome.recorded_baseline


@pytest.mark.usefixtures("runs")
def test_new_answer_fields_leave_the_old_baseline_unpaired(
    client: FakeClient, prompts: PromptLibrary
) -> None:
    seeded(client)
    baseline = experiment(prompts)
    client.rest_client.experiments.stored.append(baseline)
    baseline_answers(client, baseline)
    gate = pairwise(prompts={USE_CASE: "v1"}).model_copy(
        update={
            "pairwise": PairwiseDeclaration(
                criteria="Better.", answer_fields=["output", "sources"]
            )
        }
    )

    def with_sources(context: GateContext) -> Suite:
        built = suite(context)
        return Suite(
            task=lambda item: {**built.task(item), "sources": []},
            metrics=built.metrics,
        )

    outcome = run_gate(gate, suite=with_sources, change="main", record_baseline=True)

    # The default-branch run records the baseline the next change pairs with.
    assert outcome.not_run is None
    assert outcome.recorded_baseline
    _, win_rate = outcome.report.outcomes
    assert win_rate.status == "not compared"
    assert outcome.pairwise is not None
    assert "2 not paired (the reference's answer has no ['sources'] x2)" in (
        outcome.markdown()
    )


@pytest.mark.usefixtures("runs")
def test_a_baseline_on_another_dataset_version_cannot_be_paired(
    client: FakeClient, prompts: PromptLibrary
) -> None:
    seeded(client)
    # Its summary names the pinned version, but its version id is another's.
    baseline = experiment(prompts).model_copy(update={"dataset_version_id": "dv-other"})
    client.rest_client.experiments.stored.append(baseline)
    baseline_answers(client, baseline)

    with pytest.raises(GateConfigurationError, match="same dataset version"):
        run_gate(pairwise(), suite=suite, change="pr-12")


# The command


@pytest.fixture
def gate_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Path]:
    """A declaration with its suite module beside it."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    module = f"gate_suite_{uuid.uuid4().hex}"
    (tmp_path / f"{module}.py").write_text(
        "from test_gate import suite\n", encoding="utf-8"
    )
    yield write_gate(tmp_path, GATE_TOML.replace("unused:suite", f"{module}:suite"))
    sys.modules.pop(module, None)


@pytest.mark.usefixtures("runs")
@pytest.mark.parametrize("case", [("advisory", 0), ("blocking", 1)])
def test_the_gate_command_fails_only_a_blocking_miss(
    client: FakeClient,
    prompts: PromptLibrary,
    gate_file: Path,
    capsys: pytest.CaptureFixture[str],
    case: tuple[str, int],
) -> None:
    mode, status = case
    seeded(client)
    client.rest_client.experiments.stored.append(experiment(prompts, brevity=1.0))
    gate_file.write_text(f'mode = "{mode}"\n' + gate_file.read_text())
    report = gate_file.with_name("report.md")

    argv = ["gate", str(gate_file), "--change", "pr-12", "--report", str(report)]

    assert main(argv) == status
    assert "FAIL brevity: mean 0.50, needs at most 0.10 below baseline" in (
        capsys.readouterr().out
    )
    assert report.read_text().startswith(
        f"### Evaluation gate `{USE_CASE}`: 1 of 2 thresholds not met ({mode})"
    )


@pytest.mark.usefixtures("client", "prompts", "runs")
@pytest.mark.parametrize("mode", ["advisory", "blocking"])
def test_the_gate_command_fails_a_gate_that_cannot_run(
    gate_file: Path, tmp_path: Path, mode: str
) -> None:
    gate_file.write_text(f'mode = "{mode}"\n' + gate_file.read_text())
    report = tmp_path / "report.md"

    argv = ["gate", str(gate_file), "--report", str(report)]

    assert main(argv) == GATE_ERROR_STATUS
    text = report.read_text()
    assert "could not run" in text
    assert f"has no dataset '{DATASET}'" in text


def misnamed_suite(context: GateContext) -> Suite:
    """A suite whose validator names an input nothing provides."""
    built = suite(context)
    return Suite(
        task=built.task,
        metrics=[
            ValidatorMetric(
                "placeholders",
                lambda source, output: braces(source) == braces(output),
                track=False,
            )
        ],
    )


@pytest.mark.usefixtures("runs")
def test_a_metrics_missing_input_is_a_gate_that_cannot_run(
    client: FakeClient, prompts: PromptLibrary, gate_file: Path
) -> None:
    del prompts
    seeded(client)
    module = re.search(r'suite = "(\w+):suite"', gate_file.read_text())
    assert module is not None
    (gate_file.parent / f"{module[1]}.py").write_text(
        "from test_gate import misnamed_suite as suite\n", encoding="utf-8"
    )
    report = gate_file.with_name("report.md")

    status = main(["gate", str(gate_file), "--report", str(report)])

    assert status == GATE_ERROR_STATUS
    text = report.read_text()
    assert "could not run" in text
    assert "The suite's metric 'placeholders' needs ['source']" in text
    # Field names only, never an item's content.
    assert "{great}" not in text


def test_the_gate_command_fails_a_malformed_declaration(tmp_path: Path) -> None:
    path = tmp_path / "gate.toml"
    path.write_text('app = "x"\n')
    report = tmp_path / "report.md"

    assert main(["gate", str(path), "--report", str(report)]) == GATE_ERROR_STATUS
    assert "pointer file" in report.read_text()


@pytest.mark.usefixtures("prompts")
def test_the_gate_command_reports_a_crash_without_its_message(
    client: FakeClient, gate_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded(client)

    def refuse(**_kwargs: Any) -> None:  # noqa: ANN401
        raise ApiError(status_code=401, body={"errors": ["secret request body"]})

    monkeypatch.setattr(opik, "evaluate", refuse)
    report = gate_file.with_name("report.md")

    with pytest.raises(ApiError):
        main(["gate", str(gate_file), "--report", str(report)])
    assert "raised `ApiError`" in report.read_text()
    assert "secret" not in report.read_text()


def test_a_suite_that_does_not_import_is_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(GateConfigurationError, match="Could not import the suite"):
        load_suite("no_such_module_here:suite", tmp_path)


# fetch_prompt


def test_fetch_prompt_reads_text_and_chat_prompts(
    prompt_library: PromptLibrary,
) -> None:
    prompt_library.add(
        "text", "Hi {{name}}.", project_name=APP, environments=("production",)
    )
    prompt_library.add(
        "chat", [{"role": "user", "content": "Hi {{name}}."}], project_name=APP
    )

    text = fetch_prompt("text", app=APP, environment="production")
    chat = fetch_prompt("chat", app=APP, version="v1")

    assert text is not None
    assert (text.version, text.format(name="Ada")) == ("v1", "Hi Ada.")
    assert chat is not None
    assert chat.format(name="Ada") == [{"role": "user", "content": "Hi Ada."}]
    assert fetch_prompt("text", app=APP, version="v2") is None
    assert fetch_prompt("chat", app=APP, environment="production") is None


def test_fetch_prompt_takes_one_selector() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        fetch_prompt("text", app=APP)
    with pytest.raises(ValueError, match="exactly one"):
        fetch_prompt("text", app=APP, version="v1", environment="production")


# The workflow

WORKFLOW = Path(__file__).parents[2] / ".github" / "workflows" / "evaluation-gate.yml"
ENV_LINE = re.compile(r"^ +([A-Z][A-Z0-9_]*): (\S+)", re.MULTILINE)


def test_the_workflow_sets_what_the_library_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate step's environment names the variables ol-llm reads, by name."""
    monkeypatch.delenv("OPIK_API_KEY", raising=False)
    step = WORKFLOW.read_text().split("- name: Run the gate\n", 1)[1]
    step = step.split("\n      - ", 1)[0]
    env = {name: "set" for name, _ in ENV_LINE.findall(step)}
    env["OL_LLM_ENVIRONMENT"] = dict(ENV_LINE.findall(step))["OL_LLM_ENVIRONMENT"]

    keycloak = TracingConfig.from_env(env).keycloak

    assert keycloak is not None
    assert keycloak.client_secret == "set"  # noqa: S105
    assert Settings.from_env(env).environment == "ci"
    assert {"OPIK_URL_OVERRIDE", "OPIK_WORKSPACE"} <= env.keys()
