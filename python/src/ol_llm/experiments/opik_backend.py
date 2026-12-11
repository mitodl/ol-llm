"""Opik as the experiment backend, and Opik's judge metrics as ol-llm metrics.

Datasets and experiments live in the Opik that tracing is configured for, an app's
namespace is its Opik project, and ``opik.evaluate`` runs each experiment, so the
experiment links the prompt versions under test and each item has a trace. ol-llm
metrics run as Opik ``BaseMetric`` objects.

The judge metrics (``hallucination`` and the others below) are Opik's metric
classes, which run in this process and need only a model: the judge, wrapped as an
``OpikBaseModel``. Given one, they do not import litellm. They keep Opik's score
names, e.g. ``hallucination_metric``, whatever backend runs the experiment.

Opik averages every feedback score of a name, so a score that is not applicable to
an item (``Score.not_applicable``) is not recorded under the metric's name. It is a
feedback score named for the metric with ``.not_applicable`` appended, valued 1.0,
with the reason; Opik's mean for the metric leaves the item out, the items that
carry the marker are the ones it did not apply to, and ``read_experiment`` reads it
back as not applicable. A score of any other kind named with that suffix is refused
when it is written, so it cannot be read back as a marker.

Run experiments where the Opik SDK is installed whole, not with the slimming
overrides: when a task or metric raises anything else, ``opik.evaluate`` checks
whether it was a rate limit by importing ``openai`` and ``litellm``
(``opik/evaluation/engine/exception_analyzer.py``), so without them that failure
aborts the run with ``ModuleNotFoundError``.
"""

import functools
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import httpx
import opik
import pydantic
from opik import context_storage, url_helpers
from opik.api_objects.dataset.dataset import DatasetVersion
from opik.api_objects.dataset.dataset_item import DatasetItem
from opik.evaluation.evaluation_result import EvaluationResult
from opik.evaluation.metrics import (
    AnswerRelevance,
    BaseMetric,
    ContextPrecision,
    ContextRecall,
    GEval,
    Hallucination,
    arguments_helpers,
    score_result,
)
from opik.evaluation.metrics.arguments_validator import validate_score_arguments
from opik.evaluation.models import OpikBaseModel
from opik.evaluation.models.base_model import ConversationDict
from opik.exceptions import DatasetVersionNotFound, ScoreMethodMissingArguments
from opik.rest_api.core import ApiError
from opik.types import BatchFeedbackScoreDict

from ol_llm import tracing
from ol_llm.experiments.interface import (
    MAX_EXPERIMENT_ITEMS,
    NOT_APPLICABLE_SUFFIX,
    DatasetNotFoundError,
    DatasetVersionNotFoundError,
    ExperimentBackend,
    ExperimentItem,
    ExperimentResult,
    ExperimentRun,
    ExperimentSummary,
    Metric,
    MissingMetricInputError,
    Score,
    Task,
    TraceScore,
    refuse_marker_name,
)
from ol_llm.judge import JudgeModel
from ol_llm.prompt_registry.opik_registry import opik_prompt, opik_version_id
from ol_llm.prompts import ManagedPrompt
from ol_llm.runs import LLMResult
from ol_llm.settings import get_settings
from ol_llm.trace_destinations.opik_destination import NOT_CONFIGURED, opik_configured

_ITEM_FIELDS = frozenset(
    {
        "id",
        "trace_id",
        "span_id",
        "source",
        "description",
        "evaluators",
        "execution_policy",
    }
)
"""The keys ``opik.api_objects.dataset.dataset_item.DatasetItem`` takes as its
own fields rather than as the item's data."""

_TRACE_TOOL_CONTEXT = "trace_tool_context"
"""What ``opik.evaluate`` adds to the inputs of a metric that takes ``**kwargs``,
which an ol-llm metric does not score on."""

_PAGE_SIZE = 100


class OpikExperimentBackend(ExperimentBackend):
    """Datasets and experiments in the Opik that tracing is configured for."""

    def disabled_reason(self) -> str | None:
        """Say why there is no Opik to run against: tracing is off or no URL is set."""
        if not tracing.enabled():
            return (
                "Tracing is off (OPIK_TRACK_DISABLE), so there is no Opik to run "
                "against"
            )
        if not opik_configured():
            return NOT_CONFIGURED
        return None

    def seed_dataset(
        self,
        name: str,
        items: Sequence[Mapping[str, Any]],
        *,
        app: str,
        description: str | None = None,
    ) -> str | None:
        """Insert the items into the dataset in the app's Opik project.

        The SDK hashes each item's content and skips one the dataset already
        holds, reading the existing items' hashes before the first insert into a
        dataset it fetched, and sends nothing when every item is already there.
        Each insert that adds items makes a new dataset version. Items removed
        from the file stay in the dataset: it is curated in Opik (spec §5.1 item
        6), and deleting there is a deliberate change.

        :raises ValueError: if an item has a field Opik keeps for itself, e.g.
            ``id`` or ``description``.
        """
        rows = [dict(item) for item in items]
        if reserved := sorted({key for row in rows for key in row} & _ITEM_FIELDS):
            msg = (
                f"Golden items may not have the fields {reserved}: Opik reads them "
                "as the dataset item's own (an id must be a UUID, a description is "
                "dropped from what the task sees). Rename them."
            )
            raise ValueError(msg)
        dataset = tracing.opik_client().get_or_create_dataset(
            name, description=description, project_name=app
        )
        dataset.insert(rows)
        return dataset.get_current_version_name()

    def latest_dataset_version(self, name: str, *, app: str) -> str | None:
        """Return the dataset's current version name."""
        return _dataset(name, app).get_current_version_name()

    def missing_items(
        self,
        name: str,
        items: Sequence[Mapping[str, Any]],
        *,
        app: str,
        version: str,
    ) -> int:
        """Count the items the version lacks, by the SDK's content hash."""
        pinned = _version(_dataset(name, app), version)
        if not items:
            return 0
        held = {DatasetItem(**item).content_hash() for item in pinned.get_items()}
        return len({DatasetItem(**item).content_hash() for item in items} - held)

    def linked_version(self, prompt: ManagedPrompt[Any]) -> str | None:
        """Return the Opik prompt version id, which experiments link by."""
        return opik_version_id(prompt.registry_ref)

    def run_experiment(self, run: ExperimentRun) -> ExperimentResult:
        """Run ``opik.evaluate`` with the managed prompts' Opik versions linked.

        :raises MissingMetricInputError: if a metric needs an input an item
            lacks, as ``_OpikMetric`` reported it to Opik's engine.
        """
        source = _dataset(run.dataset, run.app)
        try:
            result = self._evaluate(source, run)
        except ScoreMethodMissingArguments as exc:
            if isinstance(exc.__cause__, MissingMetricInputError):
                raise exc.__cause__ from None
            raise
        return _result(result)

    @staticmethod
    def _evaluate(source: opik.Dataset, run: ExperimentRun) -> EvaluationResult:
        return opik.evaluate(
            dataset=source
            if run.dataset_version is None
            else _version(source, run.dataset_version),
            task=_in_environment(run.task),
            scoring_metrics=[_OpikMetric(metric) for metric in run.metrics],
            experiment_name=run.name,
            experiment_config=dict(run.config),
            prompts=[
                prompt
                for p in run.prompts
                if (prompt := opik_prompt(p.registry_ref)) is not None
            ],
            scoring_key_mapping=dict(run.scoring_key_mapping),
            experiment_tags=list(run.tags),
            task_threads=run.threads,
        )

    def read_experiment(self, experiment_id: str) -> ExperimentResult:
        """Read the experiment's items; Opik keeps only the scores that succeeded."""
        experiment = tracing.opik_client().get_experiment_by_id(experiment_id)
        # One past the SDK's cap, which max_results=None does not lift.
        found = experiment.get_items(max_results=MAX_EXPERIMENT_ITEMS + 1)
        if len(found) > MAX_EXPERIMENT_ITEMS:
            msg = (
                f"Experiment {experiment_id} has more than {MAX_EXPERIMENT_ITEMS} "
                "items, more than the Opik SDK reads"
            )
            raise ValueError(msg)
        return ExperimentResult(
            experiment_id=experiment_id,
            name=experiment.name,
            url=None,
            items=tuple(
                ExperimentItem(
                    dataset_item_id=item.dataset_item_id,
                    trace_id=item.trace_id,
                    item=item.dataset_item_data or {},
                    output=item.evaluation_task_output or {},
                    # Opik sends a null value for a score it has no value for.
                    scores=tuple(
                        Score(name=s["name"], value=0.0, failed=True)
                        if s["value"] is None
                        else _score(s["name"], s["value"], s.get("reason"))
                        for s in item.feedback_scores
                    ),
                )
                for item in found
            ),
        )

    def experiment_dataset_version(self, experiment_id: str) -> str | None:
        """Return the dataset and dataset version ids the experiment records."""
        experiment = tracing.opik_client().rest_client.experiments.get_experiment_by_id(
            id=experiment_id
        )
        if experiment.dataset_version_id is None:
            return None
        return f"{experiment.dataset_id}/{experiment.dataset_version_id}"

    def log_scores(self, scores: Sequence[TraceScore], *, app: str) -> None:
        """Log the scores on the traces as feedback scores.

        :raises ValueError: for a score named like a not-applicable marker.
        """
        for score in scores:
            refuse_marker_name(score.name)
        tracing.opik_client().log_traces_feedback_scores(
            scores=[
                BatchFeedbackScoreDict(
                    id=score.trace_id,
                    name=score.name,
                    value=score.value,
                    reason=score.reason,
                    category_name=score.category,
                    project_name=app,
                )
                for score in scores
            ]
        )

    def tag_experiment(self, experiment_id: str, tag: str) -> None:
        """Add the tag through Opik's REST API."""
        tracing.opik_client().rest_client.experiments.update_experiment(
            experiment_id, tags_to_add=[tag]
        )

    def find_experiments(
        self, *, app: str, dataset: str, tags: Sequence[str]
    ) -> Iterator[ExperimentSummary]:
        """Page through the dataset's experiments that carry every tag.

        Opik filters on each tag (``=`` on a list is membership) and returns
        experiments by id, descending, when no sorting is given; ids are UUIDv7,
        so that is newest first. Checked against the Opik backend at 2.2.81 and
        2.2.103 (``ExperimentDAO.FIND``, ``FilterQueryBuilder``).
        """
        dataset_id = _dataset(dataset, app).id
        filters = json.dumps(
            [{"field": "tags", "operator": "=", "value": tag} for tag in tags]
        )
        rest = tracing.opik_client().rest_client
        page = 1
        while True:
            content = (
                rest.experiments.find_experiments(
                    page=page, size=_PAGE_SIZE, dataset_id=dataset_id, filters=filters
                ).content
                or []
            )
            for experiment in content:
                if experiment.id is None:
                    continue
                summary = experiment.dataset_version_summary
                yield ExperimentSummary(
                    experiment_id=experiment.id,
                    name=experiment.name,
                    url=_experiment_url(dataset_id, experiment.id),
                    tags=frozenset(experiment.tags or []),
                    prompt_versions=frozenset(
                        v.prompt_version_id
                        for v in experiment.prompt_versions or []
                        if v.prompt_version_id is not None
                    ),
                    dataset_version=None if summary is None else summary.version_name,
                    means={
                        s.name: s.value
                        for s in experiment.feedback_scores or []
                        if not s.name.endswith(NOT_APPLICABLE_SUFFIX)
                    },
                )
            if len(content) < _PAGE_SIZE:
                return
            page += 1


def _dataset(name: str, app: str) -> opik.Dataset:
    try:
        return tracing.opik_client().get_dataset(name, project_name=app)
    except ApiError as exc:
        if exc.status_code == httpx.codes.NOT_FOUND:
            msg = f"App {app!r} has no dataset {name!r}"
            raise DatasetNotFoundError(msg) from exc
        raise


def _version(dataset: opik.Dataset, version: str) -> DatasetVersion:
    try:
        return dataset.get_version_view(version)
    except DatasetVersionNotFound as exc:
        msg = f"Dataset {dataset.name!r} has no version {version}"
        raise DatasetVersionNotFoundError(
            msg, latest=dataset.get_current_version_name()
        ) from exc


def _experiment_url(dataset_id: str, experiment_id: str) -> str | None:
    client = tracing.opik_client()
    base_url = client.config.url_override
    if not base_url:
        return None
    return url_helpers.get_experiment_url_by_id(
        dataset_id=dataset_id,
        experiment_id=experiment_id,
        base_url=base_url,
        workspace=client.config.workspace,
    )


def _carry_environment() -> None:
    """Put the deployment environment on the item's trace and its open span.

    ``opik.evaluate`` opens each item's trace with no environment (``engine.py``),
    and Opik gives a nested span its parent's environment, so without this the
    task's and the judges' calls land in Opik's default environment instead of
    ``Settings.environment``, with a warning for each.
    ``opik_context`` hands out copies; these are the objects Opik sends when the
    span and trace close. The exact opik pin keeps ``context_storage`` stable.
    """
    environment = get_settings().environment
    if (trace := context_storage.get_trace_data()) is not None:
        trace.environment = environment
    if (span := context_storage.top_span_data()) is not None:
        span.environment = environment


def _in_environment(task: Task) -> Task:
    @functools.wraps(task)
    def run(item: dict[str, Any]) -> dict[str, Any]:
        _carry_environment()
        return task(item)

    return run


class _OpikMetric(BaseMetric):
    """An ol-llm metric as an Opik metric, so ``opik.evaluate`` scores with it.

    :param metric: the metric; its ``track`` decides whether Opik records its
        scoring as a span.
    """

    def __init__(self, metric: Metric) -> None:
        """Take the metric's name and tracking."""
        super().__init__(name=metric.name, track=metric.track)
        self.metric = metric

    def score(
        self,
        **inputs: Any,  # noqa: ANN401
    ) -> score_result.ScoreResult | list[score_result.ScoreResult]:
        """Score the item with the ol-llm metric.

        :raises ScoreMethodMissingArguments: for a missing input, which
            ``opik.evaluate`` aborts the run on.
        """
        _carry_environment()
        inputs.pop(_TRACE_TOOL_CONTEXT, None)
        try:
            found = self.metric.score(**inputs)
        except MissingMetricInputError as exc:
            raise ScoreMethodMissingArguments(
                exc.metric, exc.missing, exc.available
            ) from exc
        if isinstance(found, Score):
            return _to_opik(found)
        return [_to_opik(score) for score in found]


def _to_opik(score: Score) -> score_result.ScoreResult:
    refuse_marker_name(score.name)
    if score.not_applicable:
        return score_result.ScoreResult(
            name=f"{score.name}{NOT_APPLICABLE_SUFFIX}",
            value=1.0,
            reason=score.reason,
        )
    return score_result.ScoreResult(
        name=score.name,
        value=score.value,
        reason=score.reason,
        scoring_failed=score.failed,
    )


def _from_opik(result: score_result.ScoreResult) -> Score:
    return _score(
        result.name, result.value, result.reason, failed=result.scoring_failed
    )


def _score(
    name: str, value: float, reason: str | None, *, failed: bool = False
) -> Score:
    """Return a score as Opik recorded it, reading a not-applicable marker back."""
    if name.endswith(NOT_APPLICABLE_SUFFIX) and not failed:
        return Score(
            name=name.removesuffix(NOT_APPLICABLE_SUFFIX),
            value=0.0,
            reason=reason or "not applicable",
            not_applicable=True,
        )
    return Score(name=name, value=value, reason=reason, failed=failed)


def _result(result: EvaluationResult) -> ExperimentResult:
    return ExperimentResult(
        experiment_id=result.experiment_id,
        name=result.experiment_name,
        url=result.experiment_url,
        items=tuple(
            ExperimentItem(
                dataset_item_id=test.test_case.dataset_item_id,
                trace_id=test.test_case.trace_id,
                item=test.test_case.dataset_item_content or {},
                output=test.test_case.task_output or {},
                scores=tuple(_from_opik(s) for s in test.score_results),
            )
            for test in result.test_results
        ),
    )


class _OpikJudge(OpikBaseModel):
    """A ``JudgeModel`` as an ``OpikBaseModel``, the model Opik's judge metrics take.

    :param judge: the judge.
    """

    def __init__(self, judge: JudgeModel) -> None:
        """Take the judge's model id as the model name."""
        super().__init__(model_name=judge.model_name)
        self.judge = judge

    def generate_string(
        self,
        input: str,  # noqa: A002 - the base class's parameter name
        response_format: type[pydantic.BaseModel] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> str:
        """Answer one user message through the judge."""
        return self.judge.generate_string(input, response_format, **kwargs)

    async def agenerate_string(
        self,
        input: str,  # noqa: A002 - the base class's parameter name
        response_format: type[pydantic.BaseModel] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> str:
        """Answer one user message through the judge."""
        return await self.judge.agenerate_string(input, response_format, **kwargs)

    def generate_chat_completion(
        self,
        messages: list[ConversationDict],
        response_format: type[pydantic.BaseModel] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> ConversationDict:
        """Answer a conversation through the judge."""
        reply = self.judge.generate_chat_completion(messages, response_format, **kwargs)
        return {"role": "assistant", "content": reply["content"]}

    async def agenerate_chat_completion(
        self,
        messages: list[ConversationDict],
        response_format: type[pydantic.BaseModel] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> ConversationDict:
        """Answer a conversation through the judge."""
        reply = await self.judge.agenerate_chat_completion(
            messages, response_format, **kwargs
        )
        return {"role": "assistant", "content": reply["content"]}

    def generate_provider_response(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,  # noqa: ANN401
    ) -> LLMResult[str]:
        """Answer a conversation through the judge and return the whole result."""
        return self.judge.respond(messages, **kwargs)

    async def agenerate_provider_response(
        self,
        messages: list[dict[str, Any]],
        **kwargs: Any,  # noqa: ANN401
    ) -> LLMResult[str]:
        """Answer a conversation through the judge and return the whole result."""
        return await self.judge.arespond(messages, **kwargs)


class OpikJudgeMetric(Metric):
    """One of Opik's judge metrics as an ol-llm metric.

    Opik's metric runs in this process with the judge as its model.

    :param metric: the Opik metric, built untracked: the backend that runs the
        experiment traces the ol-llm metric instead.
    :param track: see ``Metric``.
    """

    def __init__(self, metric: BaseMetric, *, track: bool = True) -> None:
        """Take the Opik metric's name."""
        super().__init__(metric.name, track=track)
        self.metric = metric

    def score(self, **inputs: Any) -> Score | list[Score]:  # noqa: ANN401
        """Score the item with the Opik metric.

        :raises MissingMetricInputError: if an input it needs is missing.
        """
        try:
            validate_score_arguments(self.metric, inputs, None)
        except ScoreMethodMissingArguments as exc:
            raise MissingMetricInputError(
                self.name, exc.missing_required_arguments, inputs
            ) from exc
        positional, keyword = arguments_helpers.select_score_arguments(
            self.metric.score, inputs, self.name
        )
        found = self.metric.score(*positional, **keyword)
        if isinstance(found, list):
            return [_from_opik(result) for result in found]
        return _from_opik(found)


def _judge_metric(
    build: Callable[..., BaseMetric], judge: JudgeModel, *, track: bool
) -> OpikJudgeMetric:
    return OpikJudgeMetric(build(model=_OpikJudge(judge), track=False), track=track)


def hallucination(judge: JudgeModel, *, track: bool = True) -> OpikJudgeMetric:
    """Return Opik's ``Hallucination``, scored ``hallucination_metric``.

    1.0 when the output makes claims the context does not support, so lower is
    better. Needs ``input``, ``output`` and ``context``; without a context it
    judges the output against general knowledge.

    :param judge: the judge, from ``judge_model``.
    :param track: whether scoring is a span of the item's trace.
    :returns: the metric.
    :rtype: OpikJudgeMetric
    """
    return _judge_metric(Hallucination, judge, track=track)


def answer_relevance(
    judge: JudgeModel, *, require_context: bool = True, track: bool = True
) -> OpikJudgeMetric:
    """Return Opik's ``AnswerRelevance``, scored ``answer_relevance_metric``.

    Higher is better. Needs ``input`` and ``output``. Scoring an item with no
    ``context`` raises Opik's ``MetricComputationError`` unless
    ``require_context`` is off.

    :param judge: the judge, from ``judge_model``.
    :param require_context: whether an item with no ``context`` is refused; off,
        the judge scores the output against the input alone, e.g. for an answer
        that retrieved nothing.
    :param track: whether scoring is a span of the item's trace.
    :returns: the metric.
    :rtype: OpikJudgeMetric
    """
    return _judge_metric(
        functools.partial(AnswerRelevance, require_context=require_context),
        judge,
        track=track,
    )


def context_precision(judge: JudgeModel, *, track: bool = True) -> OpikJudgeMetric:
    """Return Opik's ``ContextPrecision``, scored ``context_precision_metric``.

    Higher is better. Needs ``input``, ``output``, ``expected_output`` and
    ``context``.

    :param judge: the judge, from ``judge_model``.
    :param track: whether scoring is a span of the item's trace.
    :returns: the metric.
    :rtype: OpikJudgeMetric
    """
    return _judge_metric(ContextPrecision, judge, track=track)


def context_recall(judge: JudgeModel, *, track: bool = True) -> OpikJudgeMetric:
    """Return Opik's ``ContextRecall``, scored ``context_recall_metric``.

    Higher is better. Needs ``input``, ``output``, ``expected_output`` and
    ``context``.

    :param judge: the judge, from ``judge_model``.
    :param track: whether scoring is a span of the item's trace.
    :returns: the metric.
    :rtype: OpikJudgeMetric
    """
    return _judge_metric(ContextRecall, judge, track=track)


GEVAL_SCORE_SCALE = (
    "FINAL SCORE: an integer from 0 to 10, where 0 fails the criteria entirely "
    "and 10 meets them fully."
)
"""The scale ``geval`` states after its steps. Opik's GEval divides the judge's
score by 10, but states the 0 to 10 scale only in the prompt that writes the steps,
which ``geval`` replaces."""


class _FixedStepsGEval(GEval):
    """Opik's GEval with evaluation steps given, not written by the judge.

    Opik's GEval asks the judge to write its steps from the criteria once per
    process, so two runs of one experiment could score on different steps.
    """

    def __init__(self, *, steps: str, **kwargs: Any) -> None:  # noqa: ANN401
        """Hold the steps; the rest goes to ``GEval``."""
        super().__init__(**kwargs)
        self.steps = steps

    def llm_chain_of_thought(self) -> str:
        """Return the given steps and the scale, without calling the judge."""
        return f"*** EVALUATION STEPS:\n{self.steps}\n\n{GEVAL_SCORE_SCALE}"

    async def allm_chain_of_thought(self) -> str:
        """Return the given steps and the scale, without calling the judge."""
        return self.llm_chain_of_thought()


def _field_text(value: object) -> str:
    if isinstance(value, list | tuple):
        return "\n\n".join(str(v) for v in value) or "(none)"
    return "(none)" if value is None or value == "" else str(value)


class GEvalMetric(Metric):
    """Opik's ``GEval`` on the judge, with fixed steps, as an ol-llm metric.

    GEval scores one text, so the item's fields are shown in it, each under its
    label. Build it with ``geval``.

    :param name: the score's name.
    :param judge: the judge, from ``judge_model``.
    :param task_introduction: who the judge is and what it judges.
    :param criteria: what a good answer does.
    :param steps: how the judge checks the criteria, in order.
    :param fields: ``(label, input)`` pairs: the item inputs the judge sees, in
        order, each under its label.
    :param track: see ``Metric``.
    :raises ValueError: if ``fields`` is empty, or ``name`` ends with the
        not-applicable marker suffix.
    """

    def __init__(  # noqa: PLR0913
        self,
        name: str,
        judge: JudgeModel,
        *,
        task_introduction: str,
        criteria: str,
        steps: str,
        fields: Sequence[tuple[str, str]],
        track: bool = True,
    ) -> None:
        """Build the GEval on the judge, untracked like the other judge metrics."""
        if not fields:
            msg = "geval needs at least one field to show the judge"
            raise ValueError(msg)
        refuse_marker_name(name)
        super().__init__(name, track=track)
        self.fields = tuple(fields)
        self.geval = _FixedStepsGEval(
            task_introduction=task_introduction,
            evaluation_criteria=criteria,
            steps=steps,
            model=_OpikJudge(judge),
            name=name,
            track=False,
        )

    def score(self, **inputs: Any) -> Score:  # noqa: ANN401
        """Score the item on its fields.

        An empty list or text, or ``None``, shows as ``(none)``.

        :raises MissingMetricInputError: if an input in ``fields`` is missing.
        """
        if missing := [key for _, key in self.fields if key not in inputs]:
            raise MissingMetricInputError(self.name, missing, inputs)
        shown = "\n\n".join(
            f"{label}:\n{_field_text(inputs[key])}" for label, key in self.fields
        )
        return _from_opik(self.geval.score(output=shown))


def geval(  # noqa: PLR0913
    judge: JudgeModel,
    name: str,
    *,
    task_introduction: str,
    criteria: str,
    steps: str,
    fields: Sequence[tuple[str, str]],
    track: bool = True,
) -> GEvalMetric:
    """Return Opik's ``GEval`` with fixed evaluation steps, scored ``name``.

    Higher is better, from 0 to 1 (the judge's 0 to 10 score divided by 10). The
    steps are given rather than written by the judge, so every run scores on the
    same ones.

    :param judge: the judge, from ``judge_model``.
    :param name: the score's name, which a threshold names.
    :param task_introduction: who the judge is and what it judges.
    :param criteria: what a good answer does.
    :param steps: how the judge checks the criteria, in order.
    :param fields: ``(label, input)`` pairs: the item inputs the judge sees, in
        order, each under its label, e.g. ``[("Question", "input"), ("Answer",
        "output")]``.
    :param track: whether scoring is a span of the item's trace.
    :returns: the metric.
    :rtype: GEvalMetric
    :raises ValueError: if ``fields`` is empty, or ``name`` ends with the
        not-applicable marker suffix.
    """
    return GEvalMetric(
        name,
        judge,
        task_introduction=task_introduction,
        criteria=criteria,
        steps=steps,
        fields=fields,
        track=track,
    )
