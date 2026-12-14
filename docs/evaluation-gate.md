# Evaluation gates

A use case whose output a learner or instructor sees runs an evaluation on every pull request
that changes its prompt version, model, fallback list, or retrieval and tool configuration
([`llm-opik-lifecycle-spec.md`](https://github.com/mitodl/ol-infrastructure/blob/main/docs/plans/llm-opik-lifecycle-spec.md)
§5.1). Each one declares a gate in its repository; `ol-llm-eval gate` runs it, and the reusable
workflow [`evaluation-gate.yml`](../.github/workflows/evaluation-gate.yml) runs that on pull
requests and posts the result.

## The declaration

The versions under test come from the app's [pointer file](prompt-promotion.md), the one file
that says which version production runs:

```toml
app = "dagster-ml"
exports = "prompts"

[prompts]
feedback-summary = "v4"
```

The gate is a TOML file next to the prompt, owned by the app team. It names the pointer file
(relative to itself) and the prompts it tests, and its `app` must be the pointer file's `app`:

```toml
app = "dagster-ml"                       # the app, which owns the prompts and dataset
use_case = "feedback-summary"
mode = "advisory"                        # every gate starts advisory
suite = "feedback_summary_eval:suite"    # module:attribute
judge_model = "bedrock:us.anthropic.claude-sonnet-5"
judge_max_tokens = 1024                  # optional; bounds each judge call's output
pointers = "../prompts.toml"             # the app's pointer file
prompts = ["feedback-summary"]           # tested at the version it points at

[dataset]
name = "feedback-summary-golden"
version = "v2"                           # pinned; changing it is a reviewed change
file = "feedback_summary_golden.json"    # optional; seeded before each run

[[thresholds]]                           # a deterministic validator passes on every item
metric = "placeholders"
minimum = 1.0

[[thresholds]]                           # a judged metric may drop 0.05 below the baseline
metric = "answer_relevance_metric"
tolerance = 0.05
direction = "higher"                     # required with a tolerance and no bound

[[thresholds]]                           # lower is better, so a maximum and a rise
metric = "hallucination_metric"
maximum = 0.3
tolerance = 0.05
```

A pull request that promotes a prompt changes its pointer, so its gate runs the new version,
and merging it moves `production` to the version the gate ran. A model or configuration change
runs the production version unchanged.

A threshold takes a `minimum`, a `maximum`, a `tolerance`, or a combination. `tolerance` is
measured from the baseline in the direction that is worse: down for a metric where higher is
better, up for one where lower is better. A threshold with a `minimum` is higher-is-better and
one with only a `maximum` is lower-is-better; a tolerance with no bound must say which with
`direction = "higher"` or `"lower"`, since guessing wrong would pass a regression. Any item
left unscored fails its metric, and so does a mean that is not a number.

A metric can say it does not apply to an item, e.g. a retrieval metric for an answer that
retrieved nothing, by returning a `Score` with `not_applicable=True` and the reason. That item
is left out of the mean and is not unscored; the report counts it apart ("2 scored, 1 not
applicable"). A metric that applied to no item had nothing to measure, so it misses its
threshold ("applied to no item"): an advisory gate reports the miss and a blocking one fails.
That is not a gate that could not run, which a metric that failed on every item it applied to
still is. In Opik the item has no score under the
metric's name, so Opik's mean for it leaves the item out too; a score named
`<metric>.not_applicable`, valued 1.0 with the reason, marks it.

Until there is a baseline, a tolerance-only threshold is reported as `not compared`, which is
neither a pass nor a miss.

## The suite

`suite` names a callable that takes a `GateContext` and returns a `Suite`. The module is
imported with the declaration's directory first on `sys.path`, so it can sit beside it.

```python
from ol_llm import UseCase, complete_sync
from ol_llm.evaluation import ValidatorMetric, answer_relevance
from ol_llm.gate import GateContext, Suite

SUMMARY = UseCase(
    app="dagster-ml",
    name="feedback-summary",
    profile="batch",
    model="bedrock:global.anthropic.claude-haiku-4-5-20251001-v1:0",
)


def placeholders_kept(text: str, output: str) -> bool: ...


def suite(context: GateContext) -> Suite:
    prompt = context.prompts["feedback-summary"]

    def task(item: dict) -> dict:
        result = complete_sync(SUMMARY, prompt.format(text=item["text"]), prompt=prompt)
        return {"input": item["text"], "output": result.output}

    return Suite(
        task=task,
        metrics=[
            ValidatorMetric("placeholders", placeholders_kept),
            answer_relevance(context.require_judge()),
        ],
        experiment_config={"model": SUMMARY.model},
    )
```

`context.require_judge()` returns the declared judge, built with `judge_model`, so its calls
are routed, traced, and costed under `eval-judge` like any other call. It should not be the
model under test. `judge_max_tokens` (a positive int, needs `judge_model`) caps each judge
call's output. Set it for a Bedrock judge: without it the request asks for the model's maximum
output, and Bedrock reserves that against the account's tokens-per-minute quota at the start of
each call, so the experiment throttles early. A Claude judge's thinking tokens count toward the
cap, so leave room for them. The metrics are ol-llm's (`ol_llm.evaluation.Metric`):
`ValidatorMetric`, the judge metrics `hallucination`, `answer_relevance`, `context_precision`,
`context_recall` and `geval`, or a `Metric` subclass of the app's own. A suite imports no Opik.

The gate runs on the experiment backend `OL_LLM_EXPERIMENT_BACKEND` names, Opik by default
(see `ol_llm.experiments`); the declaration and the suite do not change with it.

## Running it

```sh
ol-llm-eval gate evaluation/feedback-summary.gate.toml --change pr-123 --report report.md
```

It fetches the pinned prompt versions, seeds `file` when there is one, and checks the dataset
has the pinned version and that the version holds every item in `file`. It then runs one
experiment tagged `gate:<use_case>` and `change:<change>`, compares it with the thresholds and
the baseline, and writes the report. It exits 0 on a pass or an advisory miss, 1 on a blocking
miss, and 2 when the gate cannot run, in either mode, saying what to change: a missing dataset,
dataset version, or prompt version, a pinned dataset version without every item in `file`, a
golden file that cannot be read or seeded, a judge model the catalog does not list, a
declaration that does not parse, a suite that does not import. It also exits 2 when the
experiment ran but evaluated nothing: the dataset version has no items, the task raised an
`LLMError` on every item (credentials, model access, a gateway route), or a thresholded metric
scored no item it applied to. A thresholded metric that applied to no item is a miss instead
(exit 0 or 1 by mode), and the run is not recorded as a baseline, since it has no mean for
that metric and would hide an older baseline that does.

## Baselines

The baseline is the newest run of the gate made with `--record-baseline`, on the pinned
dataset version, that ran every prompt's `production`-labeled version. The workflow records
one on a push, a manual run, or a scheduled run on the default branch, so a use case gets its
first baseline from a manual run of the workflow on the default branch. Until then, and after
the dataset pin changes, only the fixed bounds apply and the report says there is no
baseline.

The spec defines the baseline as the last experiment for the production version. Pull
requests also run that version (any model or configuration change does), so taking any such
experiment would measure a change against an unmerged one.

## Pairwise comparison with the baseline

Thresholds bound each metric's mean, so they can say an answer got worse on a scale, but not
whether the judge would rather have the baseline's answer to the same question. A gate gets
that by declaring `[pairwise]` with the criteria for its use case, and a threshold on
`win_rate_vs_baseline`, added to a declaration like the one above:

```toml
[pairwise]
criteria = """
Choose the response that best serves the learner who asked. Prefer responses that are
accurate and supported by the retrieval context, that address what was asked including
qualifiers such as "basic" or "free", and that are clear and appropriately concise.
"""
answer_fields = ["output"]               # the task output fields the judge compares

[[thresholds]]
metric = "win_rate_vs_baseline"
minimum = 0.45
```

Once the experiment has run, `ol_llm.evaluation.judge_pairwise` pairs its items with the
baseline's by dataset item id (the baseline is on the same pinned dataset version, so every
item should pair). For each pair, the declared `judge_model` sees the dataset item and the two
answers' `answer_fields`, and says which better meets the criteria, or that neither does. It
is asked twice, once with each answer first. When the two orders agree that is the verdict,
and when they do not the item is a tie, so a judge that favors whichever answer comes first
cannot decide an item. The judge's calls go through ol-llm under the `eval-judge` use case, so
each is a trace in the app's project like any other judge call.

Each verdict is logged on the run's experiment item as a `win_rate_vs_baseline` score: 1 for a
win, 0.5 for a tie, 0 for a loss, with the judge's reason for each order and the verdict as the
score's category. A tie counts as half a win, so the win rate is the mean of those scores, and
0.5 means the change did as well as the baseline. The report also counts wins, ties, and losses, and how many ties came from the two
orders disagreeing. `minimum = 0.45` lets a change lose slightly more items than it wins, since
a judge is noisy.

An item in only one of the two experiments, or one where the baseline has no answer (its task
raised an `LLMError`, or its output lacks one of `answer_fields`), has no pair and does not
count either way; the report says how many there were and why. When no item has a pair, e.g.
right after a change to `answer_fields`, the win rate is `not compared` until the next
default-branch run records a baseline with those fields. An item the run's task raised on, or
the judge raised on, counts as unscored, which fails the threshold as it does for any other
metric, and a run where the judge raised on every pair cannot run (exit 2). A pairwise
comparison takes one trial per item, and needs every one of the run's answers to have the
`answer_fields`; the gate cannot run if either is not so.

With no baseline, `win_rate_vs_baseline` is `not compared`, as a tolerance-only threshold is,
and the judge is not called. The threshold takes a `minimum` or `maximum` and no `tolerance`,
since the win rate is already relative to the baseline. The criteria above are a start for
the chat bots, from learn-ai's `rag_evaluation --pairwise`; each use case should write its own.

## The workflow

```yaml
name: evaluation gate

on:
  pull_request:
    paths:
      - "dg_projects/ml/ml/lib/summarize.py"
      - "dg_projects/ml/prompts.toml"
      - "dg_projects/ml/evaluation/**"
  push:
    branches: [main]
    paths:
      - "dg_projects/ml/ml/lib/summarize.py"
      - "dg_projects/ml/prompts.toml"
      - "dg_projects/ml/evaluation/**"
  workflow_dispatch:

permissions: {}

jobs:
  feedback-summary:
    uses: mitodl/ol-llm/.github/workflows/evaluation-gate.yml@<commit> # ol-llm-v<version>
    permissions:
      contents: read
      pull-requests: write
      id-token: write
    with:
      gate: evaluation/feedback-summary.gate.toml
      working-directory: dg_projects/ml
      opik-url: ${{ vars.OPIK_URL }}
      keycloak-token-url: ${{ vars.OPIK_KEYCLOAK_TOKEN_URL }}
      aws-role-arn: ${{ vars.EVALUATION_AWS_ROLE_ARN }}
    secrets:
      OPIK_KEYCLOAK_CLIENT_ID: ${{ secrets.OPIK_EVALUATION_CLIENT_ID }}
      OPIK_KEYCLOAK_CLIENT_SECRET: ${{ secrets.OPIK_EVALUATION_CLIENT_SECRET }}
```

The `paths` filter is what decides which changes require an evaluation (spec §5.1 item 1).
The job installs the calling project with `uv sync --frozen`, so ol-llm, its provider extras,
and the suite's code come from the caller's lockfile; opik must be installed whole there, not
with the slimming overrides (see `ol_llm.experiments.opik_backend`). Experiments are recorded with
`environment=ci`. Pull requests from forks get no secrets, so the job fails for them rather
than passing unevaluated. A job that fails before the gate reports (a failed install, missing
credentials) replaces the pull request comment with a link to its log, so an earlier run's
result does not stay up; a run cancelled by a newer push posts nothing.

The job needs Opik reachable from GitHub's runners and a Keycloak client of its own
(spec §1.2 item 3).
