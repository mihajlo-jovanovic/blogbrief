"""`relevance_bucket_match`: an `adk eval` custom metric for spec 11.8 triage.

### Why a custom metric at all

ADK 2.5.0 ships three families of metric, and none of them fits a stage whose
output is a JSON object of numbers:

- `tool_trajectory_avg_score` compares tool-call sequences. The classify stage
  makes no tool calls, so it scores 1.0 unconditionally -- it would pass a
  model that returned nonsense.
- `response_match_score` is ROUGE-1 over the final response text
  (`evaluation/final_response_match_v1.py`). Against JSON, most of the
  overlapping "words" are the schema's own key names, so a response with every
  score inverted still scores high. Worse than useless: confidently wrong.
- `final_response_match_v2` and the rubric metrics are LLM-as-judge. They would
  work, and they add a second model call, a judge to calibrate, and
  nondeterminism, to decide something as mechanical as "is 0.82 between 0.7 and
  1.0".

So this metric parses both sides and checks the thing that actually matters.

### What it scores

Per invocation: the fraction of expected articles whose returned `relevance`
falls inside its `[relevance_min, relevance_max]` band, and -- where the golden
case takes a position -- whose `fetch_full_text` vote matches. An article the
model failed to score at all counts as a miss, and **extra or renumbered
`article_id`s fail the invocation outright** (score 0.0), because spec 11.8's
output contract is "exactly one score object per article, ids copied verbatim"
and a batch whose ids drifted cannot be attributed to anything.

The overall score is the mean across invocations. Status is PASSED when it
reaches the threshold from `test_config.json`.

Registered through `custom_metrics` in the eval config; ADK loads it by dotted
path with `importlib.import_module`
(`evaluation/custom_metric_evaluator.py::_get_metric_function`) and calls it
with `(eval_metric, actual_invocations, expected_invocations,
conversation_scenario)`.
"""

from __future__ import annotations

import json
from typing import Any

METRIC_NAME = "relevance_bucket_match"

#: Used when the eval config supplies no threshold. Four of five bands correct.
DEFAULT_THRESHOLD = 0.8


def _text_of(content: Any) -> str:
    """Concatenate the text parts of a `genai_types.Content`, if any."""
    if content is None or not getattr(content, "parts", None):
        return ""
    return "".join(part.text for part in content.parts if getattr(part, "text", None))


def _scores_by_id(payload: str) -> dict[str, dict[str, Any]] | None:
    """Parse a `{"scores": [...]}` document into `{article_id: score}`.

    `None` means the text was not a usable scores document at all, which is a
    different failure from "the scores were wrong" and is reported as 0.0
    rather than crashing the eval run.
    """
    try:
        document = json.loads(payload)
    except (TypeError, ValueError):
        return None
    if not isinstance(document, dict):
        return None
    scores = document.get("scores")
    if not isinstance(scores, list):
        return None
    by_id: dict[str, dict[str, Any]] = {}
    for entry in scores:
        if not isinstance(entry, dict):
            return None
        article_id = entry.get("article_id")
        if not isinstance(article_id, str) or article_id in by_id:
            return None
        by_id[article_id] = entry
    return by_id


def _matches(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Whether one article's returned score satisfies its golden band."""
    relevance = actual.get("relevance")
    if not isinstance(relevance, int | float) or isinstance(relevance, bool):
        return False
    low = float(expected.get("relevance_min", 0.0))
    high = float(expected.get("relevance_max", 1.0))
    if not low <= float(relevance) <= high:
        return False
    if "fetch_full_text" in expected:
        return bool(actual.get("fetch_full_text")) is bool(expected["fetch_full_text"])
    return True


def score_invocation(actual_text: str, expected_text: str) -> float:
    """The metric's arithmetic, with no ADK types in sight.

    Split out so the whole thing is unit-testable offline; the ADK-facing
    function below is only unpacking and packing.
    """
    expected = _scores_by_id(expected_text)
    if not expected:
        return 0.0
    actual = _scores_by_id(actual_text)
    if actual is None:
        return 0.0
    # Spec 11.8: exactly one score per article, ids verbatim. A batch that came
    # back with different ids is not partially right.
    if set(actual) != set(expected):
        return 0.0
    matched = sum(1 for key, want in expected.items() if _matches(actual[key], want))
    return matched / len(expected)


def relevance_bucket_match(
    eval_metric: Any,
    actual_invocations: list[Any],
    expected_invocations: list[Any] | None = None,
    conversation_scenario: Any = None,
) -> Any:
    """The `adk eval` entry point (see the module docstring for the contract)."""
    # Imported here rather than at module scope: `blogbrief.evaluation` is part
    # of the shipped package, and importing ADK's eval machinery -- which pulls
    # in the judge models and metric registry -- must not be a side effect of
    # importing BlogBrief.
    from google.adk.evaluation.evaluator import (  # noqa: PLC0415
        EvalStatus,
        EvaluationResult,
        PerInvocationResult,
    )

    threshold = _threshold_of(eval_metric)
    expected = expected_invocations or []
    results: list[Any] = []
    for index, actual in enumerate(actual_invocations):
        reference = expected[index] if index < len(expected) else None
        score = (
            0.0
            if reference is None
            else score_invocation(
                _text_of(actual.final_response), _text_of(reference.final_response)
            )
        )
        results.append(
            PerInvocationResult(
                actual_invocation=actual,
                expected_invocation=reference,
                score=score,
                eval_status=(
                    EvalStatus.PASSED if score >= threshold else EvalStatus.FAILED
                ),
            )
        )

    if not results:
        return EvaluationResult(overall_eval_status=EvalStatus.NOT_EVALUATED)

    overall = sum(result.score or 0.0 for result in results) / len(results)
    return EvaluationResult(
        overall_score=overall,
        overall_eval_status=(
            EvalStatus.PASSED if overall >= threshold else EvalStatus.FAILED
        ),
        per_invocation_results=results,
    )


def _threshold_of(eval_metric: Any) -> float:
    """Read the threshold from the eval config.

    `_CustomMetricEvaluator` blanks `EvalMetric.threshold` before calling a
    custom function (it copies the metric and sets it to `None`), so the value
    from `test_config.json` survives only on `criterion.threshold`.
    """
    criterion = getattr(eval_metric, "criterion", None)
    threshold = getattr(criterion, "threshold", None)
    if threshold is None:
        threshold = getattr(eval_metric, "threshold", None)
    return DEFAULT_THRESHOLD if threshold is None else float(threshold)


__all__ = [
    "DEFAULT_THRESHOLD",
    "METRIC_NAME",
    "relevance_bucket_match",
    "score_invocation",
]
