"""The offline half of the classification eval set (plan §5, M7).

`adk eval` itself needs a live model and is a human-run command
(`tests/eval/README.md`). What can be checked here, and is:

- the committed `classify.evalset.json` still matches what the generator
  produces, so a change to `prompts/classify.py` cannot leave a stale eval set
  behind quietly;
- that file validates against ADK 2.5.0's own `EvalSet` model, so "runnable
  with `adk eval`" is a claim about the installed package rather than about a
  format someone remembered;
- the custom metric scores in-band, out-of-band, renamed-id, and malformed
  responses the way its docstring says it does.
"""

from __future__ import annotations

import json
from pathlib import Path

from google.adk.evaluation.eval_set import EvalSet

from blogbrief.evaluation import metrics
from blogbrief.evaluation.golden_cases import (
    GOLDEN_CASES,
    build_eval_set,
    eval_config,
    golden_reference,
)
from blogbrief.prompts import classify as classify_prompt

EVAL_SET_PATH = (
    Path(__file__).resolve().parents[1] / "eval" / "classify_agent" / "classify.evalset.json"
)


# ---------------------------------------------------------------------------
# The eval set artifact
# ---------------------------------------------------------------------------


def test_the_committed_eval_set_matches_the_generator() -> None:
    """Regenerate with `uv run python tests/eval/build_eval_set.py`."""
    committed = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    assert committed == build_eval_set()


def test_the_eval_set_validates_against_adks_own_model() -> None:
    """`adk eval` parses the file with this class, so this is the real check."""
    eval_set = EvalSet.model_validate_json(EVAL_SET_PATH.read_text(encoding="utf-8"))
    assert eval_set.eval_set_id == "classify_golden"
    assert len(eval_set.eval_cases) == 5


def test_every_case_carries_one_user_turn_and_one_golden_response() -> None:
    eval_set = EvalSet.model_validate_json(EVAL_SET_PATH.read_text(encoding="utf-8"))
    for case in eval_set.eval_cases:
        assert case.conversation is not None
        assert len(case.conversation) == 1
        invocation = case.conversation[0]
        assert invocation.user_content.parts
        assert invocation.final_response is not None


def test_the_payloads_are_built_by_the_production_prompt_builder() -> None:
    """The eval must not drift into testing a prompt the pipeline never sends."""
    eval_set = EvalSet.model_validate_json(EVAL_SET_PATH.read_text(encoding="utf-8"))
    by_id = {case.eval_id: case for case in eval_set.eval_cases}
    for case in GOLDEN_CASES:
        expected = classify_prompt.build_prompt(case.previews, config=eval_config())
        parts = by_id[case.eval_id].conversation[0].user_content.parts
        assert parts is not None
        assert parts[0].text == expected.payload


def test_the_prompt_version_is_recorded_in_the_description() -> None:
    """So a result file from six months ago says what it was measuring."""
    eval_set = EvalSet.model_validate_json(EVAL_SET_PATH.read_text(encoding="utf-8"))
    assert eval_set.description is not None
    assert classify_prompt.VERSION in eval_set.description


def test_the_test_config_points_at_the_importable_metric() -> None:
    config_path = EVAL_SET_PATH.parent / "test_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dotted = config["customMetrics"][metrics.METRIC_NAME]["codeConfig"]["name"]
    module_name, function_name = dotted.rsplit(".", 1)
    module = __import__(module_name, fromlist=[function_name])
    assert getattr(module, function_name) is metrics.relevance_bucket_match


# ---------------------------------------------------------------------------
# The custom metric
# ---------------------------------------------------------------------------


def actual(*scores: dict[str, object]) -> str:
    return json.dumps({"scores": list(scores)})


def expected_for(eval_id: str) -> str:
    case = next(item for item in GOLDEN_CASES if item.eval_id == eval_id)
    return json.dumps(golden_reference(case))


def test_a_relevance_inside_the_band_scores_one() -> None:
    text = actual(
        {"article_id": "eval-retrieval-latency", "relevance": 0.82, "fetch_full_text": True}
    )
    assert metrics.score_invocation(text, expected_for("clearly-relevant-technical")) == 1.0


def test_a_relevance_outside_the_band_scores_zero() -> None:
    text = actual(
        {"article_id": "eval-retrieval-latency", "relevance": 0.2, "fetch_full_text": True}
    )
    assert metrics.score_invocation(text, expected_for("clearly-relevant-technical")) == 0.0


def test_the_fetch_vote_is_checked_where_the_case_takes_a_position() -> None:
    """The terse-title case is about `fetch_full_text`, not the number."""
    text = actual(
        {"article_id": "eval-tokenizers-note", "relevance": 0.55, "fetch_full_text": False}
    )
    assert metrics.score_invocation(text, expected_for("terse-title-in-scope")) == 0.0


def test_a_batch_can_be_partially_right() -> None:
    text = actual(
        {"article_id": "eval-retrieval-latency", "relevance": 0.9},
        {"article_id": "eval-office-move", "relevance": 0.8},
    )
    assert metrics.score_invocation(text, expected_for("mixed-batch")) == 0.5


def test_a_batch_that_is_entirely_right_scores_one() -> None:
    text = actual(
        {"article_id": "eval-retrieval-latency", "relevance": 0.9},
        {"article_id": "eval-office-move", "relevance": 0.05},
    )
    assert metrics.score_invocation(text, expected_for("mixed-batch")) == 1.0


def test_renumbered_article_ids_fail_the_whole_invocation() -> None:
    """Spec 11.8: ids verbatim. A batch whose ids drifted means nothing."""
    text = actual(
        {"article_id": "1", "relevance": 0.9}, {"article_id": "2", "relevance": 0.05}
    )
    assert metrics.score_invocation(text, expected_for("mixed-batch")) == 0.0


def test_an_extra_score_object_fails_the_invocation() -> None:
    text = actual(
        {"article_id": "eval-retrieval-latency", "relevance": 0.9, "fetch_full_text": True},
        {"article_id": "invented", "relevance": 0.4},
    )
    assert metrics.score_invocation(text, expected_for("clearly-relevant-technical")) == 0.0


def test_a_response_that_is_not_json_scores_zero_rather_than_raising() -> None:
    assert metrics.score_invocation("I'm sorry, I can't help with that.", expected_for(
        "clearly-irrelevant"
    )) == 0.0


def test_a_missing_relevance_value_scores_zero() -> None:
    text = actual({"article_id": "eval-office-move", "topics": ["culture"]})
    assert metrics.score_invocation(text, expected_for("clearly-irrelevant")) == 0.0


def test_the_metric_returns_an_adk_evaluation_result() -> None:
    """The shape `_CustomMetricEvaluator` expects back."""
    from google.adk.evaluation.eval_metrics import BaseCriterion, EvalMetric
    from google.adk.evaluation.evaluator import EvalStatus
    from google.genai import types as genai_types

    def invocation(text: str) -> object:
        from google.adk.evaluation.eval_case import Invocation

        return Invocation(
            user_content=genai_types.Content(
                role="user", parts=[genai_types.Part(text="previews")]
            ),
            final_response=genai_types.Content(
                role="model", parts=[genai_types.Part(text=text)]
            ),
        )

    metric = EvalMetric(
        metric_name=metrics.METRIC_NAME, criterion=BaseCriterion(threshold=0.8)
    )
    result = metrics.relevance_bucket_match(
        metric,
        [
            invocation(
                actual(
                    {
                        "article_id": "eval-retrieval-latency",
                        "relevance": 0.88,
                        "fetch_full_text": True,
                    }
                )
            )
        ],
        [invocation(expected_for("clearly-relevant-technical"))],
    )

    assert result.overall_score == 1.0
    assert result.overall_eval_status == EvalStatus.PASSED
    assert len(result.per_invocation_results) == 1


def test_a_below_threshold_overall_score_fails_the_metric() -> None:
    from google.adk.evaluation.eval_case import Invocation
    from google.adk.evaluation.eval_metrics import BaseCriterion, EvalMetric
    from google.adk.evaluation.evaluator import EvalStatus
    from google.genai import types as genai_types

    def invocation(text: str) -> Invocation:
        return Invocation(
            user_content=genai_types.Content(
                role="user", parts=[genai_types.Part(text="previews")]
            ),
            final_response=genai_types.Content(
                role="model", parts=[genai_types.Part(text=text)]
            ),
        )

    metric = EvalMetric(
        metric_name=metrics.METRIC_NAME, criterion=BaseCriterion(threshold=0.8)
    )
    result = metrics.relevance_bucket_match(
        metric,
        [
            invocation(
                actual(
                    {"article_id": "eval-retrieval-latency", "relevance": 0.9},
                    {"article_id": "eval-office-move", "relevance": 0.9},
                )
            )
        ],
        [invocation(expected_for("mixed-batch"))],
    )

    assert result.overall_score == 0.5
    assert result.overall_eval_status == EvalStatus.FAILED


def test_no_invocations_is_reported_as_not_evaluated() -> None:
    from google.adk.evaluation.eval_metrics import EvalMetric
    from google.adk.evaluation.evaluator import EvalStatus

    result = metrics.relevance_bucket_match(
        EvalMetric(metric_name=metrics.METRIC_NAME), [], []
    )
    assert result.overall_eval_status == EvalStatus.NOT_EVALUATED
