"""The managed-eval launcher, tested without touching GCP (evals phase A).

`deployment/run_eval.py` is user-run only, and nothing here runs it. What is
testable is everything before the first API call: the request payloads it would
upload, and the object names it would upload them to. Both are ordinary Python,
and the payloads are the part worth guarding -- they are the only thing tying
the managed eval path back to the prompt the pipeline actually sends.

`run_eval` is importable because `pyproject.toml` puts `deployment` on the
pytest path (see `test_deployment.py`).
"""

from __future__ import annotations

import json

import pytest
import run_eval

from blogbrief.evaluation import golden_cases, metrics
from blogbrief.prompts import classify as classify_prompt


@pytest.fixture
def config():
    return golden_cases.eval_config()


def test_run_id_is_sortable_utc() -> None:
    """Two ids taken in order must sort in that order -- run objects rely on it."""
    import datetime as dt

    earlier = run_eval.run_id(dt.datetime(2026, 7, 29, 8, 0, 0, tzinfo=dt.UTC))
    later = run_eval.run_id(dt.datetime(2026, 7, 29, 8, 0, 1, tzinfo=dt.UTC))
    assert earlier == "20260729T080000Z"
    assert earlier < later


def test_object_prefix_tolerates_an_empty_state_prefix() -> None:
    """`BLOGBRIEF_STATE_PREFIX` is optional; the bucket root is a valid home.

    The empty case must not produce a leading or doubled slash, which GCS would
    accept as a real (and wrong) object name rather than rejecting.
    """
    assert run_eval.object_prefix("prod", "RUN") == "prod/evals/RUN"
    assert run_eval.object_prefix("", "RUN") == "evals/RUN"
    assert run_eval.object_prefix("/prod/", "RUN") == "prod/evals/RUN"


def test_results_uri_strips_a_gs_scheme_from_the_bucket() -> None:
    """The runbook exports the bucket bare, but `gs://` is the likelier typo."""
    assert (
        run_eval.results_uri("blogbrief-state", "prod", "RUN")
        == "gs://blogbrief-state/prod/evals/RUN/results"
    )
    assert run_eval.results_uri("gs://blogbrief-state", "", "RUN") == (
        "gs://blogbrief-state/evals/RUN/results"
    )


def test_request_blob_name_is_scoped_to_the_run_and_case() -> None:
    assert (
        run_eval.request_blob_name("prod", "RUN", "mixed-batch")
        == "prod/evals/RUN/requests/mixed-batch.json"
    )


def test_request_payload_uses_the_wire_field_names(config) -> None:
    """The service reads this JSON from GCS, so it must be camelCase.

    `golden_response` is the field name in Python and `goldenResponse` on the
    wire; dumping the SDK model with `by_alias=True` is what bridges them, and a
    hand-written dict would silently produce a payload the service ignores.
    """
    payload = run_eval.request_payload(golden_cases.GOLDEN_CASES[0], config=config)
    assert set(payload) == {"prompt", "goldenResponse"}
    assert "golden_response" not in payload
    assert payload["goldenResponse"]["candidate"] == run_eval.CANDIDATE


@pytest.mark.parametrize("case", golden_cases.GOLDEN_CASES, ids=lambda c: c.eval_id)
def test_request_prompt_matches_the_production_builder(case, config) -> None:
    """The anti-drift guarantee, mirroring what the ADK eval set already has.

    If someone edits `prompts.classify` without regenerating, this fails -- the
    managed eval cannot quietly start measuring a prompt the pipeline no longer
    sends.
    """
    payload = run_eval.request_payload(case, config=config)
    expected = classify_prompt.build_prompt(case.previews, config=config).payload
    assert payload["prompt"]["text"] == expected


@pytest.mark.parametrize("case", golden_cases.GOLDEN_CASES, ids=lambda c: c.eval_id)
def test_golden_response_is_the_same_document_the_adk_path_stores(case, config) -> None:
    """Both eval paths must carry an identical notion of "the right answer"."""
    payload = run_eval.request_payload(case, config=config)
    assert json.loads(payload["goldenResponse"]["text"]) == golden_cases.golden_reference(
        case
    )


@pytest.mark.parametrize("case", golden_cases.GOLDEN_CASES, ids=lambda c: c.eval_id)
def test_a_mid_band_answer_scores_perfectly_against_the_stored_reference(
    case, config
) -> None:
    """The stored reference is still a valid input to the *real* metric.

    Phase A's prebuilt metric will misread these bands (see `run_eval`'s module
    docstring). This test pins the thing that matters for phase B: the document
    uploaded to GCS is exactly what `relevance_bucket_match` consumes, so
    porting the metric server-side needs no change to the payloads.
    """
    payload = run_eval.request_payload(case, config=config)
    reference = json.loads(payload["goldenResponse"]["text"])
    perfect = {
        "scores": [
            {
                "article_id": score["article_id"],
                "relevance": (score["relevance_min"] + score["relevance_max"]) / 2,
                **(
                    {"fetch_full_text": score["fetch_full_text"]}
                    if "fetch_full_text" in score
                    else {}
                ),
            }
            for score in reference["scores"]
        ]
    }
    assert metrics.score_invocation(json.dumps(perfect), json.dumps(reference)) == 1.0
