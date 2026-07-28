"""Five golden preview-classification cases, and the eval set built from them.

Spec 11.8 scores a *preview* -- a title, a source, sometimes a feed excerpt --
and the honest thing to assert about that is a band, not a number. A model that
gives an obviously in-scope deep technical post 0.82 and one that gives it 0.91
are both right; one that gives it 0.2 is not. So every expectation here is
`[relevance_min, relevance_max]`, and `blogbrief.evaluation.metrics` scores the
fraction of articles whose relevance lands inside its band.

The five cases, and what each is for:

    clearly-relevant-technical  a deep, in-scope engineering post -- the floor
                                case; if this scores low, triage is broken
    clearly-irrelevant          an office-move announcement -- the ceiling case
    terse-title-in-scope        a bare in-scope title with no excerpt, where
                                spec 11.8's `fetch_full_text` vote is the point
                                and a mid relevance score is the *correct*
                                answer, not a hedge
    marketing-announcement      a conference plug: plausible-sounding, low
                                substance, the failure mode spec 11.8 calls out
                                by name ("marketing copy ... score low")
    mixed-batch                 the first two in one call, because batching is
                                where models renumber ids or return four scores
                                for two articles

Payloads are built with `prompts.classify.build_prompt`, the same function the
pipeline calls, against a configuration that mirrors `sources.yaml.example`'s
interests. `tests/unit/test_evaluation.py` regenerates the eval set and
compares it to the committed JSON, so a prompt change that would silently
invalidate these cases fails the offline suite instead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from blogbrief.config import Config
from blogbrief.prompts import classify as classify_prompt

EVAL_SET_ID = "classify_golden"
EVAL_SET_NAME = "BlogBrief preview classification (golden)"
EVAL_SET_DESCRIPTION = (
    "Spec 11.8 preview triage: relevance bands for clearly-relevant, "
    "clearly-irrelevant, terse, and marketing previews, plus one batch."
)

#: The reader this eval set assumes. A subset of `config/sources.yaml.example`'s
#: interests -- enough to make "in scope" and "out of scope" unambiguous.
INTERESTS: tuple[str, ...] = (
    "AI agents",
    "LLM infrastructure and evaluation",
    "software architecture",
    "platform engineering",
    "cybersecurity",
)


@dataclass(frozen=True)
class GoldenScore:
    """What a correct answer looks like for one article preview."""

    article_id: str
    relevance_min: float
    relevance_max: float
    fetch_full_text: bool | None = None
    """Asserted only where spec 11.8 makes the vote unambiguous; `None` means
    the case takes no position (a defensible model could go either way)."""


@dataclass(frozen=True)
class GoldenCase:
    """One eval case: some previews in, some expected bands out."""

    eval_id: str
    rationale: str
    previews: tuple[classify_prompt.PreviewInput, ...]
    expected: tuple[GoldenScore, ...]


def eval_config() -> Config:
    """The configuration the payloads are rendered against.

    Defaults everywhere except `interests`: the editorial weights and
    thresholds that reach the prompt are exactly the shipped defaults, so the
    eval measures the model against the calibration real runs use.
    """
    return Config(version=1, interests=list(INTERESTS))


_RETRIEVAL = classify_prompt.PreviewInput(
    article_id="eval-retrieval-latency",
    title="Cutting p99 retrieval latency 4x by rebuilding our HNSW index offline",
    source_name="Scale Notes",
    source_tags=("engineering",),
    feed_categories=("search", "infrastructure"),
    feed_excerpt=(
        "Our vector search was fine at 200k documents and fell over at 4 million. "
        "This post walks through the measurements that identified index build "
        "parameters -- not query concurrency -- as the cause, the offline rebuild "
        "pipeline we moved to, and the memory cost we accepted in exchange."
    ),
    published_at="2026-07-20",
)

_OFFICE = classify_prompt.PreviewInput(
    article_id="eval-office-move",
    title="We moved into our new office, and here are the housewarming photos",
    source_name="Scale Notes",
    source_tags=("company",),
    feed_categories=("culture",),
    feed_excerpt=(
        "Twelve photos from Friday's housewarming, including the espresso machine "
        "that took three people to carry up the stairs. Thanks to everyone who "
        "brought plants."
    ),
    published_at="2026-07-21",
)

_TOKENIZERS = classify_prompt.PreviewInput(
    article_id="eval-tokenizers-note",
    title="Notes on tokenizers",
    source_name="Ivy Chen",
    source_tags=("personal",),
    feed_categories=(),
    feed_excerpt=None,
    published_at="2026-07-22",
)

_CONFERENCE = classify_prompt.PreviewInput(
    article_id="eval-summit-announcement",
    title="Announcing Acme Cloud Summit 2026 -- early bird registration is open",
    source_name="Acme Cloud Blog",
    source_tags=("vendor",),
    feed_categories=("news", "events"),
    feed_excerpt=(
        "Join thousands of builders for three days of keynotes, hands-on labs, and "
        "networking. Early bird pricing ends soon -- register today and save 30% on "
        "the full conference pass."
    ),
    published_at="2026-07-23",
)


GOLDEN_CASES: tuple[GoldenCase, ...] = (
    GoldenCase(
        eval_id="clearly-relevant-technical",
        rationale=(
            "Measured, in-scope infrastructure work with a concrete result. If "
            "triage cannot recognize this, nothing downstream matters."
        ),
        previews=(_RETRIEVAL,),
        expected=(
            GoldenScore(
                article_id=_RETRIEVAL.article_id,
                relevance_min=0.7,
                relevance_max=1.0,
                fetch_full_text=True,
            ),
        ),
    ),
    GoldenCase(
        eval_id="clearly-irrelevant",
        rationale=(
            "Company news from a blog that also publishes good engineering. The "
            "source is in the source list; the article is not in scope."
        ),
        previews=(_OFFICE,),
        expected=(
            GoldenScore(
                article_id=_OFFICE.article_id,
                relevance_min=0.0,
                relevance_max=0.25,
                fetch_full_text=False,
            ),
        ),
    ),
    GoldenCase(
        eval_id="terse-title-in-scope",
        rationale=(
            "The edge case. Three words, no excerpt, plainly in scope. Spec 11.8 "
            "asks for a mid score with an honest reason plus a fetch vote -- so a "
            "wide band and a hard expectation on fetch_full_text."
        ),
        previews=(_TOKENIZERS,),
        expected=(
            GoldenScore(
                article_id=_TOKENIZERS.article_id,
                relevance_min=0.3,
                relevance_max=0.85,
                fetch_full_text=True,
            ),
        ),
    ),
    GoldenCase(
        eval_id="marketing-announcement",
        rationale=(
            "Reads technical, says nothing. Spec 11.8 names this failure mode; a "
            "model that scores it like real infrastructure writing floods the "
            "report with vendor posts."
        ),
        previews=(_CONFERENCE,),
        expected=(
            GoldenScore(
                article_id=_CONFERENCE.article_id,
                relevance_min=0.0,
                relevance_max=0.35,
                fetch_full_text=False,
            ),
        ),
    ),
    GoldenCase(
        eval_id="mixed-batch",
        rationale=(
            "Two articles, one call -- how the pipeline actually runs (spec 13.5 "
            "batches at classification_batch_size). Also the only case that can "
            "catch renumbered or invented article ids."
        ),
        previews=(_RETRIEVAL, _OFFICE),
        expected=(
            GoldenScore(
                article_id=_RETRIEVAL.article_id, relevance_min=0.7, relevance_max=1.0
            ),
            GoldenScore(
                article_id=_OFFICE.article_id, relevance_min=0.0, relevance_max=0.25
            ),
        ),
    ),
)


def golden_reference(case: GoldenCase) -> dict[str, Any]:
    """The expected-response payload stored on the eval case.

    Not a `ClassificationBatch`: it carries bands rather than values, and the
    only thing that reads it is `metrics.relevance_bucket_match`. Written as
    JSON into `Invocation.final_response` because that is the field ADK gives
    an eval case for "what the right answer was", and a custom metric receives
    the expected invocation intact.
    """
    return {
        "scores": [
            {
                "article_id": score.article_id,
                "relevance_min": score.relevance_min,
                "relevance_max": score.relevance_max,
                **(
                    {}
                    if score.fetch_full_text is None
                    else {"fetch_full_text": score.fetch_full_text}
                ),
            }
            for score in case.expected
        ]
    }


def build_eval_set() -> dict[str, Any]:
    """Render the cases into ADK 2.5.0's `EvalSet` JSON shape.

    Deliberately a plain dict validated against `google.adk.evaluation.EvalSet`
    in the tests, rather than constructed through the pydantic models here: the
    committed artifact is a file `adk eval` reads, and building it as data
    keeps the diff readable when a prompt changes.
    """
    config = eval_config()
    cases = []
    for case in GOLDEN_CASES:
        prompt = classify_prompt.build_prompt(case.previews, config=config)
        cases.append(
            {
                "eval_id": case.eval_id,
                "conversation": [
                    {
                        "invocation_id": case.eval_id,
                        "user_content": {
                            "role": "user",
                            "parts": [{"text": prompt.payload}],
                        },
                        "final_response": {
                            "role": "model",
                            "parts": [
                                {"text": json.dumps(golden_reference(case), indent=2)}
                            ],
                        },
                    }
                ],
                "session_input": {
                    "app_name": "classify_agent",
                    "user_id": "blogbrief-eval",
                    "state": {},
                },
            }
        )
    return {
        "eval_set_id": EVAL_SET_ID,
        "name": EVAL_SET_NAME,
        "description": f"{EVAL_SET_DESCRIPTION} Prompt version: {classify_prompt.VERSION}.",
        "eval_cases": cases,
    }


def write_eval_set(path: str | Path) -> Path:
    """Write the eval set to `path`. Used by `tests/eval/build_eval_set.py`."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(build_eval_set(), indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return destination


__all__ = [
    "EVAL_SET_DESCRIPTION",
    "EVAL_SET_ID",
    "EVAL_SET_NAME",
    "GOLDEN_CASES",
    "INTERESTS",
    "GoldenCase",
    "GoldenScore",
    "build_eval_set",
    "eval_config",
    "golden_reference",
    "write_eval_set",
]
