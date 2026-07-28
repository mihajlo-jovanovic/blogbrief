"""Unit tests for the LLM wire schemas (spec 11.8, 11.11, 11.14; plan §3 rule 2)."""

from __future__ import annotations

import pytest
from google.genai import _transformers as genai_transformers
from pydantic import BaseModel, ValidationError

from blogbrief import constants
from blogbrief.schemas import (
    ArticleScore,
    ArticleSummary,
    BriefSection,
    ClassificationBatch,
    DailyBrief,
    ScoredArticleSummary,
)

WRAPPERS = [ClassificationBatch, ScoredArticleSummary, DailyBrief]


def a_score(**overrides: object) -> ArticleScore:
    data: dict[str, object] = {
        "article_id": "a1",
        "topics": ["databases"],
        "relevance": 0.8,
        "technical_depth": 0.7,
        "commentary_value": 0.2,
        "practical_value": 0.6,
        "novelty": 0.4,
        "reason": "on topic",
    }
    data.update(overrides)
    return ArticleScore.model_validate(data)


# ---------------------------------------------------------------------------
# Plan §1: the model never supplies final_score
# ---------------------------------------------------------------------------


def test_no_schema_has_a_final_score_field() -> None:
    """Plan §1: "application code computes `final_score`". Asking the model for
    it would let the daily brief drift between runs."""
    for schema in (ArticleScore, ArticleSummary, ScoredArticleSummary, DailyBrief):
        assert "final_score" not in schema.model_fields


def test_every_wrapper_is_a_model_not_a_bare_list() -> None:
    """Plan §3 rule 2: `output_schema` must be a Pydantic model."""
    for wrapper in WRAPPERS:
        assert issubclass(wrapper, BaseModel)


def test_every_wrapper_converts_to_a_genai_response_schema() -> None:
    """The schemas are only useful if google-genai can turn them into a
    `response_schema`; nested models and defaults are the risky parts."""
    for wrapper in WRAPPERS:
        schema = genai_transformers.t_schema(None, wrapper)
        assert schema is not None
        assert schema.properties


# ---------------------------------------------------------------------------
# Spec 11.12: dimensions are clamped, not rejected
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(1.05, 1.0), (-0.2, 0.0), (0.5, 0.5), (1, 1.0), (0, 0.0), ("0.75", 0.75)],
)
def test_out_of_range_dimensions_are_clamped(raw: object, expected: float) -> None:
    """Spec 11.12: "All inputs MUST be clamped to `[0,1]`". A model that returns
    1.05 has still done useful work; rejecting the batch would not be."""
    assert a_score(relevance=raw).relevance == expected


def test_a_non_numeric_dimension_is_still_a_validation_error() -> None:
    """Clamping must not swallow genuinely broken output."""
    with pytest.raises(ValidationError):
        a_score(relevance="not a number")


def test_fetch_full_text_defaults_to_false() -> None:
    """The full-content stage reuses `ArticleScore` and does not ask for it."""
    assert a_score().fetch_full_text is False


# ---------------------------------------------------------------------------
# Spec 11.8 / 11.11 / 11.14 field sets
# ---------------------------------------------------------------------------


def test_classification_batch_carries_one_score_per_article() -> None:
    batch = ClassificationBatch.model_validate(
        {"scores": [a_score(article_id="a").model_dump(), a_score(article_id="b").model_dump()]}
    )
    assert [score.article_id for score in batch.scores] == ["a", "b"]


def test_article_summary_matches_the_spec_field_set() -> None:
    """Spec 11.11's declared `ArticleSummary`."""
    assert set(ArticleSummary.model_fields) == {
        "article_id",
        "primary_topic",
        "key_takeaway",
        "summary",
        "why_it_matters",
        "technical_details",
        "estimated_report_words",
    }


def test_technical_details_may_be_empty_for_commentary() -> None:
    """Spec 11.11: "Keep `technical_details` empty when the article is
    primarily commentary"."""
    summary = ArticleSummary.model_validate(
        {
            "article_id": "a1",
            "primary_topic": "culture",
            "key_takeaway": "k",
            "summary": "s",
            "why_it_matters": "w",
            "estimated_report_words": 60,
        }
    )
    assert summary.technical_details == []


def test_too_many_bullets_are_trimmed_rather_than_rejected() -> None:
    """Same reasoning as `_clamp_unit`: a hard cap would throw away a whole
    article, and its whole LLM call, because the model was enthusiastic."""
    summary = ArticleSummary.model_validate(
        {
            "article_id": "a1",
            "primary_topic": "databases",
            "key_takeaway": "k",
            "summary": "s",
            "why_it_matters": "w",
            "technical_details": [f"fact {index}" for index in range(9)],
            "estimated_report_words": 90,
        }
    )
    assert summary.technical_details == ["fact 0", "fact 1", "fact 2"]
    assert len(summary.technical_details) == constants.MAX_TECHNICAL_DETAIL_BULLETS


def test_blank_and_multiline_bullets_are_normalized() -> None:
    """Each bullet renders on one Markdown line, so it has to be one line."""
    summary = ArticleSummary.model_validate(
        {
            "article_id": "a1",
            "primary_topic": "databases",
            "key_takeaway": "k",
            "summary": "s",
            "why_it_matters": "w",
            "technical_details": ["   ", "p50 improved\n  40%", ""],
            "estimated_report_words": 90,
        }
    )
    assert summary.technical_details == ["p50 improved 40%"]


def test_daily_brief_matches_the_spec_field_set() -> None:
    """Spec 11.14's declared `DailyBrief` / `BriefSection`."""
    assert set(DailyBrief.model_fields) == {
        "headline",
        "key_themes",
        "sections",
        "worth_noting_article_ids",
    }
    assert set(BriefSection.model_fields) == {"title", "overview", "article_ids"}


def test_all_article_ids_flattens_sections_then_worth_noting() -> None:
    brief = DailyBrief(
        headline="h",
        key_themes="k",
        sections=[
            BriefSection(title="t1", overview="o", article_ids=["a", "b"]),
            BriefSection(title="t2", overview="o", article_ids=["c"]),
        ],
        worth_noting_article_ids=["d"],
    )
    assert brief.all_article_ids() == ["a", "b", "c", "d"]


def test_an_extra_key_from_the_model_is_ignored_not_fatal() -> None:
    """A volunteered field should not fail a batch that is otherwise fine."""
    score = ArticleScore.model_validate({**a_score().model_dump(), "confidence": 0.9})
    assert not hasattr(score, "confidence")
