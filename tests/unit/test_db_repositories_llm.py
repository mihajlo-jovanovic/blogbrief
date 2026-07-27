"""Unit tests for M5's repository writers (spec 9.2's `article_scores`,
`article_summaries`, and `llm_calls`)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.db.models import ArticleScore as ArticleScoreRow
from blogbrief.db.models import LLMCall as LLMCallRow
from blogbrief.db.repositories import (
    record_llm_call,
    upsert_article_score,
    upsert_article_summary,
)
from blogbrief.schemas import ArticleScore, ArticleSummary
from tests.llm_helpers import NAIVE_NOW, add_articles, make_llm_config, seed_run

MODEL = "gemini-2.5-pro"
PROVIDER = constants.LLM_PROVIDER_GOOGLE


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return make_llm_config(tmp_path)


@pytest.fixture
def run_id(session_factory: Callable[[], Session], config: Config) -> str:
    return seed_run(session_factory, config)


@pytest.fixture
def article_id(session_factory: Callable[[], Session], run_id: str) -> str:
    return add_articles(session_factory, run_id, {"slug": "one"})[0]


def a_score(article_id: str, **overrides: object) -> ArticleScore:
    data: dict[str, object] = {
        "article_id": article_id,
        "topics": ["rag"],
        "relevance": 0.8,
        "technical_depth": 0.6,
        "commentary_value": 0.4,
        "practical_value": 0.5,
        "novelty": 0.2,
        "reason": "on topic",
    }
    data.update(overrides)
    return ArticleScore.model_validate(data)


def a_summary(article_id: str, **overrides: object) -> ArticleSummary:
    data: dict[str, object] = {
        "article_id": article_id,
        "primary_topic": "rag",
        "key_takeaway": "k",
        "summary": "s",
        "why_it_matters": "w",
        "technical_details": ["d1", "d2"],
        "estimated_report_words": 90,
    }
    data.update(overrides)
    return ArticleSummary.model_validate(data)


# ---------------------------------------------------------------------------
# article_scores
# ---------------------------------------------------------------------------


def test_a_score_row_stores_the_dimensions_and_the_supplied_final_score(
    session_factory, article_id
) -> None:
    with session_factory() as session:
        row = upsert_article_score(
            session,
            a_score(article_id),
            stage=constants.SCORE_STAGE_PREVIEW,
            final_score=0.6125,
            provider=PROVIDER,
            model=MODEL,
            prompt_version="preview-classifier-v1",
            now=NAIVE_NOW,
        )
        session.commit()

        assert row.relevance == 0.8
        assert row.final_score == 0.6125
        assert json.loads(row.topics_json) == ["rag"]
        assert row.created_at == NAIVE_NOW


def test_the_same_identity_updates_in_place(session_factory, article_id) -> None:
    """`uq_article_scores_identity` is the natural key; a resumed run must not
    accumulate rows."""
    with session_factory() as session:
        for relevance in (0.5, 0.9):
            upsert_article_score(
                session,
                a_score(article_id, relevance=relevance),
                stage=constants.SCORE_STAGE_PREVIEW,
                final_score=relevance,
                provider=PROVIDER,
                model=MODEL,
                prompt_version="preview-classifier-v1",
                now=NAIVE_NOW,
            )
        session.commit()
        rows = list(session.scalars(select(ArticleScoreRow)).all())

    assert len(rows) == 1
    assert rows[0].relevance == 0.9


@pytest.mark.parametrize(
    "different",
    [
        {"stage": constants.SCORE_STAGE_FULL_CONTENT},
        {"provider": "openai"},
        {"model": "gemini-2.5-flash"},
        {"prompt_version": "preview-classifier-v2"},
    ],
)
def test_any_difference_in_the_identity_inserts_a_new_row(
    session_factory, article_id, different: dict
) -> None:
    """Spec 13.4's point: scores from two prompt revisions stay comparable."""
    base = {
        "stage": constants.SCORE_STAGE_PREVIEW,
        "provider": PROVIDER,
        "model": MODEL,
        "prompt_version": "preview-classifier-v1",
    }
    with session_factory() as session:
        upsert_article_score(
            session, a_score(article_id), final_score=0.5, now=NAIVE_NOW, **base
        )
        upsert_article_score(
            session,
            a_score(article_id),
            final_score=0.5,
            now=NAIVE_NOW,
            **{**base, **different},
        )
        session.commit()
        rows = list(session.scalars(select(ArticleScoreRow)).all())
    assert len(rows) == 2


def test_a_score_for_a_nonexistent_article_violates_the_foreign_key(
    session_factory,
) -> None:
    with pytest.raises(IntegrityError), session_factory() as session:
        upsert_article_score(
            session,
            a_score("no-such-article"),
            stage=constants.SCORE_STAGE_PREVIEW,
            final_score=0.5,
            provider=PROVIDER,
            model=MODEL,
            prompt_version="v1",
            now=NAIVE_NOW,
        )


# ---------------------------------------------------------------------------
# article_summaries
# ---------------------------------------------------------------------------


def test_a_summary_row_stores_every_spec_field(session_factory, article_id) -> None:
    with session_factory() as session:
        row = upsert_article_summary(
            session,
            a_summary(article_id),
            provider=PROVIDER,
            model=MODEL,
            prompt_version="article-summary-v1",
            now=NAIVE_NOW,
        )
        session.commit()

    assert row.primary_topic == "rag"
    assert json.loads(row.technical_details_json) == ["d1", "d2"]
    assert row.estimated_report_words == 90
    assert row.created_at == row.updated_at == NAIVE_NOW


def test_a_second_summary_replaces_the_first_and_keeps_created_at(
    session_factory, article_id
) -> None:
    """The table is keyed by `article_id` alone: exactly one summary per
    article, because the report renders exactly one."""
    later = NAIVE_NOW.replace(hour=23)
    with session_factory() as session:
        upsert_article_summary(
            session,
            a_summary(article_id, primary_topic="first"),
            provider=PROVIDER,
            model=MODEL,
            prompt_version="article-summary-v1",
            now=NAIVE_NOW,
        )
        row = upsert_article_summary(
            session,
            a_summary(article_id, primary_topic="second"),
            provider=PROVIDER,
            model=MODEL,
            prompt_version="article-summary-v2",
            now=later,
        )
        session.commit()

    assert row.primary_topic == "second"
    assert row.prompt_version == "article-summary-v2"
    assert row.created_at == NAIVE_NOW
    assert row.updated_at == later


def test_an_empty_technical_details_list_round_trips(session_factory, article_id) -> None:
    with session_factory() as session:
        row = upsert_article_summary(
            session,
            a_summary(article_id, technical_details=[]),
            provider=PROVIDER,
            model=MODEL,
            prompt_version="v1",
            now=NAIVE_NOW,
        )
        session.commit()
    assert json.loads(row.technical_details_json) == []


# ---------------------------------------------------------------------------
# llm_calls (spec 9.2, plan §5)
# ---------------------------------------------------------------------------


def test_a_call_row_stores_latency_tokens_model_and_prompt_version(
    session_factory, run_id
) -> None:
    with session_factory() as session:
        row = record_llm_call(
            session,
            run_id=run_id,
            operation=constants.LLM_OPERATION_SUMMARY,
            provider=PROVIDER,
            model=MODEL,
            prompt_version="article-summary-v1",
            article_count=1,
            latency_ms=1234,
            status=constants.LLM_CALL_STATUS_SUCCEEDED,
            input_tokens=1899,
            output_tokens=474,
            now=NAIVE_NOW,
        )
        session.commit()

    assert row.latency_ms == 1234
    assert row.input_tokens == 1899
    assert row.output_tokens == 474
    assert row.error_code is None


def test_every_call_appends_a_row(session_factory, run_id) -> None:
    """`llm_calls` is an append-only log, one row per call (spec 9.2)."""
    with session_factory() as session:
        for _ in range(3):
            record_llm_call(
                session,
                run_id=run_id,
                operation=constants.LLM_OPERATION_CLASSIFICATION,
                provider=PROVIDER,
                model=MODEL,
                prompt_version="v1",
                article_count=10,
                latency_ms=10,
                status=constants.LLM_CALL_STATUS_SUCCEEDED,
                now=NAIVE_NOW,
            )
        session.commit()
        assert len(list(session.scalars(select(LLMCallRow)).all())) == 3


def test_a_failed_call_stores_its_error_code_and_null_tokens(session_factory, run_id) -> None:
    with session_factory() as session:
        row = record_llm_call(
            session,
            run_id=run_id,
            operation=constants.LLM_OPERATION_SYNTHESIS,
            provider=PROVIDER,
            model=MODEL,
            prompt_version="daily-synthesis-v1",
            article_count=7,
            latency_ms=42,
            status=constants.LLM_CALL_STATUS_FAILED,
            error_code="LLM_RATE_LIMITED",
            now=NAIVE_NOW,
        )
        session.commit()

    assert row.status == constants.LLM_CALL_STATUS_FAILED
    assert row.error_code == "LLM_RATE_LIMITED"
    assert row.input_tokens is None


def test_the_table_has_no_column_that_could_hold_a_prompt() -> None:
    """Spec 9.2: "Do not store API keys, authorization headers, or complete raw
    prompts in this table"."""
    columns = set(LLMCallRow.__table__.columns.keys())
    assert not columns & {"prompt", "payload", "request", "system_instruction", "response"}
