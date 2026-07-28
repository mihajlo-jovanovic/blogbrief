"""Shared fixtures for the Milestone 5 (LLM stage) tests.

Everything here is offline by construction: the only model any of these tests
ever sees is a `blogbrief.llm.FakeLlm`, and the only database is the migrated
scratch one `tests.conftest.application_engine` builds under `tmp_path`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import Report as ReportRow
from blogbrief.db.models import ReportItem as ReportItemRow
from blogbrief.db.repositories import (
    upsert_article_score,
    upsert_article_summary,
    upsert_sources,
)
from blogbrief.ingestion.runs import effective_config_hash, start_run
from blogbrief.schemas import ArticleScore, ArticleSummary
from blogbrief.scoring.formula import ScoreDimensions, compute_final_score
from tests.conftest import make_config

NOW = datetime(2026, 7, 26, 9, 0, tzinfo=UTC)
NAIVE_NOW = NOW.replace(tzinfo=None)

BODY = (
    "Retrieval-augmented generation stands or falls on chunking. "
    "We measured three strategies against a 40k-document corpus and found that "
    "sentence-window retrieval beat fixed-size splitting by eleven points of "
    "recall at the same token budget. The tradeoff is index size: the window "
    "index was 2.3x larger. "
) * 12


def make_llm_config(tmp_path: Path, **overrides: Any) -> Config:
    """A config with interests, one tagged source, and Gemini-shaped models."""
    data: dict[str, Any] = {
        "interests": ["retrieval-augmented generation", "databases"],
        "sources": [
            {
                "id": "example",
                "name": "Example Engineering",
                "url": "https://blog.example.test/",
                "tags": ["backend", "ml"],
            }
        ],
        "llm": {
            "provider": constants.LLM_PROVIDER_GOOGLE,
            "classification_model": "gemini-2.5-pro",
            "summarization_model": "gemini-2.5-pro",
            "synthesis_model": "gemini-2.5-pro",
            "classification_batch_size": 2,
        },
        "processing": {
            "summarization_concurrency": 2,
            "retry_count": 0,
            "retry_backoff_seconds": 0,
        },
    }
    data.update(overrides)
    return make_config(tmp_path, **data)


def seed_run(session_factory: Callable[[], Session], config: Config) -> str:
    """Upsert the configured sources and open a `running` run. Returns its id."""
    with session_factory() as session:
        upsert_sources(session, config, now=NAIVE_NOW)
        run = start_run(session, config_hash=effective_config_hash(config), now=NOW)
        session.commit()
        return run.id


def add_articles(
    session_factory: Callable[[], Session],
    run_id: str,
    *specs: dict[str, Any],
) -> list[str]:
    """Insert articles and return their ids, in the order given."""
    ids: list[str] = []
    with session_factory() as session:
        for index, spec in enumerate(specs):
            slug = spec.get("slug", f"post-{index}")
            url = spec.get("url", f"https://blog.example.test/{slug}")
            row = ArticleRow(
                source_id=spec.get("source_id", "example"),
                title=spec.get("title", f"Article {index}"),
                original_url=url,
                canonical_url=url,
                published_at=spec.get("published_at"),
                discovered_at=NAIVE_NOW - timedelta(minutes=index),
                first_seen_run_id=run_id,
                status=spec.get("status", constants.ARTICLE_STATE_DISCOVERED),
                feed_excerpt=spec.get("feed_excerpt"),
                feed_content=spec.get("feed_content"),
                feed_content_complete=spec.get("feed_content_complete"),
                extracted_content=spec.get("extracted_content"),
                content_hash=spec.get("content_hash"),
                fetch_attempts=spec.get("fetch_attempts", 0),
                last_error_code=spec.get("last_error_code"),
                created_at=NAIVE_NOW,
                updated_at=NAIVE_NOW,
            )
            session.add(row)
            session.flush()
            ids.append(row.id)
        session.commit()
    return ids


def summarize_article(
    session_factory: Callable[[], Session],
    article_id: str,
    *,
    config: Config,
    relevance: float = 0.9,
    technical_depth: float = 0.9,
    commentary_value: float = 0.5,
    practical_value: float = 0.9,
    novelty: float = 0.9,
    primary_topic: str = "retrieval",
    estimated_report_words: int = 100,
    status: str = constants.ARTICLE_STATE_SUMMARIZED,
    summary: str | None = None,
    key_takeaway: str | None = None,
    why_it_matters: str | None = None,
    technical_details: Sequence[str] | None = None,
) -> float:
    """Give an article the score + summary rows the selector reads.

    The M6 selection tests need *controlled* dimension values -- caps and
    thresholds are what they are about -- so they write the rows directly
    instead of routing through `FakeLlm`, whose scores are deterministic but
    arbitrary. Returns the `final_score` the formula produced, which is also
    what the selector recomputes.
    """
    score = ArticleScore(
        article_id=article_id,
        topics=[primary_topic],
        relevance=relevance,
        technical_depth=technical_depth,
        commentary_value=commentary_value,
        practical_value=practical_value,
        novelty=novelty,
        reason="seeded by the test helper",
    )
    final_score = compute_final_score(
        ScoreDimensions.from_score(score), config.editorial
    )
    with session_factory() as session:
        upsert_article_score(
            session,
            score,
            stage=constants.SCORE_STAGE_FULL_CONTENT,
            final_score=final_score,
            provider=config.llm.provider,
            model="fake/blogbrief-test-model",
            prompt_version="test-v1",
            now=NAIVE_NOW,
        )
        upsert_article_summary(
            session,
            # Shaped like `article-summary-v2` output: `summary` is one framing
            # sentence, `technical_details` are bullet-length, and
            # `why_it_matters` is the clause that renders as the last bullet.
            ArticleSummary(
                article_id=article_id,
                primary_topic=primary_topic,
                key_takeaway=key_takeaway or f"Takeaway for {article_id}.",
                summary=summary or f"A deterministic one-sentence summary of {article_id}.",
                why_it_matters=(
                    why_it_matters or "It changes how a practitioner would proceed"
                ),
                technical_details=list(
                    technical_details
                    if technical_details is not None
                    else [f"detail for {article_id}", f"tradeoff for {article_id}"]
                ),
                estimated_report_words=estimated_report_words,
            ),
            provider=config.llm.provider,
            model="fake/blogbrief-test-model",
            prompt_version="test-v1",
            now=NAIVE_NOW,
        )
        row = session.get(ArticleRow, article_id)
        assert row is not None
        row.status = status
        session.commit()
    return final_score


def record_report(
    session_factory: Callable[[], Session],
    run_id: str,
    article_ids: Sequence[str],
    *,
    report_date: date,
) -> str:
    """Seed the `reports` + `report_items` rows a past report would have left.

    Cross-run dedup keys off *membership*, not `articles.status`, so a test
    about "already reported" has to write the membership rows too -- flipping
    the status alone now describes an orphan, which is a different case. Does
    not touch `articles.status`; `summarize_article(status=...)` does that.
    """
    with session_factory() as session:
        report = ReportRow(
            report_date=report_date,
            run_id=run_id,
            file_path=f"reports/{report_date.isoformat()}.md",
            word_count=500,
            source_count=1,
            new_article_count=len(article_ids),
            analyzed_article_count=len(article_ids),
            selected_article_count=len(article_ids),
            synthesis_json="{}",
            created_at=NAIVE_NOW,
        )
        session.add(report)
        session.flush()
        for rank, article_id in enumerate(article_ids, start=1):
            session.add(
                ReportItemRow(
                    report_id=report.id,
                    article_id=article_id,
                    rank=rank,
                    section="Top reads",
                    allocated_words=100,
                )
            )
        session.commit()
        return report.id


def fetched_articles(count: int, **overrides: Any) -> list[dict[str, Any]]:
    """`count` article specs already in `fetched` state with a real-ish body."""
    return [
        {
            "slug": f"fetched-{index}",
            "title": f"Chunking strategy {index}",
            "status": constants.ARTICLE_STATE_FETCHED,
            "extracted_content": BODY,
            "content_hash": f"hash-{index}",
            **overrides,
        }
        for index in range(count)
    ]


__all__ = [
    "BODY",
    "NAIVE_NOW",
    "NOW",
    "add_articles",
    "fetched_articles",
    "make_llm_config",
    "record_report",
    "seed_run",
    "summarize_article",
]
