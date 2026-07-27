"""Shared fixtures for the Milestone 5 (LLM stage) tests.

Everything here is offline by construction: the only model any of these tests
ever sees is a `blogbrief.llm.FakeLlm`, and the only database is the migrated
scratch one `tests.conftest.application_engine` builds under `tmp_path`.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.repositories import upsert_sources
from blogbrief.ingestion.runs import effective_config_hash, start_run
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
    "make_llm_config",
    "seed_run",
]
