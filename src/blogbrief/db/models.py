"""SQLAlchemy 2.x declarative models for the BlogBrief application database
(`blogbrief.db`), covering every table in spec section 9.2.

IMPORTANT: These models describe BlogBrief's own database only. Per spec
section 3.4, `blogwatcher.db` is owned exclusively by the upstream
BlogWatcher tool and MUST NEVER be touched by these models or by Alembic
migrations. Any future code that reads `blogwatcher.db` belongs in
`blogbrief.blogwatcher` and MUST use read-only raw queries against that
external schema, never these ORM models.

Most of these tables are unused until later milestones (scoring, summaries,
reports), but the full schema is implemented now because Alembic migrations
need a complete target from the start.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    """Declarative base for all BlogBrief application tables."""


class Source(Base):
    __tablename__ = "sources"

    id: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_url: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    feed_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    scrape_selector: Mapped[str | None] = mapped_column(Text, nullable=True)
    user_agent: Mapped[str | None] = mapped_column(Text, nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False)
    config_hash: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    articles: Mapped[list[Article]] = relationship(back_populates="source")


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(Text, primary_key=True, default=_uuid)
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    trigger: Mapped[str] = mapped_column(Text, nullable=False)
    config_hash: Mapped[str] = mapped_column(Text, nullable=False)
    first_successful_run: Mapped[bool] = mapped_column(Boolean, nullable=False)
    candidate_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    selected_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    report_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    blogwatcher_stdout: Mapped[str | None] = mapped_column(Text, nullable=True)
    blogwatcher_stderr: Mapped[str | None] = mapped_column(Text, nullable=True)

    articles: Mapped[list[Article]] = relationship(back_populates="first_seen_run")


class Article(Base):
    __tablename__ = "articles"

    id: Mapped[str] = mapped_column(Text, primary_key=True, default=_uuid)
    source_id: Mapped[str] = mapped_column(Text, ForeignKey("sources.id"), nullable=False)
    blogwatcher_article_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    original_url: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_url: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    published_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    discovered_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    first_seen_run_id: Mapped[str] = mapped_column(Text, ForeignKey("runs.id"), nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    feed_excerpt: Mapped[str | None] = mapped_column(Text, nullable=True)
    feed_content: Mapped[str | None] = mapped_column(Text, nullable=True)
    feed_content_complete: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    extracted_content: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_hash: Mapped[str | None] = mapped_column(Text, nullable=True)
    fetch_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    source: Mapped[Source] = relationship(back_populates="articles")
    first_seen_run: Mapped[Run] = relationship(back_populates="articles")
    scores: Mapped[list[ArticleScore]] = relationship(back_populates="article")
    summary: Mapped[ArticleSummary | None] = relationship(back_populates="article")


class ArticleScore(Base):
    __tablename__ = "article_scores"
    __table_args__ = (
        UniqueConstraint(
            "article_id",
            "stage",
            "provider",
            "model",
            "prompt_version",
            name="uq_article_scores_identity",
        ),
    )

    id: Mapped[str] = mapped_column(Text, primary_key=True, default=_uuid)
    article_id: Mapped[str] = mapped_column(Text, ForeignKey("articles.id"), nullable=False)
    stage: Mapped[str] = mapped_column(Text, nullable=False)
    topics_json: Mapped[str] = mapped_column(Text, nullable=False)
    relevance: Mapped[float] = mapped_column(nullable=False)
    technical_depth: Mapped[float] = mapped_column(nullable=False)
    commentary_value: Mapped[float] = mapped_column(nullable=False)
    practical_value: Mapped[float] = mapped_column(nullable=False)
    novelty: Mapped[float] = mapped_column(nullable=False)
    final_score: Mapped[float] = mapped_column(nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    provider: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_version: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    article: Mapped[Article] = relationship(back_populates="scores")


class ArticleSummary(Base):
    __tablename__ = "article_summaries"

    article_id: Mapped[str] = mapped_column(
        Text, ForeignKey("articles.id"), primary_key=True
    )
    primary_topic: Mapped[str] = mapped_column(Text, nullable=False)
    key_takeaway: Mapped[str] = mapped_column(Text, nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    why_it_matters: Mapped[str] = mapped_column(Text, nullable=False)
    technical_details_json: Mapped[str] = mapped_column(Text, nullable=False)
    estimated_report_words: Mapped[int] = mapped_column(Integer, nullable=False)
    provider: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_version: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    article: Mapped[Article] = relationship(back_populates="summary")


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[str] = mapped_column(Text, primary_key=True, default=_uuid)
    report_date: Mapped[datetime] = mapped_column(Date, nullable=False)
    run_id: Mapped[str] = mapped_column(Text, ForeignKey("runs.id"), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    word_count: Mapped[int] = mapped_column(Integer, nullable=False)
    source_count: Mapped[int] = mapped_column(Integer, nullable=False)
    new_article_count: Mapped[int] = mapped_column(Integer, nullable=False)
    analyzed_article_count: Mapped[int] = mapped_column(Integer, nullable=False)
    selected_article_count: Mapped[int] = mapped_column(Integer, nullable=False)
    synthesis_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    items: Mapped[list[ReportItem]] = relationship(back_populates="report")


class ReportItem(Base):
    __tablename__ = "report_items"

    report_id: Mapped[str] = mapped_column(Text, ForeignKey("reports.id"), primary_key=True)
    article_id: Mapped[str] = mapped_column(Text, ForeignKey("articles.id"), primary_key=True)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    section: Mapped[str] = mapped_column(Text, nullable=False)
    allocated_words: Mapped[int] = mapped_column(Integer, nullable=False)

    report: Mapped[Report] = relationship(back_populates="items")


class LLMCall(Base):
    __tablename__ = "llm_calls"

    id: Mapped[str] = mapped_column(Text, primary_key=True, default=_uuid)
    run_id: Mapped[str] = mapped_column(Text, ForeignKey("runs.id"), nullable=False)
    operation: Mapped[str] = mapped_column(Text, nullable=False)
    provider: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_version: Mapped[str] = mapped_column(Text, nullable=False)
    article_count: Mapped[int] = mapped_column(Integer, nullable=False)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    error_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
