"""Repositories over the BlogBrief application database (spec section 9).

`sources` arrived with Milestone 2 (spec 11.2/14.2); `article_scores`,
`article_summaries`, and `llm_calls` with Milestone 5's LLM stages. The
remaining tables get repositories alongside the pipeline stages that write
them.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.blogwatcher.sync import source_config_hash
from blogbrief.config import Config
from blogbrief.content.canonical_url import canonicalize_url
from blogbrief.db.models import ArticleScore as ArticleScoreRow
from blogbrief.db.models import ArticleSummary as ArticleSummaryRow
from blogbrief.db.models import LLMCall as LLMCallRow
from blogbrief.db.models import Source as SourceRow
from blogbrief.logging_config import get_logger
from blogbrief.schemas import ArticleScore, ArticleSummary

_logger = get_logger("db.repositories")


@dataclass(frozen=True)
class SourceUpsertResult:
    """Counts from one `upsert_sources` call."""

    inserted: int = 0
    updated: int = 0
    retired: int = 0


def upsert_sources(session: Session, config: Config, *, now: datetime | None = None) -> (
    SourceUpsertResult
):
    """Upsert every configured source into `sources` (spec 11.2).

    All configured sources are stored, disabled ones included, so the table
    is a faithful record of the configuration rather than only of what
    BlogWatcher currently tracks.

    Sources that have disappeared from YAML entirely are marked
    `enabled = false` rather than deleted: `articles.source_id` references
    them, and spec 8.4 relies on BlogBrief's own article history surviving
    BlogWatcher-side removals.
    """
    timestamp = now or datetime.now(UTC).replace(tzinfo=None)
    allowed_schemes = config.network.allowed_schemes

    existing_by_id = {row.id: row for row in session.scalars(select(SourceRow)).all()}
    existing_by_canonical = {row.canonical_url: row for row in existing_by_id.values()}

    inserted = 0
    updated = 0
    configured_ids: set[str] = set()

    for source in config.sources:
        canonical = canonicalize_url(source.url, allowed_schemes=allowed_schemes)
        config_hash = source_config_hash(source, canonical)

        row = existing_by_id.get(source.id)
        if row is None:
            # A row may already hold this canonical URL under a different ID
            # if the YAML `id` was edited. `sources.id` is the target of
            # `articles.source_id`, so the stored ID is kept and only the
            # mutable fields are refreshed; the rename is logged rather than
            # applied.
            row = existing_by_canonical.get(canonical)
            if row is not None and row.id != source.id:
                _logger.warning(
                    "source id changed in configuration (%r -> %r) for %s; keeping the stored "
                    "id to preserve existing article references",
                    row.id,
                    source.id,
                    canonical,
                )

        if row is None:
            session.add(
                SourceRow(
                    id=source.id,
                    name=source.name,
                    url=source.url,
                    canonical_url=canonical,
                    feed_url=source.feed_url,
                    scrape_selector=source.scrape_selector,
                    user_agent=source.user_agent,
                    enabled=source.enabled,
                    config_hash=config_hash,
                    created_at=timestamp,
                    updated_at=timestamp,
                )
            )
            inserted += 1
            configured_ids.add(source.id)
            continue

        configured_ids.add(row.id)
        if row.config_hash == config_hash and row.url == source.url:
            continue

        row.name = source.name
        row.url = source.url
        row.canonical_url = canonical
        row.feed_url = source.feed_url
        row.scrape_selector = source.scrape_selector
        row.user_agent = source.user_agent
        row.enabled = source.enabled
        row.config_hash = config_hash
        row.updated_at = timestamp
        updated += 1

    retired = 0
    for row in existing_by_id.values():
        if row.id in configured_ids or not row.enabled:
            continue
        row.enabled = False
        row.updated_at = timestamp
        retired += 1

    session.flush()
    return SourceUpsertResult(inserted=inserted, updated=updated, retired=retired)


# ---------------------------------------------------------------------------
# LLM stage outputs (spec 9.2, 11.8, 11.11) -- Milestone 5.
#
# All three writers are idempotent, because spec 15.4 lets an interrupted run
# resume and re-score work it had already done. `article_scores` has a natural
# key -- `uq_article_scores_identity` on
# `(article_id, stage, provider, model, prompt_version)` -- and re-running the
# *same* prompt version updates that row in place, while a bumped prompt
# version (spec 13.4) inserts a new one alongside it. That is the whole point
# of putting `prompt_version` in the constraint.
# ---------------------------------------------------------------------------


def upsert_article_score(
    session: Session,
    score: ArticleScore,
    *,
    stage: str,
    final_score: float,
    provider: str,
    model: str,
    prompt_version: str,
    now: datetime | None = None,
) -> ArticleScoreRow:
    """Store one LLM-supplied score plus the application's `final_score`.

    `final_score` is a parameter rather than something computed here: spec
    11.12 makes it application logic (`scoring.formula.compute_final_score`),
    and a repository that silently recomputed it would give the column two
    sources of truth.
    """
    timestamp = _naive(now)
    row = session.scalars(
        select(ArticleScoreRow).where(
            ArticleScoreRow.article_id == score.article_id,
            ArticleScoreRow.stage == stage,
            ArticleScoreRow.provider == provider,
            ArticleScoreRow.model == model,
            ArticleScoreRow.prompt_version == prompt_version,
        )
    ).first()

    if row is None:
        row = ArticleScoreRow(
            article_id=score.article_id,
            stage=stage,
            provider=provider,
            model=model,
            prompt_version=prompt_version,
            created_at=timestamp,
        )
        session.add(row)

    row.topics_json = json.dumps(list(score.topics))
    row.relevance = score.relevance
    row.technical_depth = score.technical_depth
    row.commentary_value = score.commentary_value
    row.practical_value = score.practical_value
    row.novelty = score.novelty
    row.final_score = final_score
    row.reason = score.reason
    session.flush()
    return row


def upsert_article_summary(
    session: Session,
    summary: ArticleSummary,
    *,
    provider: str,
    model: str,
    prompt_version: str,
    now: datetime | None = None,
) -> ArticleSummaryRow:
    """Store one article's summary (spec 9.2's `article_summaries`).

    The table is keyed by `article_id` alone, so unlike `article_scores` a new
    prompt version *replaces* the stored summary rather than accumulating
    alongside it. That is the spec's schema, and it is the right one: the
    report renders exactly one summary per article.
    """
    timestamp = _naive(now)
    row = session.get(ArticleSummaryRow, summary.article_id)
    if row is None:
        row = ArticleSummaryRow(article_id=summary.article_id, created_at=timestamp)
        session.add(row)

    row.primary_topic = summary.primary_topic
    row.key_takeaway = summary.key_takeaway
    row.summary = summary.summary
    row.why_it_matters = summary.why_it_matters
    row.technical_details_json = json.dumps(list(summary.technical_details))
    row.estimated_report_words = summary.estimated_report_words
    row.provider = provider
    row.model = model
    row.prompt_version = prompt_version
    row.updated_at = timestamp
    session.flush()
    return row


def best_full_content_scores(
    session: Session, article_ids: Sequence[str]
) -> dict[str, ArticleScoreRow]:
    """The one full-content score per article that later stages should use.

    `uq_article_scores_identity` includes `prompt_version`, so an article
    re-scored under a bumped prompt (spec 13.4) has more than one row. The
    newest is the one that matters; ties fall back to the highest score, so the
    choice is deterministic and both the synthesis input (spec 11.14) and the
    selector (spec 11.13) see the same number.
    """
    if not article_ids:
        return {}

    rows = session.scalars(
        select(ArticleScoreRow).where(
            ArticleScoreRow.article_id.in_(set(article_ids)),
            ArticleScoreRow.stage == constants.SCORE_STAGE_FULL_CONTENT,
        )
    ).all()

    best: dict[str, ArticleScoreRow] = {}
    for row in sorted(rows, key=lambda r: (r.created_at, r.final_score)):
        best[row.article_id] = row
    return best


def record_llm_call(
    session: Session,
    *,
    run_id: str,
    operation: str,
    provider: str,
    model: str,
    prompt_version: str,
    article_count: int,
    latency_ms: int,
    status: str,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    error_code: str | None = None,
    now: datetime | None = None,
) -> LLMCallRow:
    """Append one `llm_calls` telemetry row (spec 9.2, plan §5).

    One row per call, succeeded or failed. Spec 9.2: "Do not store API keys,
    authorization headers, or complete raw prompts in this table" -- which is
    why the signature has no prompt parameter at all rather than a redacted
    one.
    """
    row = LLMCallRow(
        run_id=run_id,
        operation=operation,
        provider=provider,
        model=model,
        prompt_version=prompt_version,
        article_count=article_count,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        status=status,
        error_code=error_code,
        created_at=_naive(now),
    )
    session.add(row)
    session.flush()
    return row


def _naive(now: datetime | None) -> datetime:
    """Naive UTC, matching every other writer in this module (spec 9.1)."""
    value = now or datetime.now(UTC)
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value
