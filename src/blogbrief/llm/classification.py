"""Preliminary classification (spec 11.8) -- the database-aware orchestrator.

The whole of spec 11.8 lives here, so it can be exercised with a `FakeLlm` and
a scratch database and no ADK `Runner` at all. `sub_agents/classify.py` is a
thin wrapper over `classify_previews`.

What one pass does:

1. **Select** every article still awaiting classification (`discovered`).
   Spec 15.4 lists `discovered` as resumable, so leftovers from an interrupted
   run are picked up whether or not this run's discovery stage listed them.
2. **Short-circuit** articles that already have complete feed content: spec
   11.8's opening sentence lets them "skip directly to full-content scoring and
   summarization". See `_FEED_COMPLETE_NOTE` for why this is currently a
   near-dead path.
3. **Batch** the rest at `llm.classification_batch_size` (spec 13.5) and score
   each batch in one call.
4. **Persist** an `article_scores` row per score (stage `preview`) with the
   `final_score` spec 11.12's formula computes, and transition each article to
   `prefiltered` or `irrelevant` by spec 11.8's two-part fetch rule.
5. **Record** one `llm_calls` row per batch, succeeded or failed (spec 9.2),
   and **commit** -- one transaction per batch.

Failure is item-level by default (spec 15.2): a batch that fails leaves its
articles in `discovered`, so the next run retries them, and the run continues.
The caller decides whether "every batch failed" is fatal.

### Why a commit per batch (2026-07-27)

Same reasoning as `summarization.py`, one step milder: this loop is sequential,
so there is no concurrency question at all -- the only issue was durability.
A real run classifies ~25 batches back to back; losing batch 1-19 because
batch 20 was interrupted is exactly the failure the 2026-07-27 incident showed
in the summarization stage, and there is no reason to leave it standing here.
An already-classified article is no longer `discovered`, so the next run's
`_select_rows` skips it and no work is repeated.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import Source as SourceRow
from blogbrief.db.repositories import record_llm_call, upsert_article_score
from blogbrief.llm.client import CallRecord, StructuredLlmClient
from blogbrief.logging_config import get_logger
from blogbrief.prompts import classify as classify_prompt
from blogbrief.schemas import ArticleScore, ClassificationBatch
from blogbrief.scoring.formula import ScoreDimensions, compute_final_score

_logger = get_logger("llm.classification")

# Which `articles.status` values this stage may act on. `discovered` is both
# "new this run" and spec 15.4's resumable state for pre-classification work,
# so the two collapse into one filter.
ELIGIBLE_STATES: tuple[str, ...] = (constants.ARTICLE_STATE_DISCOVERED,)

_FEED_COMPLETE_NOTE = """\
Plan §3 orders the pipeline discovery -> classify -> fetch, but spec 11.6's
feed lookup (which is what sets `feed_content_complete`) lives inside
`FetchExtractAgent`, *after* this stage. So on a first pass the column is
always NULL and nothing short-circuits. It becomes live on a re-run of an
article whose feed content a previous run already stored, and it is
implemented and tested because spec 11.8 mandates it -- not because the
current ordering exercises it often.
"""


@dataclass(frozen=True)
class ClassificationOutcome:
    """Everything the stage agent needs to report on one pass."""

    considered: int = 0
    scored_ids: tuple[str, ...] = ()
    to_fetch_ids: tuple[str, ...] = ()
    irrelevant_ids: tuple[str, ...] = ()
    feed_complete_ids: tuple[str, ...] = ()
    unscored_ids: tuple[str, ...] = ()
    batches: int = 0
    failed_batches: int = 0
    records: tuple[CallRecord, ...] = ()
    errors: dict[str, int] = field(default_factory=dict)

    @property
    def all_batches_failed(self) -> bool:
        """Work was attempted and no batch survived it."""
        return self.batches > 0 and self.failed_batches == self.batches

    @property
    def input_tokens(self) -> int:
        return sum(record.input_tokens or 0 for record in self.records)

    @property
    def output_tokens(self) -> int:
        return sum(record.output_tokens or 0 for record in self.records)


async def classify_previews(
    session: Session,
    *,
    config: Config,
    client: StructuredLlmClient,
    run_id: str,
    article_ids: Sequence[str] | None = None,
    eligible_states: Sequence[str] = ELIGIBLE_STATES,
    now: datetime | None = None,
    clock: Callable[[], datetime] | None = None,
) -> ClassificationOutcome:
    """Run one preliminary-classification pass (spec 11.8).

    Args:
        session: An open session. This function **commits it**, once per batch;
            the caller still owns opening, closing, and rolling it back.
        config: Effective configuration (interests, weights, batch size).
        client: The model seam, already built with this run's policy.
        run_id: Written to every `llm_calls` row (spec 9.2).
        article_ids: This run's new candidates. Advisory: the eligible-state
            filter already covers them plus spec 15.4's carry-overs.
        eligible_states: Which `articles.status` values may be classified.
        now: The stage anchor, used for rows not tied to one model call.
        clock: Read once per batch, when that batch is persisted. Defaults to
            real UTC time. Before 2026-07-27 every `llm_calls` row in a pass
            was stamped with the stage anchor, so four calls that each took
            ~20s shared a byte-identical `created_at` -- see LEARNINGS.
    """
    timestamp = _naive(now)
    tick = clock or _utc_now
    rows = _select_rows(session, article_ids=article_ids, eligible_states=eligible_states)
    if not rows:
        _logger.info("classification stage: no articles awaiting classification")
        return ClassificationOutcome()

    feed_complete = [row for row in rows if row.feed_content_complete is True]
    to_score = [row for row in rows if row.feed_content_complete is not True]

    for row in feed_complete:
        # Spec 11.8: complete feed content skips straight to full-content work.
        _transition(row, constants.ARTICLE_STATE_PREFILTERED, timestamp)
    if feed_complete:
        session.commit()

    previews = _build_previews(session, to_score, config=config)
    batch_size = max(1, config.llm.classification_batch_size)
    batches = [
        previews[start : start + batch_size]
        for start in range(0, len(previews), batch_size)
    ]

    _logger.info(
        "classification stage starting: %d article(s) eligible, %d complete from feed, "
        "%d to score in %d batch(es) of at most %d",
        len(rows),
        len(feed_complete),
        len(previews),
        len(batches),
        batch_size,
    )

    by_id = {row.id: row for row in to_score}
    scored_ids: list[str] = []
    to_fetch_ids: list[str] = []
    irrelevant_ids: list[str] = []
    records: list[CallRecord] = []
    errors: dict[str, int] = {}
    failed_batches = 0

    for batch in batches:
        prompt = classify_prompt.build_prompt(batch, config=config)
        outcome = await client.call(
            system_instruction=prompt.system_instruction,
            payload=prompt.payload,
            output_schema=ClassificationBatch,
            operation=constants.LLM_OPERATION_CLASSIFICATION,
            prompt_version=prompt.version,
            article_count=len(batch),
        )
        stamp = _naive(tick())
        records.append(outcome.record)
        _persist_record(session, outcome.record, run_id=run_id, now=stamp)

        if not outcome.ok:
            failed_batches += 1
            code = outcome.record.error_code or "LLM_ERROR"
            errors[code] = errors.get(code, 0) + 1
            _logger.warning(
                "classification batch of %d article(s) failed [%s]; they stay %s and "
                "will be retried on the next run",
                len(batch),
                code,
                constants.ARTICLE_STATE_DISCOVERED,
            )
            session.commit()
            continue

        parsed = outcome.parsed
        if not isinstance(parsed, ClassificationBatch):  # pragma: no cover - schema guarantee
            session.commit()
            continue
        wanted = {preview.article_id for preview in batch}
        for score in parsed.scores:
            scored_row = by_id.get(score.article_id)
            if scored_row is None or score.article_id not in wanted:
                # Spec 13.5: identity is by stable application ID. An id we did
                # not send is a hallucination, not a result.
                _logger.warning(
                    "classification returned a score for an article that was not in the "
                    "batch; ignoring it"
                )
                continue
            wanted.discard(score.article_id)
            fetch = _persist_score(
                session,
                scored_row,
                score,
                config=config,
                client=client,
                prompt_version=prompt.version,
                timestamp=stamp,
            )
            scored_ids.append(scored_row.id)
            (to_fetch_ids if fetch else irrelevant_ids).append(scored_row.id)

        if wanted:
            _logger.warning(
                "classification omitted %d of %d article(s) in a batch; they stay %s",
                len(wanted),
                len(batch),
                constants.ARTICLE_STATE_DISCOVERED,
            )

        # Durable before the next batch starts: 25 sequential batches must not
        # be an all-or-nothing unit of work (spec 15.4).
        session.commit()

    scored = set(scored_ids)
    unscored = tuple(row.id for row in to_score if row.id not in scored)
    result = ClassificationOutcome(
        considered=len(rows),
        scored_ids=tuple(scored_ids),
        to_fetch_ids=tuple(to_fetch_ids),
        irrelevant_ids=tuple(irrelevant_ids),
        feed_complete_ids=tuple(row.id for row in feed_complete),
        unscored_ids=unscored,
        batches=len(batches),
        failed_batches=failed_batches,
        records=tuple(records),
        errors=dict(sorted(errors.items())),
    )
    _logger.info(
        "classification stage finished: scored=%d to_fetch=%d irrelevant=%d "
        "feed_complete=%d unscored=%d failed_batches=%d tokens=%d/%d",
        len(result.scored_ids),
        len(result.to_fetch_ids),
        len(result.irrelevant_ids),
        len(result.feed_complete_ids),
        len(result.unscored_ids),
        result.failed_batches,
        result.input_tokens,
        result.output_tokens,
    )
    return result


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------


def _select_rows(
    session: Session,
    *,
    article_ids: Sequence[str] | None,
    eligible_states: Sequence[str],
) -> list[ArticleRow]:
    """Every article awaiting classification, newest first.

    The union with `article_ids` is written out rather than elided because it
    documents the intent: this run's candidates *plus* spec 15.4's carry-overs.
    With the default `eligible_states` the two coincide.
    """
    statement = select(ArticleRow).where(ArticleRow.status.in_(tuple(eligible_states)))
    if article_ids is not None:
        wanted = set(article_ids)
        statement = statement.where(
            ArticleRow.id.in_(wanted)
            | ArticleRow.status.in_((constants.ARTICLE_STATE_DISCOVERED,))
        )
    return list(session.scalars(statement.order_by(ArticleRow.discovered_at.desc())).all())


def _build_previews(
    session: Session, rows: Sequence[ArticleRow], *, config: Config
) -> list[classify_prompt.PreviewInput]:
    """Turn article rows into spec 11.8's declared classifier inputs."""
    if not rows:
        return []

    source_ids = {row.source_id for row in rows}
    names = {
        source.id: source.name
        for source in session.scalars(
            select(SourceRow).where(SourceRow.id.in_(source_ids))
        ).all()
    }
    tags = {source.id: tuple(source.tags) for source in config.sources}

    return [
        classify_prompt.PreviewInput(
            article_id=row.id,
            title=row.title,
            source_name=names.get(row.source_id, row.source_id),
            source_tags=tags.get(row.source_id, ()),
            feed_excerpt=row.feed_excerpt,
            published_at=row.published_at.date().isoformat() if row.published_at else None,
        )
        for row in rows
    ]


def _persist_score(
    session: Session,
    row: ArticleRow,
    score: ArticleScore,
    *,
    config: Config,
    client: StructuredLlmClient,
    prompt_version: str,
    timestamp: datetime,
) -> bool:
    """Store the score and apply spec 11.8's fetch rule. Returns "fetch it"."""
    dimensions = ScoreDimensions.from_score(score)
    upsert_article_score(
        session,
        score,
        stage=constants.SCORE_STAGE_PREVIEW,
        final_score=compute_final_score(dimensions, config.editorial),
        provider=client.provider,
        model=client.model_name,
        prompt_version=prompt_version,
        now=timestamp,
    )

    # Spec 11.8: "fetch full text when either `fetch_full_text` is true; or
    # `relevance >= fetch_full_text_threshold`."
    fetch = score.fetch_full_text or (
        dimensions.relevance >= config.editorial.fetch_full_text_threshold
    )
    _transition(
        row,
        constants.ARTICLE_STATE_PREFILTERED if fetch else constants.ARTICLE_STATE_IRRELEVANT,
        timestamp,
    )
    return fetch


def _persist_record(
    session: Session, record: CallRecord, *, run_id: str, now: datetime
) -> None:
    record_llm_call(
        session,
        run_id=run_id,
        operation=record.operation,
        provider=record.provider,
        model=record.model,
        prompt_version=record.prompt_version,
        article_count=record.article_count,
        latency_ms=record.latency_ms,
        status=record.status,
        input_tokens=record.input_tokens,
        output_tokens=record.output_tokens,
        error_code=record.error_code,
        now=now,
    )


def _transition(row: ArticleRow, status: str, timestamp: datetime) -> None:
    row.status = status
    row.updated_at = timestamp


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _naive(now: datetime | None) -> datetime:
    value = now or datetime.now(UTC)
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value


__all__ = [
    "ELIGIBLE_STATES",
    "ClassificationOutcome",
    "classify_previews",
]
