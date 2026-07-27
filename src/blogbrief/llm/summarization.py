"""Full-content scoring and summarization (spec 11.11) -- the orchestrator.

One LLM call per article (spec 13.5, spec 18: "Do not load all raw article
bodies into a single LLM request"), fanned out with bounded concurrency
(`processing.summarization_concurrency`, plan §3 rule 1).

The shape of one pass:

1. **Select** the articles with a body and no summary yet (`fetched`), and
   snapshot everything the prompt needs off the ORM rows.
2. **Call** the model concurrently, bounded by a semaphore, and **persist and
   commit each article the moment its call returns**: `article_summaries`,
   `article_scores` (stage `full_content`), the `summarized` transition, and
   one `llm_calls` row.
3. **Report** ordered counts, read back off the in-memory outcomes.

Item-level failure stays item-level (spec 15.2): one article whose summary the
model refused leaves that article `fetched` and touches nothing else, so the
next run retries it while today's report is produced from the rest.

### Why a commit per article, and why that is safe (2026-07-27)

Until the incident of 2026-07-27 this stage did every write after the whole
fan-out had finished, so the single commit at stage end was all-or-nothing:
when the run was killed 8 minutes into summarizing 62 articles, roughly 20
finished summaries and their `llm_calls` telemetry went with it. Spec 15.4's
resumption promise is only worth something if completed work is *on disk*, so
each article now commits as it lands.

The concurrency is bounded coroutines on one event loop sharing one `Session`,
and `Session` is not reentrant. What makes this safe is not luck: the persist
step (`_persist_one`) contains **no `await`**. Between `client.call` returning
and that article's `commit()` finishing, asyncio cannot schedule another task,
so the shared session is only ever touched by one logical writer at a time --
the "single writer draining a results queue" design, with the queue elided
because the drain is synchronous. Anyone adding an `await` inside `_persist_one`
breaks that invariant and must reintroduce a real queue.

Both session factories are built with `expire_on_commit=False`
(`ingestion.dependencies`, `tests.conftest`), so committing mid-pass does not
expire the other pending articles' ORM rows and provoke lazy reloads.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import Source as SourceRow
from blogbrief.db.repositories import (
    record_llm_call,
    upsert_article_score,
    upsert_article_summary,
)
from blogbrief.llm.client import CallOutcome, CallRecord, StructuredLlmClient
from blogbrief.logging_config import get_logger
from blogbrief.prompts import summarize as summarize_prompt
from blogbrief.schemas import ScoredArticleSummary
from blogbrief.scoring.formula import ScoreDimensions, compute_final_score

_logger = get_logger("llm.summarization")

# Spec 11.11 acts on "successfully obtained content", which is exactly what
# `fetched` means after M4's stage (spec 9.2's state list). An article left
# `fetched` by an interrupted run resumes here on the next run for free.
ELIGIBLE_STATES: tuple[str, ...] = (constants.ARTICLE_STATE_FETCHED,)


@dataclass(frozen=True)
class SummarizationOutcome:
    """Everything the stage agent needs to report on one pass."""

    considered: int = 0
    summary_ids: tuple[str, ...] = ()
    failed_ids: tuple[str, ...] = ()
    skipped_empty_body: tuple[str, ...] = ()
    records: tuple[CallRecord, ...] = ()
    errors: dict[str, int] = field(default_factory=dict)

    @property
    def all_failed(self) -> bool:
        """Work was attempted and nothing survived it."""
        return self.considered > 0 and not self.summary_ids

    @property
    def input_tokens(self) -> int:
        return sum(record.input_tokens or 0 for record in self.records)

    @property
    def output_tokens(self) -> int:
        return sum(record.output_tokens or 0 for record in self.records)


@dataclass
class _Pending:
    """One article carried between the pass's phases.

    The prompt inputs are snapshotted off the ORM row up front so the
    concurrent phase never reads a mapped attribute (and so never triggers a
    lazy load) -- the same discipline `content.acquisition._Pending` follows.
    """

    row: ArticleRow
    article: summarize_prompt.ArticleInput
    outcome: CallOutcome | None = None
    persisted: bool = False
    """Set once this article's summary and score are committed."""


async def summarize_articles(
    session: Session,
    *,
    config: Config,
    client: StructuredLlmClient,
    run_id: str,
    article_ids: Sequence[str] | None = None,
    eligible_states: Sequence[str] = ELIGIBLE_STATES,
    now: datetime | None = None,
    clock: Callable[[], datetime] | None = None,
) -> SummarizationOutcome:
    """Run one full-content scoring and summarization pass (spec 11.11).

    Args:
        session: An open session. This function **commits it**, once per
            article as that article's call returns (see the module docstring);
            the caller still owns opening, closing, and rolling it back.
        config: Effective configuration.
        client: The model seam, already built with this run's policy.
        run_id: Written to every `llm_calls` row (spec 9.2).
        article_ids: This run's freshly fetched articles. The eligible-state
            filter unions in anything a previous run left `fetched`, which is
            spec 15.4's resumption.
        eligible_states: Which `articles.status` values may be summarized.
        now: The stage anchor, used for rows that are not tied to one model
            call. Per-article rows are stamped from `clock` instead.
        clock: Read once per article, at the moment that article is persisted.
            Defaults to real UTC time. A stage-wide `now` was used for these
            rows until 2026-07-27, which made every `llm_calls` row in a pass
            share one microsecond-identical `created_at` -- see LEARNINGS.
    """
    timestamp = _naive(now)
    tick = clock or _utc_now
    rows = _select_rows(session, article_ids=article_ids, eligible_states=eligible_states)
    if not rows:
        _logger.info("summarization stage: no articles with content awaiting a summary")
        return SummarizationOutcome()

    pending, skipped = _prepare(session, rows, config=config)
    for row in skipped:
        # A row with content-bearing status but no body is a bug upstream, not
        # something to send to a model. Mark it failed so it stops being
        # reconsidered on every run.
        _logger.warning(
            "article %s is %s but has no stored content; marking it failed",
            row.id,
            row.status,
        )
        row.status = constants.ARTICLE_STATE_FAILED
        row.last_error_code = constants.ERROR_CONTENT_EXTRACTION_EMPTY
        row.last_error_message = "article reached the summarization stage with no stored content"
        row.updated_at = timestamp
    if skipped:
        # Durable before the fan-out: these rows will never be reconsidered,
        # and losing that to a kill would mean re-deciding it every run.
        session.commit()

    concurrency = max(1, config.processing.summarization_concurrency)
    _logger.info(
        "summarization stage starting: %d article(s), concurrency=%d, model=%s",
        len(pending),
        concurrency,
        client.model_name,
    )
    await _call_all(
        pending,
        session=session,
        config=config,
        client=client,
        run_id=run_id,
        concurrency=concurrency,
        tick=tick,
    )

    # Reporting only -- every write is already committed. Iterating `pending`
    # rather than completion order keeps the reported ids deterministic even
    # though the calls finished in whatever order the provider allowed.
    summary_ids: list[str] = []
    failed_ids: list[str] = []
    records: list[CallRecord] = []
    errors: dict[str, int] = {}

    for item in pending:
        outcome = item.outcome
        if outcome is None:  # pragma: no cover - `_call_all` fills every slot
            continue
        records.append(outcome.record)
        if item.persisted:
            summary_ids.append(item.row.id)
            continue
        if outcome.ok:  # pragma: no cover - schema guarantee
            continue
        code = outcome.record.error_code or "LLM_ERROR"
        errors[code] = errors.get(code, 0) + 1
        failed_ids.append(item.row.id)
        _logger.warning(
            "article %s could not be summarized [%s]; it stays %s and will be "
            "retried on the next run",
            item.row.id,
            code,
            item.row.status,
        )

    result = SummarizationOutcome(
        considered=len(pending),
        summary_ids=tuple(summary_ids),
        failed_ids=tuple(failed_ids),
        skipped_empty_body=tuple(row.id for row in skipped),
        records=tuple(records),
        errors=dict(sorted(errors.items())),
    )
    _logger.info(
        "summarization stage finished: summarized=%d failed=%d empty=%d tokens=%d/%d",
        len(result.summary_ids),
        len(result.failed_ids),
        len(result.skipped_empty_body),
        result.input_tokens,
        result.output_tokens,
    )
    return result


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------


def _select_rows(
    session: Session,
    *,
    article_ids: Sequence[str] | None,
    eligible_states: Sequence[str],
) -> list[ArticleRow]:
    """Articles with content and no summary yet, newest first.

    `article_ids` narrows nothing on its own: every article this run fetched is
    `fetched`, and so is every carry-over. It is accepted and unioned in so the
    intent is legible and so a caller that narrows `eligible_states` still gets
    this run's work.
    """
    statement = select(ArticleRow).where(ArticleRow.status.in_(tuple(eligible_states)))
    if article_ids is not None:
        statement = statement.where(
            ArticleRow.id.in_(set(article_ids))
            | ArticleRow.status.in_((constants.ARTICLE_STATE_FETCHED,))
        )
    return list(session.scalars(statement.order_by(ArticleRow.discovered_at.desc())).all())


def _prepare(
    session: Session, rows: Sequence[ArticleRow], *, config: Config
) -> tuple[list[_Pending], list[ArticleRow]]:
    """Snapshot prompt inputs; split off rows that have no body to send."""
    names = {
        source.id: source.name
        for source in session.scalars(
            select(SourceRow).where(SourceRow.id.in_({row.source_id for row in rows}))
        ).all()
    }
    tags = {source.id: tuple(source.tags) for source in config.sources}

    pending: list[_Pending] = []
    skipped: list[ArticleRow] = []
    for row in rows:
        body = (row.extracted_content or "").strip()
        if not body:
            skipped.append(row)
            continue
        pending.append(
            _Pending(
                row=row,
                article=summarize_prompt.ArticleInput(
                    article_id=row.id,
                    title=row.title,
                    source_name=names.get(row.source_id, row.source_id),
                    source_tags=tags.get(row.source_id, ()),
                    body=body,
                    published_at=(
                        row.published_at.date().isoformat() if row.published_at else None
                    ),
                ),
            )
        )
    return pending, skipped


async def _call_all(
    pending: Sequence[_Pending],
    *,
    session: Session,
    config: Config,
    client: StructuredLlmClient,
    run_id: str,
    concurrency: int,
    tick: Callable[[], datetime],
) -> None:
    """Spec 11.11, fanned out under a semaphore, committing as results land."""
    if not pending:
        return

    semaphore = asyncio.Semaphore(concurrency)

    async def one(item: _Pending) -> None:
        prompt = summarize_prompt.build_prompt(item.article, config=config)
        async with semaphore:
            item.outcome = await client.call(
                system_instruction=prompt.system_instruction,
                payload=prompt.payload,
                output_schema=ScoredArticleSummary,
                operation=constants.LLM_OPERATION_SUMMARY,
                prompt_version=prompt.version,
                article_count=1,
            )
        # The semaphore is released first so the next call starts while this
        # one is being written. Everything below is synchronous by design --
        # see the module docstring on why that is what makes the shared
        # `Session` safe under this fan-out.
        _persist_one(session, item, config=config, client=client, run_id=run_id, tick=tick)

    # `return_exceptions=True` so a database failure in one writer does not
    # propagate while sibling tasks are still mid-write against a session the
    # caller is about to roll back. Every task settles, then the first failure
    # is re-raised unchanged.
    results = await asyncio.gather(
        *(one(item) for item in pending), return_exceptions=True
    )
    for result in results:
        if isinstance(result, BaseException):
            raise result


def _persist_one(
    session: Session,
    item: _Pending,
    *,
    config: Config,
    client: StructuredLlmClient,
    run_id: str,
    tick: Callable[[], datetime],
) -> None:
    """Write and commit one article's result. Must contain no `await`."""
    outcome = item.outcome
    if outcome is None:  # pragma: no cover - defensive
        return

    stamp = _naive(tick())
    _persist_record(session, outcome.record, run_id=run_id, now=stamp)

    parsed = outcome.parsed
    if outcome.ok and isinstance(parsed, ScoredArticleSummary):
        _persist(session, item, parsed, config=config, client=client, timestamp=stamp)
        item.persisted = True

    session.commit()


def _persist(
    session: Session,
    item: _Pending,
    result: ScoredArticleSummary,
    *,
    config: Config,
    client: StructuredLlmClient,
    timestamp: datetime,
) -> None:
    """Store one article's score and summary, then mark it `summarized`.

    The model echoes `article_id` back in both halves; it is overwritten with
    the id we actually asked about rather than trusted. Spec 13.5 makes
    identity the application's business, and a mistyped echo must not write a
    summary onto a different article's row (or, given the foreign key, abort
    the run).
    """
    article_id = item.row.id
    score = result.score.model_copy(update={"article_id": article_id})
    summary = result.summary.model_copy(update={"article_id": article_id})
    if result.score.article_id != article_id or result.summary.article_id != article_id:
        _logger.warning(
            "article %s: the model echoed a different article_id; using ours", article_id
        )

    dimensions = ScoreDimensions.from_score(score)
    upsert_article_score(
        session,
        score,
        stage=constants.SCORE_STAGE_FULL_CONTENT,
        final_score=compute_final_score(dimensions, config.editorial),
        provider=client.provider,
        model=client.model_name,
        prompt_version=summarize_prompt.VERSION,
        now=timestamp,
    )
    upsert_article_summary(
        session,
        summary,
        provider=client.provider,
        model=client.model_name,
        prompt_version=summarize_prompt.VERSION,
        now=timestamp,
    )

    item.row.status = constants.ARTICLE_STATE_SUMMARIZED
    item.row.last_error_code = None
    item.row.last_error_message = None
    item.row.updated_at = timestamp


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


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _naive(now: datetime | None) -> datetime:
    value = now or datetime.now(UTC)
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value


__all__ = [
    "ELIGIBLE_STATES",
    "SummarizationOutcome",
    "summarize_articles",
]
