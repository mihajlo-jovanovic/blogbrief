"""`RenderReportAgent`: Jinja2 render + atomic write (spec 11.15-11.16, plan §3).

The last stage of the local pipeline, and the only one that touches the
filesystem. As with every other stage the class is bookkeeping: the assembling,
rendering, writing, and persisting all live in `blogbrief.report.render`, so
spec 12's format is testable against a golden file without an ADK `Runner`.

It performs spec 11.15's six steps in order -- render to a temporary file in the
report directory, flush and close, rename, persist `reports`/`report_items`,
mark the selected articles `reported`, mark the run `succeeded`.

**Why this stage finalizes the run.** Spec 11.15 step 6 says so, and the
ordering matters for M7: `PushStateAgent` uploads the SQLite files after this
stage, so the run must already be closed out when it does. `finalize_run=False`
turns it off for a caller that would rather close the run itself.

**Why this stage also uploads.** Since 2026-08-14 it pushes the rendered report
to GCS itself, before yielding its event, when a bucket is configured. The
trailing `PushStateAgent` still uploads everything including the report, but
the serving container is being killed mid-invocation and everything past this
`yield` is cancellable -- and the brief, unlike the databases, cannot be
reproduced without paying for the LLM stages again. Root cause is still open
with Google; `state_sync`'s module docstring has the incident and the
hypotheses that have already died.

Reads `state["brief"]` (a dict -- ADK's `output_key` writes
`model_dump(exclude_none=True)`, not the model) and `state["selected_ids"]`,
falling back to `state["summary_ids"]` so the stage can be driven on its own.
Writes `state["report_path"]` and `state["report"]`, a flat count summary.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from pydantic import PrivateAttr, ValidationError

from blogbrief import constants
from blogbrief.errors import BlogBriefError, ReportGenerationError
from blogbrief.ingestion import runs as run_records
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.logging_config import get_logger
from blogbrief.report import render as report_render
from blogbrief.report.render import Report, ReportCounts
from blogbrief.schemas import DailyBrief
from blogbrief.sub_agents import state_keys, state_sync
from blogbrief.sub_agents.base import IngestionStageAgent, utc_now
from blogbrief.sub_agents.state_sync import StorageClient

_logger = get_logger("sub_agents.render_report")

DEFAULT_AGENT_NAME = "render_report"


@dataclass(frozen=True)
class _RenderResult:
    report: Report
    path: Path


class RenderReportAgent(IngestionStageAgent):
    """Renders and writes `reports/YYYY-MM-DD.md` (spec 11.15)."""

    _report_date: date | None = PrivateAttr(default=None)
    _reports_directory: str | None = PrivateAttr(default=None)
    _finalize_run: bool = PrivateAttr(default=True)
    _storage_client: StorageClient | None = PrivateAttr(default=None)

    def __init__(
        self,
        *,
        deps: IngestionDependencies,
        name: str = DEFAULT_AGENT_NAME,
        report_date: date | None = None,
        reports_directory: str | None = None,
        finalize_run: bool = True,
        storage_client: StorageClient | None = None,
    ) -> None:
        """
        Args:
            deps: M3's dependency bundle (config, ingestion adapter, sessions).
            report_date: Overrides "today in UTC". Pinning it is what makes the
                golden test reproduce.
            reports_directory: Overrides `paths.reports_directory`.
            finalize_run: Mark the run `succeeded` (spec 11.15 step 6). Off for
                a caller that closes the run itself.
            storage_client: The GCS seam, mirroring the sync stages'. Used only
                when `gcs.bucket` is configured, and only to persist the report
                the moment it is written (see `_persist_report`).
        """
        super().__init__(deps=deps, name=name)
        self._report_date = report_date
        self._reports_directory = reports_directory
        self._finalize_run = finalize_run
        self._storage_client = storage_client

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        run_id = self._activate_run(state)
        selected_ids = _coerce_id_list(state.get(state_keys.SELECTED_IDS))
        if selected_ids is None:
            selected_ids = _coerce_id_list(state.get(state_keys.SUMMARY_IDS)) or []
        report_date = self._report_date or utc_now().date()

        _logger.info(
            "report stage starting: %d selected article(s), date=%s",
            len(selected_ids),
            report_date.isoformat(),
        )

        try:
            # Inside the `try` so that an unusable brief fails the run rather
            # than leaving a `running` row behind (spec 15.1).
            brief = _parse_brief(state.get(state_keys.BRIEF))
            work = self._with_heartbeat(
                ctx,
                asyncio.to_thread(
                    self._render, run_id, brief, selected_ids, report_date, dict(state)
                ),
            )
            async for beat in work:
                yield beat
        except BlogBriefError as exc:
            self._fail_run(run_id, exc)
            _logger.error("report stage failed: %s", exc.message)
            raise
        result = work.result

        # Before the event, not after it: everything past this point in the
        # invocation -- this yield, the stage boundary, the trailing
        # PushStateAgent -- is work that a torn-down stream can cancel.
        # Heartbeated as well: it is a GCS upload, so its duration is the
        # network's to decide.
        upload = self._with_heartbeat(ctx, self._persist_report(result.path))
        async for beat in upload:
            yield beat

        summary = _summarize(result)
        _logger.info(
            "report stage finished: %s (%d word(s), %d article(s), %d section(s))",
            result.path,
            summary["word_count"],
            summary["articles"],
            summary["sections"],
        )

        yield self._event(
            ctx,
            text=(
                f"Report written with {summary['articles']} article(s) in "
                f"{summary['sections']} section(s); {summary['word_count']} words."
            ),
            state_delta={
                state_keys.REPORT_PATH: str(result.path),
                state_keys.REPORT: summary,
            },
        )

    async def _persist_report(self, report_path: Path) -> None:
        """Upload the report to GCS now, while the invocation is certainly live.

        Absent entirely in local mode, on the same principle as the sync stages
        (see `state_sync`'s module docstring): no bucket configured means no
        upload, no client, no credentials.

        A failure here is logged and stepped past rather than raised. The report
        is on local disk and `PushStateAgent` will try again, so failing the run
        would discard a finished brief over a retryable upload. Cancellation is
        re-raised: that is the invocation ending, not an upload problem, and it
        is the 2026-08-14 signature worth shouting about.
        """
        if not self.deps.config.gcs.enabled:
            return
        try:
            object_name = await asyncio.shield(
                asyncio.to_thread(
                    state_sync.push_report,
                    self.deps.config,
                    report_path,
                    client=self._storage_client,
                )
            )
        except asyncio.CancelledError:
            _logger.error(
                "report upload CANCELLED -- the invocation was torn down between "
                "writing %s and persisting it. The upload is shielded and may "
                "still complete in its thread, but nothing here will observe it: "
                "check gs://%s before assuming the brief is lost.",
                report_path,
                self.deps.config.gcs.bucket_name,
                exc_info=True,
            )
            raise
        except Exception:
            _logger.warning(
                "could not persist %s to GCS from the report stage; leaving it "
                "for the push stage to retry",
                report_path,
                exc_info=True,
            )
            return
        _logger.info("report persisted: %s -> %s", report_path, object_name)

    def _render(
        self,
        run_id: str,
        brief: DailyBrief | None,
        selected_ids: list[str],
        report_date: date,
        state: dict[str, Any],
    ) -> _RenderResult:
        """Spec 11.15's six steps, in one transaction.

        The file is written *before* the rows are committed, which is the order
        spec 11.15 gives (render/rename, then persist). The write is atomic, so
        the worst case is a report file on disk with no `reports` row -- a
        rerun on the same date replaces both.
        """
        with self.deps.session_scope() as session:
            counts = self._counts(session, run_id, state)
            report = report_render.build_report(
                session,
                brief=brief,
                selected_ids=selected_ids,
                counts=counts,
                report_date=report_date,
            )
            markdown = report_render.render_markdown(report)
            path = report_render.write_report(
                markdown,
                reports_directory=(
                    self._reports_directory or self.deps.config.paths.reports_directory
                ),
                report_date=report_date,
            )
            report_render.persist_report(
                session, report, run_id=run_id, file_path=path, brief=brief
            )
            run_records.record_report_path(session, run_id, str(path))
            if self._finalize_run:
                run_records.finalize_run(
                    session, run_id, status=constants.RUN_STATUS_SUCCEEDED
                )
        return _RenderResult(report=report, path=path)

    def _counts(
        self, session: Any, run_id: str, state: dict[str, Any]
    ) -> ReportCounts:
        """Spec 12's footer counts.

        Two come from the database, because they are facts about stored state:
        the enabled source count and the articles this run saw first. The other
        two are *process* counts that only the run knows -- how many articles
        were analyzed, and how many failed along the way -- so they come from the
        flat summaries the earlier stages left in session state. Missing keys
        degrade to zero rather than failing the report: a stage that did not run
        contributed nothing to count.
        """
        fetch = _summary_of(state, state_keys.FETCH)
        summarization = _summary_of(state, state_keys.SUMMARIZATION)
        classification = _summary_of(state, state_keys.SCORES)
        return ReportCounts(
            sources_checked=report_render.count_enabled_sources(session),
            new_articles=report_render.count_new_articles(session, run_id),
            analyzed=int(summarization.get("summarized", 0)),
            # `included` is replaced by `build_report` with what was rendered.
            included=0,
            failed=(
                int(fetch.get("failed", 0))
                + int(summarization.get("failed", 0))
                + int(classification.get("unscored", 0))
            ),
        )


def _summarize(result: _RenderResult) -> dict[str, Any]:
    """A flat, JSON-safe summary -- counts and a path, no prose, no titles."""
    report = result.report
    return {
        "path": str(result.path),
        "date": report.report_date.isoformat(),
        "articles": len(report.articles),
        "sections": len(report.sections),
        "worth_noting": len(report.worth_noting),
        "word_count": report.word_count,
        "reading_minutes": report.reading_minutes,
        "empty": report.is_empty,
        "sources_checked": report.counts.sources_checked,
        "new_articles": report.counts.new_articles,
        "analyzed": report.counts.analyzed,
        "failed": report.counts.failed,
    }


def _summary_of(state: dict[str, Any], key: str) -> dict[str, Any]:
    value = state.get(key)
    return value if isinstance(value, dict) else {}


def _parse_brief(value: object) -> DailyBrief | None:
    """`state["brief"]` back into a `DailyBrief`.

    ADK's `output_key` stores `schema.model_validate_json(text).model_dump(...)`
    (`utils/_schema_utils.py`), so what arrives here is a plain dict. A value
    that will not validate is a broken pipeline, not a report to render around.
    """
    if value is None:
        return None
    if isinstance(value, DailyBrief):
        return value
    if isinstance(value, dict):
        try:
            return DailyBrief.model_validate(value)
        except ValidationError as exc:
            raise ReportGenerationError(
                f"session state's {state_keys.BRIEF!r} is not a valid DailyBrief: "
                f"{exc.error_count()} error(s)"
            ) from exc
    raise ReportGenerationError(
        f"session state's {state_keys.BRIEF!r} must be a mapping, got {type(value).__name__}"
    )


def _coerce_id_list(value: object) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list | tuple):
        return [str(item) for item in value]
    return None


__all__ = ["DEFAULT_AGENT_NAME", "RenderReportAgent"]
