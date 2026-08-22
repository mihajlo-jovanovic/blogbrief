"""`RankSelectAgent`: the scoring formula plus selection (spec 11.12-11.13).

Plan §3's table: "Scoring formula + selection (§11.12-11.13) ->
`RankSelectAgent(BaseAgent)` -- pure Python, fully unit-tested". This class is
the ADK-facing half of that; the pure half is `scoring.selector` and the
database pass is `scoring.selection`, so nothing about the decision itself
needs a `Runner` to test.

No model is involved and none can be: the LLM supplied dimension values back in
the summarization stage, and everything from here to the selected set is
arithmetic (plan §1).

Reads `state["summary_ids"]` for logging only -- the candidate pool is every
article in a selectable state, which is what makes an interrupted run's
summaries usable tomorrow (spec 15.4). What "selectable" means depends on the
date of the report being generated, so this stage carries the same
`report_date` parameter the render stage does; `scoring.selection` explains
why. Writes `state["selected_ids"]`, in rank
order, plus `state["selection"]`, a flat count summary carrying spec 16.2's
"selection counts and exclusion reasons".
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Sequence
from datetime import date
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from pydantic import PrivateAttr

from blogbrief.errors import BlogBriefError
from blogbrief.ingestion import runs as run_records
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.logging_config import get_logger
from blogbrief.scoring import selection as selection_pass
from blogbrief.scoring.selection import SelectionOutcome
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.base import IngestionStageAgent, utc_now

_logger = get_logger("sub_agents.rank_select")

DEFAULT_AGENT_NAME = "rank_select"


class RankSelectAgent(IngestionStageAgent):
    """Ranks the summarized articles and selects today's report set."""

    _force: bool = PrivateAttr(default=False)
    _report_date: date | None = PrivateAttr(default=None)
    _eligible_states: tuple[str, ...] | None = PrivateAttr(default=None)

    def __init__(
        self,
        *,
        deps: IngestionDependencies,
        name: str = DEFAULT_AGENT_NAME,
        force: bool = False,
        report_date: date | None = None,
        eligible_states: Sequence[str] | None = None,
    ) -> None:
        """
        Args:
            deps: M3's dependency bundle (config, ingestion adapter, sessions).
            force: Default for spec 14.3's `--force`, which lets every already
                `reported` article be selected again. Session state overrides
                it per invocation, so one assembled root agent serves both.
            report_date: Overrides "today in UTC", exactly as on
                `RenderReportAgent` -- and it must be the *same* value, since
                the two stages have to agree on which report is being replaced
                (see `scoring.selection`). `build_root_agent` passes one value
                to both.
            eligible_states: Overrides which `articles.status` values may be
                selected, following the house pattern for the other stages.
        """
        super().__init__(deps=deps, name=name)
        self._force = force
        self._report_date = report_date
        self._eligible_states = tuple(eligible_states) if eligible_states is not None else None

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        run_id = self._activate_run(state)
        force = bool(state.get(state_keys.FORCE, self._force))
        report_date = self._report_date or utc_now().date()
        summarized_this_run = _coerce_id_list(state.get(state_keys.SUMMARY_IDS))

        _logger.info(
            "selection stage starting: %s article(s) summarized by this run, force=%s, date=%s",
            "unknown" if summarized_this_run is None else len(summarized_this_run),
            force,
            report_date.isoformat(),
        )

        work = self._with_heartbeat(
            ctx, asyncio.to_thread(self._select, run_id, force, report_date)
        )
        try:
            async for beat in work:
                yield beat
        except BlogBriefError as exc:
            self._fail_run(run_id, exc)
            _logger.error("selection stage failed: %s", exc.message)
            raise
        outcome = work.result

        summary = _summarize(outcome)
        _logger.info(
            "selection stage finished: %d selected of %d considered; excluded=%s",
            summary["selected"],
            summary["considered"],
            summary["excluded"] or "{}",
        )

        yield self._event(
            ctx,
            text=(
                f"{summary['selected']} article(s) selected from {summary['considered']} "
                f"candidate(s); {summary['allocated_words']} of "
                f"{summary['word_budget']} words allocated."
            ),
            state_delta={
                state_keys.SELECTED_IDS: list(outcome.selected_ids),
                state_keys.SELECTION: summary,
            },
        )

    def _select(self, run_id: str, force: bool, report_date: date) -> SelectionOutcome:
        """The blocking half: SQLAlchemy reads plus arithmetic, off the loop.

        `runs.selected_count` (spec 9.2) is written here rather than by the
        renderer, because this is the stage that knows the number, and it is
        worth having on the run row even if rendering then fails.
        """
        with self.deps.session_scope() as session:
            outcome = selection_pass.select_for_report(
                session,
                config=self.deps.config,
                report_date=report_date,
                force=force,
                eligible_states=self._eligible_states,
            )
            run_records.record_selected_count(session, run_id, len(outcome.selected_ids))
        return outcome


def _summarize(outcome: SelectionOutcome) -> dict[str, Any]:
    """A flat, JSON-safe summary -- counts and reason codes, no titles, no URLs."""
    selection = outcome.selection
    return {
        "considered": outcome.considered,
        "selected": len(selection.selected),
        "distinct_sources": selection.distinct_sources,
        "distinct_topics": selection.distinct_topics,
        "allocated_words": selection.allocated_words,
        "word_budget": selection.word_budget,
        "unscored": len(outcome.unscored_ids),
        "excluded": selection.reason_counts,
    }


def _coerce_id_list(value: object) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list | tuple):
        return [str(item) for item in value]
    return None


__all__ = ["DEFAULT_AGENT_NAME", "RankSelectAgent"]
