"""`CandidateDiscoveryAgent`: filter scanned articles, then persist the
survivors (spec 11.4 and 11.5).

The stage itself is bookkeeping. All of the decision-making lives in
`blogbrief.ingestion.discovery`, and all of the writing in
`blogbrief.ingestion.persistence`, so the rules can be exercised as a plain
table-driven unit test.

Reads `state["candidate_ids"]` (BlogWatcher row IDs from the scan stage) and
writes `state["to_classify_ids"]` (BlogBrief `articles.id` values). Both are
ID lists: article text stays in SQLite (plan §3 rule 3).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from pydantic import PrivateAttr

from blogbrief.blogwatcher.repository import BlogWatcherArticle
from blogbrief.errors import BlogBriefError, ConfigurationError
from blogbrief.ingestion import runs as run_records
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.ingestion.discovery import DiscoveryOutcome, discover_candidates
from blogbrief.ingestion.persistence import PersistenceResult, persist_candidates
from blogbrief.ingestion.timestamps import parse_blogwatcher_timestamp
from blogbrief.logging_config import get_logger
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.base import IngestionStageAgent, utc_now

_logger = get_logger("sub_agents.candidate_discovery")

DEFAULT_AGENT_NAME = "candidate_discovery"


@dataclass(frozen=True)
class _StageResult:
    outcome: DiscoveryOutcome
    persistence: PersistenceResult


class CandidateDiscoveryAgent(IngestionStageAgent):
    """Applies spec 11.4's criteria and persists the candidates (spec 11.5)."""

    _force: bool = PrivateAttr(default=False)
    _since: date | None = PrivateAttr(default=None)

    def __init__(
        self,
        *,
        deps: IngestionDependencies,
        name: str = DEFAULT_AGENT_NAME,
        force: bool = False,
        since: date | None = None,
    ) -> None:
        super().__init__(deps=deps, name=name)
        self._force = force
        self._since = since

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        run_id = self._activate_run(state)

        try:
            # Constructor values are the defaults; session state may override
            # them per invocation, which is what lets one assembled root
            # agent serve a `--force` run and an ordinary one (spec 14.3).
            force = _coerce_force(state.get(state_keys.FORCE, self._force))
            since = _coerce_since(state.get(state_keys.SINCE, self._since))
            scan_started_at = _coerce_timestamp(state.get(state_keys.SCAN_STARTED_AT))
            selected_ids = _coerce_id_list(state.get(state_keys.CANDIDATE_IDS))

            _logger.info(
                "discovery stage starting: force=%s since=%s scanned=%s",
                force,
                since.isoformat() if since else None,
                "all" if selected_ids is None else len(selected_ids),
            )

            read_back = self._with_heartbeat(
                ctx, asyncio.to_thread(self.deps.adapter.list_articles)
            )
            async for beat in read_back:
                yield beat
            articles = read_back.result
            if selected_ids is not None:
                wanted = set(selected_ids)
                articles = [article for article in articles if article.id in wanted]

            work = self._with_heartbeat(
                ctx,
                asyncio.to_thread(
                    self._discover_and_persist,
                    run_id,
                    articles,
                    force,
                    since,
                    scan_started_at,
                ),
            )
            async for beat in work:
                yield beat
        except BlogBriefError as exc:
            self._fail_run(run_id, exc)
            _logger.error("discovery stage failed: %s", exc.message)
            raise
        result = work.result

        summary: dict[str, Any] = {
            "first_successful_run": result.outcome.first_successful_run,
            "considered": result.outcome.considered,
            "candidates": result.outcome.candidate_count,
            "inserted": result.persistence.inserted,
            "refreshed": result.persistence.updated,
            "unchanged": result.persistence.unchanged,
            "skipped": dict(sorted(result.outcome.skipped.items())),
            "force": force,
            "since": since.isoformat() if since else None,
        }
        _logger.info(
            "discovery stage finished: candidates=%d inserted=%d refreshed=%d unchanged=%d",
            result.outcome.candidate_count,
            result.persistence.inserted,
            result.persistence.updated,
            result.persistence.unchanged,
        )

        yield self._event(
            ctx,
            text=(
                f"{result.outcome.candidate_count} candidate(s) from "
                f"{result.outcome.considered} scanned article(s); "
                f"{result.persistence.inserted} newly persisted."
            ),
            state_delta={
                state_keys.TO_CLASSIFY_IDS: list(result.persistence.article_ids),
                state_keys.DISCOVERY: summary,
            },
        )

    def _discover_and_persist(
        self,
        run_id: str,
        articles: Sequence[BlogWatcherArticle],
        force: bool,
        since: date | None,
        scan_started_at: datetime | None,
    ) -> _StageResult:
        """Spec 11.4 then 11.5, in one transaction.

        Discovery and persistence share a session so that "not already
        present in BlogBrief" and the upsert cannot disagree.
        """
        now = utc_now()
        with self.deps.session_scope() as session:
            run = run_records.get_run(session, run_id)
            outcome = discover_candidates(
                session,
                articles,
                config=self.deps.config,
                run=run,
                now=now,
                scan_started_at=scan_started_at,
                force=force,
                since=since,
            )
            persistence = persist_candidates(session, outcome.candidates, run=run, now=now)
            run_records.record_candidate_count(session, run, persistence.total)
        return _StageResult(outcome=outcome, persistence=persistence)


def _coerce_force(value: object) -> bool:
    return bool(value)


def _coerce_since(value: object) -> date | None:
    """Accept a `date`, a `datetime`, or an ISO `YYYY-MM-DD` string.

    Session state round-trips through JSON in the deployed runtime, so the
    string form is the one that actually arrives there.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip())
        except ValueError as exc:
            raise ConfigurationError(
                f"{state_keys.SINCE!r} must be an ISO date (YYYY-MM-DD), got {value!r}"
            ) from exc
    raise ConfigurationError(f"{state_keys.SINCE!r} must be an ISO date, got {value!r}")


def _coerce_timestamp(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        return parse_blogwatcher_timestamp(value, field=state_keys.SCAN_STARTED_AT)
    return None


def _coerce_id_list(value: object) -> list[int] | None:
    """`None` means "consider every article BlogWatcher knows about"."""
    if value is None:
        return None
    if isinstance(value, list | tuple):
        return [int(item) for item in value if isinstance(item, int)]
    return None
