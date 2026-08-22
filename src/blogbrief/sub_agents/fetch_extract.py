"""`FetchExtractAgent`: feed lookup, fetching, and extraction (spec 11.6-11.10).

As with M3's stages, this class is bookkeeping only. Every decision lives in
`blogbrief.content.acquisition` and the pure modules beneath it, so the whole
of spec 11.6-11.10 is testable without an ADK `Runner`.

**Input wiring.** Plan §3 puts the preliminary-classification stage (spec 11.8)
between `CandidateDiscoveryAgent` and this one. Which key this stage reads, and
which article states it will act on, are therefore both constructor arguments:

- **Without** the classify stage (the M4 default): `input_key` is
  `state["to_classify_ids"]` -- M3's output, the articles persisted this run --
  and `eligible_states` is `acquisition.INTERIM_ELIGIBLE_STATES`, which
  includes `discovered`, so the pipeline is runnable end to end.
- **With** it (M5 onward): construct with
  `input_key=state_keys.TO_FETCH_IDS` and
  `eligible_states=acquisition.CLASSIFIED_ELIGIBLE_STATES`, so `discovered`
  articles wait for classification instead of being fetched blind and only the
  ones spec 11.8's fetch rule admitted are fetched.

Either way, every article already sitting in a resumable state (spec 15.4) is
unioned in, which is what makes an interrupted run resume.

Session state receives article IDs and a flat count summary. Article bodies go
to `articles.extracted_content` in SQLite and nowhere else (plan §3 rule 3).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Sequence
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from pydantic import PrivateAttr

from blogbrief.content import acquisition
from blogbrief.content.acquisition import AcquisitionResult, acquire_content
from blogbrief.content.fetcher import ArticleFetcher
from blogbrief.errors import BlogBriefError
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.logging_config import get_logger
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.base import IngestionStageAgent, utc_now

_logger = get_logger("sub_agents.fetch_extract")

DEFAULT_AGENT_NAME = "fetch_extract"


class ContentPipelineError(BlogBriefError):
    """Every candidate became unprocessable (spec 11.6's last clause)."""

    error_code = "CONTENT_PIPELINE_ALL_UNPROCESSABLE"


class FetchExtractAgent(IngestionStageAgent):
    """Acquires article bodies for the run's candidates (spec 11.6-11.10)."""

    _fetcher: ArticleFetcher | None = PrivateAttr(default=None)
    _eligible_states: tuple[str, ...] = PrivateAttr(default=acquisition.INTERIM_ELIGIBLE_STATES)
    _fail_when_all_unprocessable: bool = PrivateAttr(default=True)
    _input_key: str = PrivateAttr(default=state_keys.TO_CLASSIFY_IDS)

    def __init__(
        self,
        *,
        deps: IngestionDependencies,
        name: str = DEFAULT_AGENT_NAME,
        fetcher: ArticleFetcher | None = None,
        eligible_states: Sequence[str] | None = None,
        fail_when_all_unprocessable: bool = True,
        input_key: str = state_keys.TO_CLASSIFY_IDS,
    ) -> None:
        """
        Args:
            deps: M3's dependency bundle (config, ingestion adapter, sessions).
            fetcher: The HTTP seam. Injecting one -- built with an
                `httpx.MockTransport` and a fake resolver -- is how the tests
                stay entirely offline. When omitted, one is built from
                configuration per invocation and closed again afterwards.
            eligible_states: Overrides which `articles.status` values may be
                acquired; see the module docstring on input wiring.
            fail_when_all_unprocessable: Spec 11.6's escalation, narrowed to
                `AcquisitionResult.looks_systemic` (see its docstring): a pass
                in which every article failed still returns normally when
                anything on the network demonstrably worked. Off, even a
                systemic-looking pass returns normally.
            input_key: Which session-state key holds this run's article IDs.
                `state_keys.TO_FETCH_IDS` once the classify stage runs ahead of
                this one; see the module docstring.
        """
        super().__init__(deps=deps, name=name)
        self._fetcher = fetcher
        self._eligible_states = tuple(
            eligible_states if eligible_states is not None else acquisition.INTERIM_ELIGIBLE_STATES
        )
        self._fail_when_all_unprocessable = fail_when_all_unprocessable
        self._input_key = input_key

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        run_id = self._activate_run(state)
        article_ids = _coerce_id_list(state.get(self._input_key))

        _logger.info(
            "content stage starting: %s article(s) from the previous stage, eligible states=%s",
            "all eligible" if article_ids is None else len(article_ids),
            ", ".join(self._eligible_states),
        )

        work = self._with_heartbeat(ctx, asyncio.to_thread(self._acquire, article_ids))
        try:
            async for beat in work:
                yield beat
        except BlogBriefError as exc:
            self._fail_run(run_id, exc)
            _logger.error("content stage failed: %s", exc.message)
            raise
        result = work.result

        if self._fail_when_all_unprocessable and result.looks_systemic:
            failure = ContentPipelineError(
                f"every candidate became unprocessable with no successful network "
                f"operation: {len(result.failed_ids)} article(s) failed, "
                f"{result.feed_failure_count} feed fetch failure(s); "
                f"errors={result.error_counts}"
            )
            self._fail_run(run_id, failure)
            _logger.error("content stage failed: %s", failure.message)
            raise failure

        summary = _summarize(result)
        _logger.info(
            "content stage finished: fetched=%d failed=%d feed_complete=%d",
            summary["fetched"],
            summary["failed"],
            summary["feed_complete"],
        )

        yield self._event(
            ctx,
            text=(
                f"{summary['fetched']} article(s) have content "
                f"({summary['feed_complete']} from feed, "
                f"{summary['webpage_fetches']} fetched); {summary['failed']} failed."
            ),
            state_delta={
                state_keys.FETCHED_IDS: list(result.fetched_ids),
                state_keys.FETCH: summary,
            },
        )

    def _acquire(self, article_ids: list[str] | None) -> AcquisitionResult:
        """The blocking half: HTTP plus SQLAlchemy, off the event loop."""
        config = self.deps.config
        fetcher = self._fetcher
        owns_fetcher = fetcher is None
        if fetcher is None:
            fetcher = ArticleFetcher.from_config(config)

        try:
            with self.deps.session_scope() as session:
                # BlogWatcher's own feed discovery is the fallback spec 11.6
                # names for sources whose YAML entry has no `feed_url`.
                discovered = acquisition.map_discovered_feed_urls(
                    session,
                    self.deps.adapter.list_articles(),
                    allowed_schemes=config.network.allowed_schemes,
                )
                return acquire_content(
                    session,
                    config=config,
                    fetcher=fetcher,
                    article_ids=article_ids,
                    eligible_states=self._eligible_states,
                    discovered_feed_urls=discovered,
                    now=utc_now(),
                )
        finally:
            if owns_fetcher:
                fetcher.close()


def _summarize(result: AcquisitionResult) -> dict[str, Any]:
    """A flat, JSON-safe summary -- counts and codes, no URLs, no bodies."""
    return {
        "considered": len(result.outcomes),
        "fetched": len(result.fetched_ids),
        "failed": len(result.failed_ids),
        "feed_complete": result.feed_complete_count,
        "webpage_fetches": result.webpage_fetch_count,
        "feed_sources": len(result.feeds),
        "feed_failures": result.feed_failure_count,
        "skipped_exhausted": result.skipped_exhausted,
        "errors": result.error_counts,
    }


def _coerce_id_list(value: object) -> list[str] | None:
    """`None` means "every eligible article in the database"."""
    if value is None:
        return None
    if isinstance(value, list | tuple):
        return [str(item) for item in value]
    return None
