"""`BlogWatcherScanAgent`: run the scan, then read what it found (spec 11.3).

Spec 11.3's requirements map onto this stage one for one:

- invoke `blogwatcher scan --workers <configured-workers>` -- through the
  `IngestionAdapter` protocol (spec 3.3), never the binary directly;
- wait for process completion before reading its SQLite database -- the
  adapter call is synchronous and is awaited on a worker thread;
- capture stdout and stderr, bounded, onto the `runs` row;
- enforce a process timeout;
- treat a nonzero exit as a run-level failure.

Session state gets BlogWatcher article IDs and a small summary dict, never
article content (plan §3 rule 3).
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from pydantic import PrivateAttr

from blogbrief.blogwatcher.repository import BlogWatcherArticle
from blogbrief.errors import BlogBriefError, BlogWatcherProcessError
from blogbrief.ingestion import runs as run_records
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.logging_config import get_logger
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.base import IngestionStageAgent, utc_now

_logger = get_logger("sub_agents.blogwatcher_scan")

DEFAULT_AGENT_NAME = "blogwatcher_scan"

# A scan fetches every enabled source, `blogwatcher_workers` at a time, so
# its ceiling is roughly one request timeout per batch. Doubled for slack --
# the timeout exists to stop a wedged process (spec 11.3), not to police
# throughput.
_SCAN_TIMEOUT_SLACK = 2


class BlogWatcherScanAgent(IngestionStageAgent):
    """Runs one BlogWatcher scan and publishes the resulting article IDs."""

    _timeout_override: int | None = PrivateAttr(default=None)

    def __init__(
        self,
        *,
        deps: IngestionDependencies,
        name: str = DEFAULT_AGENT_NAME,
        timeout_seconds: int | None = None,
    ) -> None:
        super().__init__(deps=deps, name=name)
        self._timeout_override = timeout_seconds

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        run_id = self._activate_run(ctx.session.state)
        config = self.deps.config
        workers = config.processing.blogwatcher_workers
        timeout_seconds = self._timeout_override or scan_timeout_seconds(config)
        started_at = utc_now()

        _logger.info(
            "scan stage starting: workers=%d timeout=%ds sources=%d",
            workers,
            timeout_seconds,
            len(config.sources),
        )

        # The single longest bounded wait in the pipeline: `timeout_seconds` is
        # minutes, and until 2026-08-22 not one byte reached the stream during
        # it (`base.with_heartbeat`).
        work = self._with_heartbeat(
            ctx,
            asyncio.to_thread(
                self.deps.adapter.scan, workers=workers, timeout_seconds=timeout_seconds
            ),
        )
        try:
            async for beat in work:
                yield beat
        except BlogBriefError as exc:
            # The client raises on nonzero exit and on timeout, and its
            # message already carries the bounded, redacted tail of the
            # process output -- the only diagnostic available on this path.
            self._fail_run(run_id, exc, stderr=exc.message)
            _logger.error("scan stage failed: %s", exc.message)
            raise
        result = work.result

        stdout = _text_attr(result, "stdout")
        stderr = _text_attr(result, "stderr")
        exit_code = _int_attr(result, "exit_code")
        duration_seconds = _float_attr(result, "duration_seconds")

        await asyncio.to_thread(self._record_output, run_id, stdout, stderr)

        if exit_code:
            failure = BlogWatcherProcessError(
                f"BlogWatcher scan exited with code {exit_code}: "
                f"{(stderr or stdout or 'no output').strip()}"
            )
            self._fail_run(run_id, failure)
            _logger.error("scan stage failed: %s", failure.message)
            raise failure

        read_back = self._with_heartbeat(
            ctx, asyncio.to_thread(self.deps.adapter.list_articles)
        )
        async for beat in read_back:
            yield beat
        articles: list[BlogWatcherArticle] = read_back.result
        article_ids = [article.id for article in articles]

        summary: dict[str, Any] = {
            "exit_code": exit_code,
            "article_count": len(article_ids),
            "duration_seconds": duration_seconds,
            "workers": workers,
            "started_at": started_at.isoformat(),
        }
        _logger.info(
            "scan stage finished: exit_code=%d articles=%d duration=%.2fs",
            exit_code,
            len(article_ids),
            duration_seconds,
        )

        yield self._event(
            ctx,
            text=(
                f"BlogWatcher scan completed in {duration_seconds:.2f}s; "
                f"{len(article_ids)} article(s) available."
            ),
            state_delta={
                state_keys.CANDIDATE_IDS: article_ids,
                state_keys.SCAN_STARTED_AT: started_at.isoformat(),
                state_keys.SCAN: summary,
            },
        )

    def _record_output(self, run_id: str, stdout: str, stderr: str) -> None:
        with self.deps.session_scope() as session:
            run_records.record_scan_output(session, run_id, stdout=stdout, stderr=stderr)


def scan_timeout_seconds(config: Any) -> int:
    """Derive a whole-scan process timeout from the per-request timeout.

    There is no dedicated configuration field (spec 7.2 has none), and
    `processing.request_timeout_seconds` alone is far too small for a scan
    across every source, so the bound is derived: one request timeout per
    batch of `blogwatcher_workers` enabled sources, doubled for slack.
    """
    enabled_sources = sum(1 for source in config.sources if source.enabled)
    workers = max(1, config.processing.blogwatcher_workers)
    batches = max(1, math.ceil(enabled_sources / workers))
    return max(
        config.processing.request_timeout_seconds,
        config.processing.request_timeout_seconds * batches * _SCAN_TIMEOUT_SLACK,
    )


def _text_attr(result: object, name: str) -> str:
    value = getattr(result, name, "")
    return value if isinstance(value, str) else ""


def _int_attr(result: object, name: str) -> int:
    value = getattr(result, name, 0)
    return value if isinstance(value, int) else 0


def _float_attr(result: object, name: str) -> float:
    value = getattr(result, name, 0.0)
    return float(value) if isinstance(value, int | float) else 0.0
