"""`SyncSourcesAgent`: spec 11.2's reconciliation, as a pipeline stage.

Plan §3 puts `SyncSourcesAgent` first among the deterministic stages, and the
reason is structural rather than stylistic: **the deployed runtime has no CLI**.
Locally, `blogbrief run` reconciles sources between taking the lock and driving
the pipeline (spec 11.1 steps 2-7, then 11.2), so by the time the first stage
executes, BlogWatcher already tracks exactly the YAML's sources. A scheduled
Agent Engine invocation has none of that: something inside the sequence has to
do it, or the deployed run scans a source list that nobody ever populated.

### Why it is off by default

Running it locally would reconcile twice per run -- once from the CLI and once
from the stage. The second pass is a no-op (the plan comes back empty and
`upsert_sources` rewrites identical rows), so the risk is not corruption, it is
two subprocess round-trips and a confusing pair of log lines. `build_root_agent`
therefore takes `sync_sources: bool = False`; the deployed entrypoint passes
`True`, the CLI passes nothing. One assembled pipeline, two honest callers.

### What else the missing CLI has to be replaced with

Two of spec 11.1's preconditions are the CLI's today and have no other home in
a deployed run, so this stage owns them when it is enabled:

- **Migrations (step 6).** `upgrade_to_head` is idempotent and, on the first
  deploy, is the only thing that turns the empty file `PullStateAgent` did not
  find into a schema. Off with `ensure_schema=False`.
- **The `runs` row (step 7).** Every stage resolves its run through
  `state["run_id"]`, which locally is seeded into the ADK session before the
  first event. When session state has none -- which is exactly the deployed
  case, since Cloud Scheduler sends a bare query -- this stage creates the row
  and publishes the id. When one is already there it is left alone, so a CLI
  run that somehow enabled this stage still gets a single run record.

Writes `state["source_sync"]`, a flat count summary, and `state["run_id"]` when
it had to create the run.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from pydantic import PrivateAttr

from blogbrief.blogwatcher.client import BlogWatcherClient
from blogbrief.blogwatcher.repository import BlogWatcherRepository
from blogbrief.blogwatcher.schema import validate_blogwatcher_schema
from blogbrief.db.migrations import upgrade_to_head
from blogbrief.errors import BlogBriefError
from blogbrief.ingestion import runs as run_records
from blogbrief.ingestion import sources as source_sync
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.logging_config import get_logger, set_run_id
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.base import IngestionStageAgent

_logger = get_logger("sub_agents.sync_sources")

DEFAULT_AGENT_NAME = "sync_sources"


class SyncSourcesAgent(IngestionStageAgent):
    """Reconciles YAML sources into `sources` and BlogWatcher (spec 11.2)."""

    _client: Any = PrivateAttr(default=None)
    _repository: Any = PrivateAttr(default=None)
    _ensure_schema: bool = PrivateAttr(default=True)

    def __init__(
        self,
        *,
        deps: IngestionDependencies,
        name: str = DEFAULT_AGENT_NAME,
        client: Any | None = None,
        repository: Any | None = None,
        ensure_schema: bool = True,
    ) -> None:
        """
        Args:
            deps: M3's dependency bundle (config, ingestion adapter, sessions).
            client: The BlogWatcher subprocess client. Built from configuration
                when omitted. Reconciliation is deliberately absent from the
                `IngestionAdapter` protocol (spec 3.3 -- a feed-based backend
                would have nothing to reconcile), so this stage cannot reach it
                through `deps.adapter` and takes its own seam instead.
            repository: The read-only BlogWatcher repository, likewise.
            ensure_schema: Run Alembic migrations first (spec 11.1 step 6).
                On for the deployed path, which has no CLI to have done it.
        """
        super().__init__(deps=deps, name=name)
        self._client = client
        self._repository = repository
        self._ensure_schema = ensure_schema

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        config = self.deps.config

        if self._ensure_schema:
            await asyncio.to_thread(upgrade_to_head, config.paths.application_database)

        run_id, created_run = await asyncio.to_thread(self._resolve_run, state)
        set_run_id(run_id)

        _logger.info(
            "source sync stage starting: %d configured source(s), run %s (%s)",
            len(config.sources),
            run_id,
            "created here" if created_run else "from session state",
        )

        work = self._with_heartbeat(ctx, asyncio.to_thread(self._reconcile))
        try:
            async for beat in work:
                yield beat
        except BlogBriefError as exc:
            self._fail_run(run_id, exc)
            _logger.error("source sync stage failed: %s", exc.message)
            raise
        outcome = work.result

        summary = outcome.summary()
        _logger.info(
            "source sync stage finished: sources +%d/~%d/-%d, blogwatcher +%d/-%d/~%d "
            "(%d unchanged)",
            summary["sources_inserted"],
            summary["sources_updated"],
            summary["sources_retired"],
            summary["blogwatcher_added"],
            summary["blogwatcher_removed"],
            summary["blogwatcher_replaced"],
            summary["blogwatcher_unchanged"],
        )

        state_delta: dict[str, Any] = {state_keys.SOURCE_SYNC: summary}
        if created_run:
            state_delta[state_keys.RUN_ID] = run_id

        yield self._event(
            ctx,
            text=(
                f"Reconciled {len(config.sources)} configured source(s): "
                f"{summary['blogwatcher_added']} added, "
                f"{summary['blogwatcher_removed']} removed, "
                f"{summary['blogwatcher_replaced']} replaced in BlogWatcher."
            ),
            state_delta=state_delta,
        )

    def _resolve_run(self, state: dict[str, Any]) -> tuple[str, bool]:
        """Return `(run_id, created)`, starting a run only when there is none."""
        existing = state.get(state_keys.RUN_ID)
        if isinstance(existing, str) and existing:
            return existing, False
        with self.deps.session_scope() as session:
            record = run_records.start_run(
                session, config_hash=run_records.effective_config_hash(self.deps.config)
            )
            return record.id, True

    def _reconcile(self) -> source_sync.SourceSyncOutcome:
        """The blocking half: SQLite writes plus BlogWatcher subprocesses."""
        with self.deps.session_scope() as session:
            return source_sync.reconcile_sources(
                self.deps.config,
                session=session,
                client=self._blogwatcher_client(),
                repository=self._blogwatcher_repository(),
            )

    def _blogwatcher_client(self) -> Any:
        config = self.deps.config
        if self._client is None:
            self._client = BlogWatcherClient(
                config.paths.blogwatcher_binary,
                config.paths.blogwatcher_database,
                timeout_seconds=config.processing.request_timeout_seconds,
            )
        return self._client

    def _blogwatcher_repository(self) -> Any:
        """The read side, schema-checked exactly once (spec 8.3).

        The CLI validates the BlogWatcher schema as a precondition
        (`_open_blogwatcher_repository`); with no CLI there, this stage is the
        only thing standing between a BlogWatcher upgrade and a pipeline that
        misreads its tables.
        """
        config = self.deps.config
        if self._repository is None:
            validate_blogwatcher_schema(
                config.paths.blogwatcher_database,
                application_database_path=config.paths.application_database,
                version_resolver=self._blogwatcher_client().version,
            )
            self._repository = BlogWatcherRepository(config.paths.blogwatcher_database)
        return self._repository


__all__ = ["DEFAULT_AGENT_NAME", "SyncSourcesAgent"]
