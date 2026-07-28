"""Spec 11.2's source reconciliation, in one place (spec 8.4, 11.2).

Reconciliation is two writes in a fixed order -- the application `sources`
table first, then BlogWatcher's own source list -- and until M7 it lived
entirely in `cli.py`, shared by `blogbrief sync` and `blogbrief run`. The
deployed pipeline has no CLI in front of it (plan §3 lists `SyncSourcesAgent`
as a pipeline stage for exactly that reason), so the logic moved here and both
callers now use it:

    cli.sync / cli.run          -> build_sync_plan + apply_sync_plan
    sub_agents.SyncSourcesAgent -> reconcile_sources (both, plus the read)

The order is spec 11.2's and is not negotiable: `sources` first, BlogWatcher
second, and a failure in either aborts before any scan. The split into
"build the plan" and "apply the plan" exists because `sync --dry-run` has to
print a plan it must not apply (spec 8.4).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from blogbrief.blogwatcher.repository import BlogWatcherBlog
from blogbrief.blogwatcher.sync import (
    SyncPlan,
    SyncResult,
    build_desired_sources,
    disabled_canonical_urls,
    execute_plan,
    plan_sync,
)
from blogbrief.config import Config
from blogbrief.db.repositories import SourceUpsertResult, upsert_sources


@dataclass(frozen=True)
class SourceSyncOutcome:
    """Everything one reconciliation did, for printing and for logging."""

    plan: SyncPlan
    upsert: SourceUpsertResult
    result: SyncResult

    def summary(self) -> dict[str, Any]:
        """A flat, JSON-safe count summary for session state (plan §3 rule 3)."""
        return {
            "sources_inserted": self.upsert.inserted,
            "sources_updated": self.upsert.updated,
            "sources_retired": self.upsert.retired,
            "blogwatcher_added": len(self.result.added),
            "blogwatcher_removed": len(self.result.removed),
            "blogwatcher_replaced": len(self.result.replaced),
            "blogwatcher_unchanged": self.result.unchanged,
        }


def build_sync_plan(config: Config, existing: Sequence[BlogWatcherBlog]) -> SyncPlan:
    """The plan `sync`, `sync --dry-run`, and `run` all compute identically."""
    return plan_sync(
        desired=build_desired_sources(config),
        existing=existing,
        disabled=disabled_canonical_urls(config),
        allowed_schemes=config.network.allowed_schemes,
    )


def apply_sync_plan(
    config: Config, plan: SyncPlan, *, session: Session, client: Any
) -> tuple[SourceUpsertResult, SyncResult]:
    """Apply a plan: the `sources` table first, then BlogWatcher (spec 11.2).

    The session is committed here, because the BlogWatcher half that follows
    spawns subprocesses and must not run inside an open write transaction on
    the application database.

    Args:
        config: The effective configuration; `sources` is upserted from it.
        plan: What `build_sync_plan` computed from the same configuration.
        session: An application-database session, committed by this function.
        client: The BlogWatcher subprocess client (`BlogWatcherClient`, or a
            stand-in in tests -- `execute_plan` only calls `add`/`remove`).
    """
    upsert = upsert_sources(session, config)
    session.commit()
    result = execute_plan(plan, client)
    return upsert, result


def reconcile_sources(
    config: Config, *, session: Session, client: Any, repository: Any
) -> SourceSyncOutcome:
    """Read BlogWatcher's sources, plan against the YAML, and apply.

    The whole of spec 11.2 in one call, for a caller that has no CLI to read
    the plan out of -- which is `SyncSourcesAgent` and nothing else, since the
    CLI needs the plan back so it can print it before applying it.
    """
    plan = build_sync_plan(config, repository.list_sources())
    upsert, result = apply_sync_plan(config, plan, session=session, client=client)
    return SourceSyncOutcome(plan=plan, upsert=upsert, result=result)


__all__ = [
    "SourceSyncOutcome",
    "apply_sync_plan",
    "build_sync_plan",
    "reconcile_sources",
]
