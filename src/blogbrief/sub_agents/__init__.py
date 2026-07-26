"""ADK stage agents (IMPLEMENTATION_PLAN §3, §6).

Each deterministic pipeline stage is a custom `google.adk.agents.BaseAgent`
subclass overriding `_run_async_impl(ctx)`. The agents are thin: they read a
few small scalars from `ctx.session.state`, call into the pure service layer
(`blogbrief.ingestion` and friends), write IDs and counts back to session
state via `EventActions(state_delta=...)`, and log run-scoped progress.

Article bodies never enter session state -- they live in SQLite and are
addressed by ID (plan §3 rule 3, spec 3.4).

Milestone 3 ships the two ingestion stages; the rest of plan §3's sequence
(and the `root_agent` that assembles it) arrives in M4-M6.
"""

from __future__ import annotations

from blogbrief.sub_agents.blogwatcher_scan import BlogWatcherScanAgent
from blogbrief.sub_agents.candidate_discovery import CandidateDiscoveryAgent

__all__ = ["BlogWatcherScanAgent", "CandidateDiscoveryAgent"]
