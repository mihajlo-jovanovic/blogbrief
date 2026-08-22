"""ADK stage agents (IMPLEMENTATION_PLAN §3, §6).

Each deterministic pipeline stage is a custom `google.adk.agents.BaseAgent`
subclass overriding `_run_async_impl(ctx)`. The agents are thin: they read a
few small scalars from `ctx.session.state`, call into the pure service layer
(`blogbrief.ingestion`, `blogbrief.content`, `blogbrief.llm`), write IDs and
counts back to session state via `EventActions(state_delta=...)`, and log
run-scoped progress.

Article bodies never enter session state -- they live in SQLite and are
addressed by ID (plan §3 rule 3, spec 3.4).

Milestone 3 shipped the two ingestion stages, Milestone 4 the content stage,
and Milestone 5 the three LLM stages (spec 11.8, 11.11, 11.14). Two of those
are `BaseAgent` drivers because they fan out over N model calls, which a
`SequentialAgent` sub-agent cannot do on its own -- see
`classify.ClassifyPreviewsAgent`'s docstring. Synthesis is one call per report
and is therefore a real `LlmAgent`, built by `build_synthesize_agent`.

Milestone 6 added the two deterministic tail stages -- selection (spec
11.12-11.13) and rendering (spec 11.15) -- and `blogbrief.agent.build_root_agent`
assembles all eight into plan §3's `SequentialAgent`.

Milestone 7 added the three stages that exist only in a *deployed* run:
`PullStateAgent`/`PushStateAgent` (plan §4.2's GCS-synced SQLite) and
`SyncSourcesAgent` (spec 11.2, which locally runs from the CLI instead).

Since 2026-08-22 a stage yields one *output* event and, while its work is
outstanding, a keep-alive `<stage>_heartbeat` event every
`processing.heartbeat_interval_seconds`. The heartbeats are inert -- ADK never
appends them to the session -- and exist because a stage that emits nothing for
longer than the response stream's idle tolerance gets its socket closed out
from under it. `base.with_heartbeat` carries the evidence. The synthesis `LlmAgent` is ADK's
code and has no `yield` of its own, so it is wrapped in a
`base.HeartbeatingAgent` (`build_synthesize_stage`) that drives it and beats in
the gaps.
"""

from __future__ import annotations

from blogbrief.sub_agents.blogwatcher_scan import BlogWatcherScanAgent
from blogbrief.sub_agents.candidate_discovery import CandidateDiscoveryAgent
from blogbrief.sub_agents.classify import ClassifyPreviewsAgent
from blogbrief.sub_agents.fetch_extract import FetchExtractAgent
from blogbrief.sub_agents.rank_select import RankSelectAgent
from blogbrief.sub_agents.render_report import RenderReportAgent
from blogbrief.sub_agents.state_sync import PullStateAgent, PushStateAgent
from blogbrief.sub_agents.summarize import SummarizeArticlesAgent
from blogbrief.sub_agents.sync_sources import SyncSourcesAgent
from blogbrief.sub_agents.synthesize import build_synthesize_agent, build_synthesize_stage

__all__ = [
    "BlogWatcherScanAgent",
    "CandidateDiscoveryAgent",
    "ClassifyPreviewsAgent",
    "FetchExtractAgent",
    "PullStateAgent",
    "PushStateAgent",
    "RankSelectAgent",
    "RenderReportAgent",
    "SummarizeArticlesAgent",
    "SyncSourcesAgent",
    "build_synthesize_agent",
    "build_synthesize_stage",
]
