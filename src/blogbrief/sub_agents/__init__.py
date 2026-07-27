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

The `root_agent` that assembles the whole sequence arrives in M6.
"""

from __future__ import annotations

from blogbrief.sub_agents.blogwatcher_scan import BlogWatcherScanAgent
from blogbrief.sub_agents.candidate_discovery import CandidateDiscoveryAgent
from blogbrief.sub_agents.classify import ClassifyPreviewsAgent
from blogbrief.sub_agents.fetch_extract import FetchExtractAgent
from blogbrief.sub_agents.summarize import SummarizeArticlesAgent
from blogbrief.sub_agents.synthesize import build_synthesize_agent

__all__ = [
    "BlogWatcherScanAgent",
    "CandidateDiscoveryAgent",
    "ClassifyPreviewsAgent",
    "FetchExtractAgent",
    "SummarizeArticlesAgent",
    "build_synthesize_agent",
]
