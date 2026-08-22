"""`root_agent`: the whole pipeline as one `SequentialAgent` (plan §3).

This module is the Agent Engine entrypoint (plan §6: "`agent.py` is what
deploys to Agent Engine") and the thing `blogbrief run` drives locally. Plan §3
sketches the sequence; this is that sketch, with the stages that exist:

    PullStateAgent            GCS -> local SQLite         (deployed only)
    SyncSourcesAgent          spec 11.2 reconciliation    (deployed only)
    BlogWatcherScanAgent      scan + read blogwatcher.db  -> candidate_ids
    CandidateDiscoveryAgent   spec 11.4/11.5 filter       -> to_classify_ids
    ClassifyPreviewsAgent     spec 11.8 preview scoring   -> to_fetch_ids
    FetchExtractAgent         spec 11.6-11.10             -> fetched_ids
    SummarizeArticlesAgent    spec 11.11 per-article      -> summary_ids
    RankSelectAgent           spec 11.12-11.13            -> selected_ids
    synthesize_stage          spec 11.14 one call         -> brief
      -> synthesize           the `LlmAgent`; the wrapper is its heartbeat
    RenderReportAgent         spec 11.15 Jinja2 + write   -> report_path
    PushStateAgent            local SQLite + report -> GCS (deployed only)

### The two ends of the sequence exist only when deployed

The eight middle stages are the same objects in both modes. The three that
bracket them are the difference between "a developer's laptop, which keeps its
SQLite on disk and has a CLI in front of the pipeline" and "an ephemeral,
request-scoped Agent Engine container, which has neither":

- **`PullStateAgent` / `PushStateAgent`** (plan §4.2) are constructed only when
  `gcs.bucket` is configured. Not gated at runtime -- *absent*, so a local run
  never imports `google.cloud.storage` and never looks for credentials. The
  push is also handed `deps.dispose_connections` as its `before_checkpoint`
  hook: it is not an ingestion stage and holds no dependency bundle of its own,
  and a checkpoint taken while the pipeline's connections still hold a lock on
  the database folds nothing in (`state_sync`, 2026-08-22). Assembly is the
  seam because both paths go through here -- a local `blogbrief run` against a
  configured bucket has exactly the same live pool as the deployed container.
- **`SyncSourcesAgent`** (plan §3) is constructed only when `sync_sources=True`,
  which the deployed entrypoint passes and `blogbrief run` does not: the CLI
  already reconciles before it drives the pipeline, and doing it twice would
  buy nothing but a second round of subprocesses.

Ordering is load-bearing at both ends. The pull must precede everything that
opens a database; the push must follow `RenderReportAgent`, which finalizes the
`runs` row (spec 11.15 step 6), so what gets uploaded is a closed-out database.

### `SequentialAgent` is deprecated and kept on purpose

`google-adk==2.5.0` decorates `SequentialAgent` with `@deprecated(...)` in
favour of a new `Workflow` construct, and its own deprecation text says
"Workflow cannot yet be used as an LlmAgent sub-agent". This sequence has an
`LlmAgent` sub-agent (synthesis), so migrating now is not possible. Plan §3's
"Verified ADK facts" already made that call; `_sequential_agent` below suppresses
the `DeprecationWarning` at the one construction site rather than letting every
run and every test emit it, so the suppression is a decision recorded in code
instead of noise nobody reads.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from datetime import date
from typing import Any

from google.adk.agents import BaseAgent, SequentialAgent
from google.adk.models.base_llm import BaseLlm

from blogbrief.config import Config, load_config, resolve_config_path
from blogbrief.content import acquisition
from blogbrief.content.fetcher import ArticleFetcher
from blogbrief.ingestion.dependencies import IngestionDependencies, build_ingestion_dependencies
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.blogwatcher_scan import BlogWatcherScanAgent
from blogbrief.sub_agents.candidate_discovery import CandidateDiscoveryAgent
from blogbrief.sub_agents.classify import ClassifyPreviewsAgent
from blogbrief.sub_agents.fetch_extract import FetchExtractAgent
from blogbrief.sub_agents.rank_select import RankSelectAgent
from blogbrief.sub_agents.render_report import RenderReportAgent
from blogbrief.sub_agents.state_sync import PullStateAgent, PushStateAgent, StorageClient
from blogbrief.sub_agents.summarize import SummarizeArticlesAgent
from blogbrief.sub_agents.sync_sources import SyncSourcesAgent
from blogbrief.sub_agents.synthesize import build_synthesize_stage

DEFAULT_AGENT_NAME = "blogbrief"


def _sequential_agent(*, name: str, sub_agents: Sequence[BaseAgent]) -> SequentialAgent:
    """Construct the deprecated-but-required `SequentialAgent` (see module docs)."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*SequentialAgent is deprecated.*",
            category=DeprecationWarning,
        )
        return SequentialAgent(name=name, sub_agents=list(sub_agents))


def build_root_agent(
    *,
    deps: IngestionDependencies,
    name: str = DEFAULT_AGENT_NAME,
    model: str | BaseLlm | None = None,
    classification_model: str | BaseLlm | None = None,
    summarization_model: str | BaseLlm | None = None,
    synthesis_model: str | BaseLlm | None = None,
    fetcher: ArticleFetcher | None = None,
    storage_client: StorageClient | None = None,
    force: bool = False,
    since: date | None = None,
    report_date: date | None = None,
    sync_sources: bool = False,
) -> SequentialAgent:
    """Assemble plan §3's pipeline.

    Args:
        deps: The dependency bundle -- effective configuration, the ingestion
            adapter (spec 3.3), and the application-database session factory.
        model: One model for all three LLM stages, overriding the configured
            per-stage models. This is the seam the offline tests and the first
            vertical slice (plan §7) use: pass a `blogbrief.llm.FakeLlm` and the
            whole pipeline runs with no provider account.
        classification_model: Per-stage override, taking precedence over `model`.
        summarization_model: Per-stage override.
        synthesis_model: Per-stage override.
        fetcher: The HTTP seam. When omitted, the content stage builds one from
            configuration per invocation and closes it again.
        storage_client: The GCS seam, mirroring `fetcher`. Ignored unless
            `gcs.bucket` is configured; when omitted, the sync stages build a
            real `google.cloud.storage` client on first use.
        sync_sources: Include `SyncSourcesAgent` (spec 11.2) as the first
            pipeline stage. False for `blogbrief run`, which reconciles before
            it drives the pipeline; True for the deployed entrypoint, which has
            no CLI to have done so.
        force: Default for spec 14.3's `--force`. Session state
            (`state["force"]`) overrides it per invocation, so one assembled
            agent serves differently-flagged runs.
        since: Default for spec 14.3's `--since`, overridable the same way.
        report_date: Overrides "today in UTC" for the report's date and
            filename, and for the selection stage's notion of which reports
            count as earlier than this one. Both stages receive it, because
            they have to agree.

    Raises:
        LLMConfigurationError: no synthesis model is configured or supplied.
            The synthesis stage is a real `LlmAgent`, whose `model` is a
            constructor field rather than something resolved per call, so this
            one cannot be deferred to the first call the way the other two are.
    """
    config = deps.config
    stages: list[BaseAgent] = []

    if config.gcs.enabled:
        stages.append(PullStateAgent(config=config, client=storage_client))
    if sync_sources:
        stages.append(SyncSourcesAgent(deps=deps))

    stages.extend(
        [
            BlogWatcherScanAgent(deps=deps),
            CandidateDiscoveryAgent(deps=deps, force=force, since=since),
            ClassifyPreviewsAgent(deps=deps, model=classification_model or model),
            # With the classify stage ahead of it, the content stage reads the
            # articles spec 11.8 admitted and leaves `discovered` ones alone.
            FetchExtractAgent(
                deps=deps,
                fetcher=fetcher,
                input_key=state_keys.TO_FETCH_IDS,
                eligible_states=acquisition.CLASSIFIED_ELIGIBLE_STATES,
            ),
            SummarizeArticlesAgent(deps=deps, model=summarization_model or model),
            # Both stages get the *same* `report_date`: selection asks which
            # articles an earlier report already claimed, and rendering decides
            # which report is replaced. Disagreeing dates would make a same-day
            # rerun demote its own report (see `scoring.selection`).
            RankSelectAgent(deps=deps, force=force, report_date=report_date),
            # The one stage that is ADK's code rather than ours, and so the
            # one that cannot yield its own keep-alive: `build_synthesize_stage`
            # wraps the `LlmAgent` in the pump that can (`synthesize.py`,
            # 2026-08-22). The sub-agent is `synthesize_stage`; the events it
            # passes through are still authored `synthesize`.
            build_synthesize_stage(deps=deps, model=synthesis_model or model),
            # Given the storage seam so it can persist the report the moment it
            # is written, rather than leaving the run's one irreplaceable
            # artifact to the trailing push (state_sync docstring, 2026-08-14).
            RenderReportAgent(
                deps=deps, report_date=report_date, storage_client=storage_client
            ),
        ]
    )

    if config.gcs.enabled:
        stages.append(
            PushStateAgent(
                config=config,
                client=storage_client,
                # The push checkpoints the databases it is about to upload, and
                # a checkpoint folds nothing in while any other connection is
                # open -- which the pipeline's own SQLAlchemy pool is, right up
                # to the end of the run. This is the only place that holds both
                # the push stage and the dependency bundle, so it is where the
                # two are introduced (see `state_sync`, 2026-08-22).
                before_checkpoint=deps.dispose_connections,
            )
        )

    return _sequential_agent(name=name, sub_agents=stages)


def build_root_agent_from_config(config: Config, **kwargs: Any) -> SequentialAgent:
    """`build_root_agent` with production dependencies built from `config`.

    The engine it creates is owned by the process, not by the agent: a local
    run disposes of it when the command ends, and a deployed one lives as long
    as the container does.
    """
    return build_root_agent(deps=build_ingestion_dependencies(config), **kwargs)


def __getattr__(name: str) -> Any:
    """Build `root_agent` on first access (PEP 562).

    Agent Engine and `adk deploy agent_engine` locate the entrypoint by reading
    `module.root_agent`, so the attribute has to exist -- but building it
    eagerly at import time would make *importing this module* require a valid
    `config/sources.yaml` with three model names in it. Deferring the work to
    attribute access keeps `import blogbrief.agent` free of side effects while
    `from blogbrief.agent import root_agent` still returns a fully assembled
    pipeline.
    """
    if name == "root_agent":
        return build_root_agent_from_config(load_config(resolve_config_path(None)))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_AGENT_NAME",
    "build_root_agent",
    "build_root_agent_from_config",
]
