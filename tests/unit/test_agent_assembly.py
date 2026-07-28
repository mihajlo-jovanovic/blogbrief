"""What `build_root_agent` puts in the sequence, and in what order (M7).

M6's smoke test proves the assembled pipeline *runs*; these tests are about the
two questions M7 introduced, both of which are answered at assembly time and
neither of which needs a `Runner`:

1. Do the deployed-only stages appear exactly when their switch is on, and at
   the right end of the sequence? Ordering is not cosmetic -- the pull has to
   precede anything that opens a database, and the push has to follow the
   render, which is what closes out the `runs` row (spec 11.15 step 6).
2. Does the synthesis `LlmAgent` carry the request timeout it spent M6 without?
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import sessionmaker

from blogbrief.agent import build_root_agent
from blogbrief.blogwatcher.repository import BlogWatcherArticle
from blogbrief.config import Config
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.llm.fake import FakeLlm
from tests.llm_helpers import make_llm_config

LOCAL_STAGES = [
    "blogwatcher_scan",
    "candidate_discovery",
    "classify",
    "fetch_extract",
    "summarize_articles",
    "rank_select",
    "synthesize",
    "render_report",
]


@dataclass
class NullAdapter:
    """Assembly never scans; this only satisfies the dependency bundle."""

    def scan(self, **kwargs: Any) -> Any:  # pragma: no cover - never called
        raise AssertionError("assembly must not run a scan")

    def list_articles(self) -> list[BlogWatcherArticle]:  # pragma: no cover
        return []


def make_deps(config: Config) -> IngestionDependencies:
    """A bundle with a session factory that is never opened."""
    return IngestionDependencies(
        config=config,
        adapter=NullAdapter(),
        session_factory=sessionmaker(),
    )


def stage_names(agent: Any) -> list[str]:
    return [sub_agent.name for sub_agent in agent.sub_agents]


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return make_llm_config(tmp_path)


def test_the_local_pipeline_is_exactly_m6s_eight_stages(config: Config) -> None:
    agent = build_root_agent(deps=make_deps(config), model=FakeLlm())
    assert stage_names(agent) == LOCAL_STAGES


def test_configuring_a_bucket_brackets_the_pipeline_with_the_sync_stages(
    tmp_path: Path,
) -> None:
    config = make_llm_config(tmp_path, gcs={"bucket": "blogbrief-state"})
    agent = build_root_agent(deps=make_deps(config), model=FakeLlm())
    assert stage_names(agent) == ["pull_state", *LOCAL_STAGES, "push_state"]


def test_the_pull_runs_first_and_the_push_runs_after_the_render(
    tmp_path: Path,
) -> None:
    config = make_llm_config(tmp_path, gcs={"bucket": "b"})
    names = stage_names(build_root_agent(deps=make_deps(config), model=FakeLlm()))
    assert names[0] == "pull_state"
    assert names[-2:] == ["render_report", "push_state"]


def test_an_empty_gcs_section_is_still_local_mode(tmp_path: Path) -> None:
    """`gcs:` present but `bucket:` unset must not enable the sync."""
    config = make_llm_config(tmp_path, gcs={})
    assert stage_names(build_root_agent(deps=make_deps(config), model=FakeLlm())) == (
        LOCAL_STAGES
    )


def test_sync_sources_inserts_the_reconciliation_stage_before_the_scan(
    config: Config,
) -> None:
    agent = build_root_agent(deps=make_deps(config), model=FakeLlm(), sync_sources=True)
    assert stage_names(agent) == ["sync_sources", *LOCAL_STAGES]


def test_sync_sources_is_off_by_default_so_the_cli_does_not_sync_twice(
    config: Config,
) -> None:
    assert "sync_sources" not in stage_names(
        build_root_agent(deps=make_deps(config), model=FakeLlm())
    )


def test_the_deployed_shape_is_pull_sync_then_the_pipeline_then_push(
    tmp_path: Path,
) -> None:
    config = make_llm_config(tmp_path, gcs={"bucket": "b"})
    agent = build_root_agent(deps=make_deps(config), model=FakeLlm(), sync_sources=True)
    assert stage_names(agent) == [
        "pull_state",
        "sync_sources",
        *LOCAL_STAGES,
        "push_state",
    ]


def test_an_injected_storage_client_reaches_both_sync_stages(tmp_path: Path) -> None:
    """The `fetcher:`-shaped seam, so a test never builds a real GCS client."""
    config = make_llm_config(tmp_path, gcs={"bucket": "b"})
    sentinel = object()
    agent = build_root_agent(
        deps=make_deps(config), model=FakeLlm(), storage_client=sentinel  # type: ignore[arg-type]
    )
    pull, push = agent.sub_agents[0], agent.sub_agents[-1]
    assert pull._storage() is sentinel
    assert push._storage() is sentinel


# ---------------------------------------------------------------------------
# The synthesis timeout (M6's known gap)
# ---------------------------------------------------------------------------


def synthesis_agent(agent: Any) -> Any:
    return next(sub for sub in agent.sub_agents if sub.name == "synthesize")


def test_the_synthesis_agent_carries_the_configured_timeout(config: Config) -> None:
    """`llm.request_timeout_seconds` reaches the one LLM call ADK makes for us."""
    agent = build_root_agent(deps=make_deps(config), model=FakeLlm())
    http_options = synthesis_agent(agent).generate_content_config.http_options
    assert http_options is not None
    # HttpOptions.timeout is milliseconds; the config field is seconds.
    assert http_options.timeout == config.llm.request_timeout_seconds * 1000


def test_the_synthesis_timeout_follows_the_configured_value(tmp_path: Path) -> None:
    config = make_llm_config(
        tmp_path,
        llm={
            "provider": "google",
            "classification_model": "gemini-2.5-pro",
            "summarization_model": "gemini-2.5-pro",
            "synthesis_model": "gemini-2.5-pro",
            "request_timeout_seconds": 45,
        },
    )
    agent = build_root_agent(deps=make_deps(config), model=FakeLlm())
    assert synthesis_agent(agent).generate_content_config.http_options.timeout == 45_000


def test_the_synthesis_agent_still_carries_the_temperature(config: Config) -> None:
    """The timeout was added to an existing config object, not instead of it."""
    agent = build_root_agent(deps=make_deps(config), model=FakeLlm())
    assert synthesis_agent(agent).generate_content_config.temperature == (
        config.llm.temperature
    )
