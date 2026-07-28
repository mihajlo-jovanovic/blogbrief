"""Integration tests for `SyncSourcesAgent` (spec 11.2, plan §3, M7).

The reconciliation algorithm itself is covered exhaustively in
`tests/unit/test_blogwatcher_sync.py` without a subprocess. What is under test
here is the thing M7 added: the stage that performs it *inside* the pipeline,
because a deployed run has no CLI in front of it -- and therefore also owns the
two spec 11.1 preconditions the CLI used to own, migrations and the `runs` row.

BlogWatcher is a recording fake: `execute_plan` only ever calls `add` and
`remove` on the client, so the real binary is not needed to prove the stage
drives it correctly.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from google.adk.runners import InMemoryRunner
from google.genai import types as genai_types
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from blogbrief import constants
from blogbrief.blogwatcher.repository import BlogWatcherArticle, BlogWatcherBlog
from blogbrief.config import Config
from blogbrief.db.models import Run as RunRow
from blogbrief.db.models import Source as SourceRow
from blogbrief.errors import BlogWatcherSyncError
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.sync_sources import SyncSourcesAgent
from tests.conftest import make_config

APP_NAME = "blogbrief_m7_sync_sources"
USER_ID = "test-user"

SOURCES = [
    {"id": "alpha", "name": "Alpha", "url": "https://alpha.invalid/"},
    {"id": "beta", "name": "Beta", "url": "https://beta.invalid/posts/"},
]


@dataclass
class FakeClient:
    """Records what `execute_plan` asked BlogWatcher to do."""

    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    fail_add: bool = False

    def add(self, name: str, url: str, **kwargs: Any) -> Any:
        if self.fail_add:
            raise BlogWatcherSyncError(f"simulated failure adding {name}")
        self.added.append(name)
        return None

    def remove(self, name: str) -> Any:
        self.removed.append(name)
        return None

    def version(self) -> str:  # pragma: no cover - only used in error messages
        return "test"


@dataclass
class FakeRepository:
    """What BlogWatcher currently tracks."""

    blogs: list[BlogWatcherBlog] = field(default_factory=list)

    def list_sources(self) -> list[BlogWatcherBlog]:
        return list(self.blogs)


@dataclass
class NullAdapter:
    def scan(self, **kwargs: Any) -> Any:  # pragma: no cover - never called
        raise AssertionError("the sync stage must not run a scan")

    def list_articles(self) -> list[BlogWatcherArticle]:  # pragma: no cover
        return []


@dataclass
class Harness:
    config: Config
    deps: IngestionDependencies
    session_factory: Callable[[], Session]
    client: FakeClient
    repository: FakeRepository

    def agent(self, **kwargs: Any) -> SyncSourcesAgent:
        kwargs.setdefault("client", self.client)
        kwargs.setdefault("repository", self.repository)
        # The database the fixture hands over is already migrated; a test that
        # wants the migration path says so explicitly.
        kwargs.setdefault("ensure_schema", False)
        return SyncSourcesAgent(deps=self.deps, **kwargs)


@pytest.fixture
def harness(tmp_path: Path, application_engine: Engine) -> Harness:
    config = make_config(tmp_path, sources=SOURCES)
    factory = sessionmaker(bind=application_engine, expire_on_commit=False)
    return Harness(
        config=config,
        deps=IngestionDependencies(
            config=config, adapter=NullAdapter(), session_factory=factory
        ),
        session_factory=factory,
        client=FakeClient(),
        repository=FakeRepository(),
    )


def drive(agent: Any, *, initial_state: dict[str, Any] | None = None) -> dict[str, Any]:
    return asyncio.run(_drive(agent, initial_state or {}))


async def _drive(agent: Any, initial_state: dict[str, Any]) -> dict[str, Any]:
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id="s1", state=initial_state
    )
    message = genai_types.Content(role="user", parts=[genai_types.Part(text="sync")])
    async for _event in runner.run_async(
        user_id=USER_ID, session_id="s1", new_message=message
    ):
        pass
    session = await runner.session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id="s1"
    )
    return dict(session.state) if session is not None else {}


def test_the_stage_adds_every_configured_source_to_blogwatcher(
    harness: Harness,
) -> None:
    state = drive(harness.agent(), initial_state={state_keys.RUN_ID: seed(harness)})

    assert sorted(harness.client.added) == ["Alpha", "Beta"]
    assert state[state_keys.SOURCE_SYNC]["blogwatcher_added"] == 2


def test_the_stage_upserts_the_application_sources_table(harness: Harness) -> None:
    """Spec 11.2's first write, which the CLI used to be the only caller of."""
    state = drive(harness.agent(), initial_state={state_keys.RUN_ID: seed(harness)})

    with harness.session_factory() as session:
        ids = sorted(row.id for row in session.scalars(select(SourceRow)))
    assert ids == ["alpha", "beta"]
    assert state[state_keys.SOURCE_SYNC]["sources_inserted"] == 2


def test_an_already_synced_source_list_is_a_no_op(harness: Harness) -> None:
    harness.repository.blogs = [
        BlogWatcherBlog(
            id=1,
            name="Alpha",
            url="https://alpha.invalid/",
            feed_url=None,
            scrape_selector=None,
            user_agent=None,
            last_scanned=None,
        ),
        BlogWatcherBlog(
            id=2,
            name="Beta",
            url="https://beta.invalid/posts/",
            feed_url=None,
            scrape_selector=None,
            user_agent=None,
            last_scanned=None,
        ),
    ]

    state = drive(harness.agent(), initial_state={state_keys.RUN_ID: seed(harness)})

    assert harness.client.added == []
    assert harness.client.removed == []
    assert state[state_keys.SOURCE_SYNC]["blogwatcher_unchanged"] == 2


def test_a_blogwatcher_failure_fails_the_run(harness: Harness) -> None:
    """`run` must abort before the scan when reconciliation fails (spec 11.2)."""
    harness.client.fail_add = True
    run_id = seed(harness)

    with pytest.raises(BlogWatcherSyncError):
        drive(harness.agent(), initial_state={state_keys.RUN_ID: run_id})

    with harness.session_factory() as session:
        run = session.get(RunRow, run_id)
        assert run is not None
        assert run.status == constants.RUN_STATUS_FAILED


def test_the_stage_creates_the_run_record_when_session_state_has_none(
    harness: Harness,
) -> None:
    """The deployed case: Cloud Scheduler sends a bare query, no `run_id`."""
    state = drive(harness.agent())

    run_id = state[state_keys.RUN_ID]
    assert isinstance(run_id, str) and run_id
    with harness.session_factory() as session:
        run = session.get(RunRow, run_id)
        assert run is not None
        assert run.status == constants.RUN_STATUS_RUNNING


def test_the_stage_reuses_a_run_the_caller_already_created(harness: Harness) -> None:
    """A CLI-driven run must still produce exactly one `runs` row."""
    run_id = seed(harness)

    state = drive(harness.agent(), initial_state={state_keys.RUN_ID: run_id})

    assert state[state_keys.RUN_ID] == run_id
    with harness.session_factory() as session:
        assert session.scalar(select(func.count()).select_from(RunRow)) == 1


def test_ensure_schema_migrates_a_database_that_does_not_exist_yet(
    tmp_path: Path,
) -> None:
    """First deploy: `PullStateAgent` found no object, so there is no schema."""
    config = make_config(tmp_path, sources=SOURCES)
    database = Path(config.paths.application_database)
    assert not database.exists()

    from blogbrief.db.engine import create_application_engine

    # The engine is created *before* the migration, exactly as the deployed
    # path does it (dependencies are built when the agent is assembled).
    engine = create_application_engine(database)
    try:
        deps = IngestionDependencies(
            config=config,
            adapter=NullAdapter(),
            session_factory=sessionmaker(bind=engine, expire_on_commit=False),
        )
        agent = SyncSourcesAgent(
            deps=deps,
            client=FakeClient(),
            repository=FakeRepository(),
            ensure_schema=True,
        )
        state = drive(agent)
    finally:
        engine.dispose()

    assert database.exists()
    assert state[state_keys.SOURCE_SYNC]["sources_inserted"] == 2


def seed(harness: Harness) -> str:
    """Open a `running` run the way `blogbrief run` does (spec 11.1 step 7)."""
    from blogbrief.ingestion.runs import effective_config_hash, start_run

    with harness.session_factory() as session:
        run = start_run(session, config_hash=effective_config_hash(harness.config))
        session.commit()
        return run.id
