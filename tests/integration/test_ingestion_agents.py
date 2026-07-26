"""Integration tests for the M3 ADK stages (spec 11.3-11.5, plan §3).

Both agents are driven through a real ADK `Runner` with an
`InMemorySessionService`, a fake `IngestionAdapter`, a fixture BlogWatcher
database built from the pinned binary's real schema, and a real migrated
BlogBrief database. Nothing here touches the network: the fake adapter is
the seam spec 3.3 exists for, and the "scan" it performs is an INSERT into
the fixture database.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from google.adk.agents import SequentialAgent
from google.adk.runners import InMemoryRunner
from google.genai import types as genai_types
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from blogbrief import constants
from blogbrief.blogwatcher.repository import BlogWatcherArticle, BlogWatcherRepository
from blogbrief.config import Config
from blogbrief.content.acquisition import _adopt_redirect_target
from blogbrief.content.fetcher import FetchResult
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.repositories import upsert_sources
from blogbrief.errors import BlogBriefError, BlogWatcherProcessError
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.ingestion.runs import effective_config_hash, finalize_run, get_run, start_run
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.blogwatcher_scan import BlogWatcherScanAgent, scan_timeout_seconds
from blogbrief.sub_agents.candidate_discovery import CandidateDiscoveryAgent
from tests.conftest import create_blogwatcher_database, make_config

APP_NAME = "blogbrief_m3"
USER_ID = "test-user"

NOW = datetime.now(UTC)

_BLOGS = [
    {"id": 1, "name": "Alpha", "url": "https://alpha.example/"},
    {"id": 2, "name": "Beta", "url": "https://beta.example/posts/"},
]


def _iso(value: datetime) -> str:
    return value.isoformat()


# ---------------------------------------------------------------------------
# Fake ingestion backend (spec 3.3's replaceable-dependency seam)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FakeCommandResult:
    """Shaped like `blogwatcher.client.CommandResult`."""

    command: tuple[str, ...] = ("blogwatcher", "scan")
    exit_code: int = 0
    stdout: str = "Scanning 2 blog(s)...\nFound 0 new article(s) total!\n"
    stderr: str = ""
    duration_seconds: float = 0.25


@dataclass
class FakeIngestionAdapter:
    """An `IngestionAdapter` whose "scan" writes to a fixture database.

    Reads go through the *real* read-only repository (spec 8.3), so the
    stages are exercised against BlogWatcher's actual schema.
    """

    repository: BlogWatcherRepository
    result: FakeCommandResult = field(default_factory=FakeCommandResult)
    raises: Exception | None = None
    inserts: Sequence[dict[str, Any]] = ()
    calls: list[dict[str, Any]] = field(default_factory=list)

    def scan(
        self, *, workers: int | None = None, timeout_seconds: int | None = None
    ) -> FakeCommandResult:
        self.calls.append({"workers": workers, "timeout_seconds": timeout_seconds})
        if self.raises is not None:
            raise self.raises
        if self.inserts:
            _insert_articles(self.repository.database_path, self.inserts)
        return self.result

    def list_articles(self) -> list[BlogWatcherArticle]:
        return self.repository.list_articles()


def _insert_articles(database_path: Path, articles: Sequence[dict[str, Any]]) -> None:
    """Insert rows the way a real scan would: stamped as discovered *now*."""
    discovered_now = _iso(datetime.now(UTC))
    connection = sqlite3.connect(database_path)
    try:
        for article in articles:
            connection.execute(
                "INSERT INTO articles (id, blog_id, title, url, published_date, "
                "discovered_date, is_read) VALUES (:id, :blog_id, :title, :url, "
                ":published_date, :discovered_date, 0)",
                {"published_date": None, "discovered_date": discovered_now, **article},
            )
        connection.commit()
    finally:
        connection.close()


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


@dataclass
class Harness:
    config: Config
    deps: IngestionDependencies
    adapter: FakeIngestionAdapter
    session_factory: Callable[[], Session]

    def start_run(self, *, previous_success: bool = False) -> str:
        with self.session_factory() as session:
            upsert_sources(session, self.config)
            if previous_success:
                earlier = start_run(session, config_hash="earlier")
                finalize_run(session, earlier, status=constants.RUN_STATUS_SUCCEEDED)
            run = start_run(session, config_hash=effective_config_hash(self.config))
            session.commit()
            return run.id

    def succeed_run(self, run_id: str) -> None:
        with self.session_factory() as session:
            finalize_run(session, get_run(session, run_id), status=constants.RUN_STATUS_SUCCEEDED)
            session.commit()


@pytest.fixture
def harness(
    tmp_path: Path,
    application_engine: Engine,
    request: pytest.FixtureRequest,
) -> Harness:
    blogwatcher_db = create_blogwatcher_database(
        tmp_path / "blogwatcher.db",
        blogs=_BLOGS,
        articles=[
            {
                "id": 10,
                "blog_id": 1,
                "title": "Recent alpha post",
                "url": "https://alpha.example/recent",
                "published_date": _iso(NOW - timedelta(days=1)),
                "discovered_date": _iso(NOW - timedelta(minutes=1)),
            },
            {
                "id": 11,
                "blog_id": 1,
                "title": "Ancient alpha post",
                "url": "https://alpha.example/ancient",
                "published_date": _iso(NOW - timedelta(days=90)),
                "discovered_date": _iso(NOW - timedelta(minutes=1)),
            },
            {
                "id": 12,
                "blog_id": 2,
                "title": "Undated beta post",
                "url": "https://beta.example/posts/undated",
                "published_date": None,
                "discovered_date": _iso(NOW - timedelta(minutes=1)),
            },
        ],
    )
    config = make_config(
        tmp_path,
        sources=[
            {"id": "alpha", "name": "Alpha", "url": "https://alpha.example/"},
            {"id": "beta", "name": "Beta", "url": "https://beta.example/posts/"},
        ],
        processing={"blogwatcher_workers": 4, "request_timeout_seconds": 30},
    )
    adapter = FakeIngestionAdapter(repository=BlogWatcherRepository(blogwatcher_db))
    factory = sessionmaker(bind=application_engine, expire_on_commit=False)
    deps = IngestionDependencies(config=config, adapter=adapter, session_factory=factory)
    return Harness(config=config, deps=deps, adapter=adapter, session_factory=factory)


def _drive(agent: Any, *, initial_state: dict[str, Any], session_id: str) -> dict[str, Any]:
    """Run `agent` once through an ADK Runner and return the final state.

    Synchronous on purpose: `asyncio.run` keeps the suite free of a
    pytest-asyncio dependency, and each test drives exactly one invocation.
    """
    return asyncio.run(_drive_async(agent, initial_state=initial_state, session_id=session_id))


async def _drive_async(
    agent: Any, *, initial_state: dict[str, Any], session_id: str
) -> dict[str, Any]:
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id, state=initial_state
    )
    message = genai_types.Content(role="user", parts=[genai_types.Part(text="ingest")])

    authors: list[str] = []
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session_id, new_message=message
    ):
        authors.append(event.author or "?")

    session = await runner.session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id
    )
    assert session is not None
    state = dict(session.state)
    state["_authors"] = authors
    return state


def _ingestion_pipeline(harness: Harness, **discovery_kwargs: Any) -> SequentialAgent:
    """The M3 slice of plan §3's sequence, assembled for the test only.

    The real `root_agent` is M6's job; what matters here is that the two
    stages compose and that state written by the first reaches the second.
    """
    return SequentialAgent(
        name="m3_ingestion",
        sub_agents=[
            BlogWatcherScanAgent(deps=harness.deps),
            CandidateDiscoveryAgent(deps=harness.deps, **discovery_kwargs),
        ],
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_first_run_scans_discovers_and_persists(harness: Harness) -> None:
    run_id = harness.start_run()
    harness.adapter.inserts = [
        {
            "id": 13,
            "blog_id": 2,
            "title": "Freshly scanned",
            "url": "https://beta.example/posts/fresh",
            "published_date": _iso(NOW),
        },
        {
            "id": 14,
            "blog_id": 2,
            "title": "Freshly scanned but undated",
            "url": "https://beta.example/posts/fresh-undated",
        },
    ]

    state = _drive(
        _ingestion_pipeline(harness),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="first-run",
    )

    assert state["_authors"] == ["blogwatcher_scan", "candidate_discovery"]

    # The scan stage published BlogWatcher's own article IDs, including the
    # rows its scan created -- proving the database is read after the process
    # completes (spec 11.3).
    assert sorted(state[state_keys.CANDIDATE_IDS]) == [10, 11, 12, 13, 14]
    assert state[state_keys.SCAN]["exit_code"] == 0
    assert state[state_keys.SCAN]["article_count"] == 5
    assert harness.adapter.calls == [
        {"workers": 4, "timeout_seconds": scan_timeout_seconds(harness.config)}
    ]

    # Spec 11.4 on a first run: the ancient post falls outside the 7-day
    # backfill window, and the undated post that predates this scan is not
    # "discovered during the current run" -- but the undated one this scan
    # produced is.
    discovery = state[state_keys.DISCOVERY]
    assert discovery["first_successful_run"] is True
    assert discovery["candidates"] == 3
    assert discovery["inserted"] == 3
    assert discovery["skipped"] == {
        "outside_backfill_window": 1,
        "unknown_date_not_discovered_this_run": 1,
    }

    article_ids = state[state_keys.TO_CLASSIFY_IDS]
    assert len(article_ids) == 3

    with harness.session_factory() as session:
        rows = session.scalars(select(ArticleRow)).all()
        assert {row.canonical_url for row in rows} == {
            "https://alpha.example/recent",
            "https://beta.example/posts/fresh",
            "https://beta.example/posts/fresh-undated",
        }
        assert {row.status for row in rows} == {constants.ARTICLE_STATE_DISCOVERED}
        assert {row.id for row in rows} == set(article_ids)
        assert {row.first_seen_run_id for row in rows} == {run_id}

        run = get_run(session, run_id)
        assert run.status == constants.RUN_STATUS_RUNNING  # finalization is M6's job
        assert run.candidate_count == 3
        assert run.blogwatcher_stdout is not None
        assert "Scanning 2 blog(s)" in run.blogwatcher_stdout


def test_session_state_carries_only_ids_and_small_scalars(harness: Harness) -> None:
    """Plan §3 rule 3: bodies and titles stay in SQLite; state holds handles."""
    run_id = harness.start_run()

    state = _drive(
        _ingestion_pipeline(harness),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="state-shape",
    )
    state.pop("_authors")

    # Everything in state must survive a JSON round-trip (the deployed
    # runtime serializes it) and must be small.
    serialized = json.dumps(state)
    assert len(serialized) < 2_000

    assert all(isinstance(item, int) for item in state[state_keys.CANDIDATE_IDS])
    assert all(isinstance(item, str) for item in state[state_keys.TO_CLASSIFY_IDS])

    for title in ("Recent alpha post", "Ancient alpha post", "Undated beta post"):
        assert title not in serialized
    for url in ("https://alpha.example/recent", "https://beta.example/posts/undated"):
        assert url not in serialized


def test_a_second_run_adds_no_duplicates(harness: Harness) -> None:
    """Spec 11.4/11.5: later runs are incremental, and bounded."""
    first_run_id = harness.start_run()
    harness.adapter.inserts = [
        # Discovered by the *first run's own scan* -- so discovered after that
        # run started -- but outside the backfill window, hence rejected then.
        # It must stay rejected on run two: the boundary is the previous run's
        # completion, not its start, or this whole backlog comes back.
        {
            "id": 15,
            "blog_id": 1,
            "title": "Scanned but ancient",
            "url": "https://alpha.example/scanned-ancient",
            "published_date": _iso(NOW - timedelta(days=90)),
        }
    ]
    _drive(
        _ingestion_pipeline(harness),
        initial_state={state_keys.RUN_ID: first_run_id},
        session_id="run-one",
    )
    harness.succeed_run(first_run_id)

    second_run_id = harness.start_run()
    harness.adapter.inserts = [
        {
            "id": 20,
            "blog_id": 1,
            "title": "Brand new",
            "url": "https://alpha.example/brand-new",
            "published_date": _iso(NOW),
            "discovered_date": _iso(NOW),
        }
    ]

    state = _drive(
        _ingestion_pipeline(harness),
        initial_state={state_keys.RUN_ID: second_run_id},
        session_id="run-two",
    )

    discovery = state[state_keys.DISCOVERY]
    assert discovery["first_successful_run"] is False
    # The one article the first run stored is recognized and skipped. Only the
    # article this scan created is admitted; everything else is bounded out,
    # which is the whole point of the two deliberate deviations from spec
    # 11.4's unbounded later-run rule:
    #
    # - Alpha is established (it landed a row in run one), so its two
    #   90-day-old posts are judged by the incremental rule: outside the
    #   backfill window, and discovered no later than the previous run's
    #   completion -> `not_recent`. One of them was discovered by run one's
    #   own scan, which is the case that falsified an earlier `started_at`
    #   boundary.
    # - Beta admitted nothing in run one, so it still has no row at all and
    #   counts as newly seen. Its undated post, discovered before this run's
    #   scan, is held to the first-run rule rather than swept in.
    assert discovery["skipped"] == {
        "already_known": 1,
        "not_recent": 2,
        "unknown_date_not_discovered_this_run": 1,
    }
    assert discovery["inserted"] == 1

    with harness.session_factory() as session:
        rows = session.scalars(select(ArticleRow)).all()
        canonical_urls = [row.canonical_url for row in rows]
        assert len(canonical_urls) == len(set(canonical_urls))
        assert "https://alpha.example/brand-new" in canonical_urls
        assert canonical_urls.count("https://alpha.example/recent") == 1


def test_a_permanent_redirect_rewrite_does_not_cause_re_ingestion(harness: Harness) -> None:
    """Spec 10 lets M4 replace `articles.canonical_url` with a permanent
    redirect's target. The next run must still recognize the article from the
    URL BlogWatcher keeps reporting -- otherwise a source that redirects is
    re-ingested in full every run.

    Modeled on real data: BlogWatcher stores
    `http://engineering.block.xyz/blog/buzz`, the fetch follows the http->https
    permanent redirect, and BlogWatcher goes on reporting the http form
    forever. The redirect is adopted by calling M4's own
    `_adopt_redirect_target`, so this pins the *coupling* between the two
    stages rather than a hand-edited row: fix 1's known-set union and spec
    10's canonical replacement were each correct alone and jointly broken
    while that function also moved `original_url`.
    """
    as_ingested = "https://alpha.example/recent"
    redirect_target = "https://alpha.example/recent/"

    first_run_id = harness.start_run()
    _drive(
        _ingestion_pipeline(harness),
        initial_state={state_keys.RUN_ID: first_run_id},
        session_id="redirect-one",
    )
    harness.succeed_run(first_run_id)

    with harness.session_factory() as session:
        row = session.scalars(
            select(ArticleRow).where(ArticleRow.original_url == as_ingested)
        ).one()
        _adopt_redirect_target(
            session,
            row,
            FetchResult(
                requested_url=as_ingested,
                final_url=redirect_target,
                status_code=200,
                content_type="text/html",
                content=b"",
                redirects=(as_ingested,),
                permanently_redirected=True,
            ),
            allowed_schemes=harness.config.network.allowed_schemes,
        )
        session.commit()

    with harness.session_factory() as session:
        row = session.scalars(select(ArticleRow).where(ArticleRow.id == row.id)).one()
        assert row.canonical_url == redirect_target
        # The invariant the whole fix rests on.
        assert row.original_url == as_ingested

    second_run_id = harness.start_run()
    state = _drive(
        _ingestion_pipeline(harness),
        initial_state={state_keys.RUN_ID: second_run_id},
        session_id="redirect-two",
    )

    discovery = state[state_keys.DISCOVERY]
    assert discovery["skipped"]["already_known"] == 1
    assert discovery["inserted"] == 0

    with harness.session_factory() as session:
        canonical_urls = [row.canonical_url for row in session.scalars(select(ArticleRow)).all()]
        assert as_ingested not in canonical_urls
        assert canonical_urls.count(redirect_target) == 1


def test_a_nonzero_scan_exit_fails_the_run_and_stores_stderr(harness: Harness) -> None:
    """Spec 11.3: treat a nonzero exit as a run-level failure."""
    run_id = harness.start_run()
    harness.adapter.result = FakeCommandResult(
        exit_code=2, stdout="partial output", stderr="dial tcp: connection refused"
    )

    with pytest.raises(BlogWatcherProcessError):
        _drive(
            _ingestion_pipeline(harness),
            initial_state={state_keys.RUN_ID: run_id},
            session_id="failed-scan",
        )

    with harness.session_factory() as session:
        run = get_run(session, run_id)
        assert run.status == constants.RUN_STATUS_FAILED
        assert run.error_code == "BLOGWATCHER_PROCESS_FAILED"
        assert "connection refused" in (run.blogwatcher_stderr or "")
        assert run.blogwatcher_stdout == "partial output"
        assert run.completed_at is not None
        # Discovery never ran, so nothing was persisted.
        assert session.scalars(select(ArticleRow)).all() == []


def test_a_raising_adapter_also_fails_the_run(harness: Harness) -> None:
    """The real client raises rather than returning a nonzero result; the
    stage has to record that path too.
    """
    run_id = harness.start_run()
    harness.adapter.raises = BlogWatcherProcessError(
        "BlogWatcher command 'scan --workers 4' timed out after 240s (ran 240.1s)"
    )

    with pytest.raises(BlogWatcherProcessError):
        _drive(
            BlogWatcherScanAgent(deps=harness.deps),
            initial_state={state_keys.RUN_ID: run_id},
            session_id="raising-scan",
        )

    with harness.session_factory() as session:
        run = get_run(session, run_id)
        assert run.status == constants.RUN_STATUS_FAILED
        assert "timed out" in (run.blogwatcher_stderr or "")
        assert "timed out" in (run.error_message or "")


def test_stages_refuse_to_run_without_a_run_id(harness: Harness) -> None:
    """Spec 11.1 step 7 creates the run; the stages do not invent one."""
    for agent in (
        BlogWatcherScanAgent(deps=harness.deps),
        CandidateDiscoveryAgent(deps=harness.deps),
    ):
        with pytest.raises(BlogBriefError, match="run_id"):
            _drive(agent, initial_state={}, session_id=f"no-run-id-{agent.name}")


def test_force_and_since_can_be_supplied_through_session_state(harness: Harness) -> None:
    """Spec 14.3's flags reach the stage per invocation, so one assembled
    agent can serve both a forced run and an ordinary one.
    """
    first_run_id = harness.start_run()
    first_state = _drive(
        _ingestion_pipeline(harness),
        initial_state={state_keys.RUN_ID: first_run_id},
        session_id="force-one",
    )
    harness.succeed_run(first_run_id)
    known_ids = set(first_state[state_keys.TO_CLASSIFY_IDS])

    second_run_id = harness.start_run()
    forced = _drive(
        _ingestion_pipeline(harness),
        initial_state={
            state_keys.RUN_ID: second_run_id,
            state_keys.FORCE: True,
            state_keys.SINCE: (NOW - timedelta(days=2)).date().isoformat(),
        },
        session_id="force-two",
    )

    discovery = forced[state_keys.DISCOVERY]
    assert discovery["force"] is True
    assert discovery["since"] == (NOW - timedelta(days=2)).date().isoformat()
    # `--force` re-admits the already-known recent article (no `already_known`
    # skip at all) -- it is inside the backfill window, so the incremental
    # rule keeps it. Nothing else survives, and `--force` changes none of
    # that: it bypasses only the already-known check. The 90-day-old alpha
    # post is reported as `not_recent` rather than `before_since` because the
    # age rules are evaluated before `--since` narrows what is left.
    assert discovery["skipped"] == {
        "not_recent": 1,
        "unknown_date_not_discovered_this_run": 1,
    }
    assert known_ids & set(forced[state_keys.TO_CLASSIFY_IDS])
    # Re-admitting it stored nothing new: the existing row is reused.
    assert discovery["inserted"] == 0


def test_discovery_alone_reads_every_article_when_no_scan_ran(harness: Harness) -> None:
    """The discovery stage is usable without the scan stage having written
    `candidate_ids` -- it then considers everything BlogWatcher knows.
    """
    run_id = harness.start_run(previous_success=True)

    state = _drive(
        CandidateDiscoveryAgent(deps=harness.deps),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="discovery-only",
    )

    assert state[state_keys.DISCOVERY]["considered"] == 3
    assert state[state_keys.DISCOVERY]["first_successful_run"] is False


def test_an_invalid_since_value_fails_the_run(harness: Harness) -> None:
    run_id = harness.start_run()

    with pytest.raises(BlogBriefError, match="ISO date"):
        _drive(
            CandidateDiscoveryAgent(deps=harness.deps),
            initial_state={state_keys.RUN_ID: run_id, state_keys.SINCE: "last tuesday"},
            session_id="bad-since",
        )

    with harness.session_factory() as session:
        assert get_run(session, run_id).status == constants.RUN_STATUS_FAILED
