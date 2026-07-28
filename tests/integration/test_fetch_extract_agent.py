"""Integration tests for `FetchExtractAgent` (spec 11.6-11.10, plan §3).

The stage is driven through a real ADK `Runner` with an
`InMemorySessionService`, a fake `IngestionAdapter`, a real migrated BlogBrief
database under `tmp_path`, and an `ArticleFetcher` wired to an
`httpx.MockTransport` plus an injected resolver. Nothing here touches the
network or DNS, and no real URL is ever fetched.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from google.adk.agents import SequentialAgent
from google.adk.runners import InMemoryRunner
from google.genai import types as genai_types
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from blogbrief import constants
from blogbrief.blogwatcher.repository import BlogWatcherArticle, BlogWatcherRepository
from blogbrief.config import Config
from blogbrief.content.acquisition import CLASSIFIED_ELIGIBLE_STATES
from blogbrief.content.fetcher import ArticleFetcher, FetchPolicy
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.repositories import upsert_sources
from blogbrief.errors import BlogBriefError
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.ingestion.runs import effective_config_hash, get_run, start_run
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.fetch_extract import ContentPipelineError, FetchExtractAgent
from tests.conftest import (
    content_fixture,
    create_blogwatcher_database,
    fake_resolver,
    make_config,
)

APP_NAME = "blogbrief_m4"
USER_ID = "test-user"
NOW = datetime.now(UTC)

FEED_URL = "https://blog.example.test/feed.xml"
FULL_URL = "https://blog.example.test/chunking"
TEASER_URL = "https://blog.example.test/teaser"
BARE_URL = "https://blog.example.test/no-feed-entry"

ARTICLE_HTML = content_fixture("article.html")
FEED_XML = content_fixture("feed_full.xml")


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


@dataclass
class FakeIngestionAdapter:
    """Only `list_articles` matters here: the content stage reads it to learn
    which feed URL BlogWatcher discovered (spec 11.6)."""

    repository: BlogWatcherRepository

    def scan(self, *, workers: int | None = None, timeout_seconds: int | None = None) -> Any:
        raise AssertionError("the content stage must not run a scan")

    def list_articles(self) -> list[BlogWatcherArticle]:
        return self.repository.list_articles()


@dataclass
class Recorder:
    """A MockTransport handler with per-URL scripted responses."""

    responses: dict[str, Callable[[httpx.Request], httpx.Response]] = field(default_factory=dict)
    requested: list[str] = field(default_factory=list)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requested.append(url)
        handler = self.responses.get(url)
        if handler is not None:
            return handler(request)
        if url == FEED_URL:
            return httpx.Response(
                200, headers={"content-type": "application/rss+xml"}, content=FEED_XML
            )
        return httpx.Response(
            200, headers={"content-type": "text/html; charset=utf-8"}, content=ARTICLE_HTML
        )


@dataclass
class Harness:
    config: Config
    deps: IngestionDependencies
    recorder: Recorder
    session_factory: Callable[[], Session]

    def fetcher(self) -> ArticleFetcher:
        return ArticleFetcher(
            policy=FetchPolicy(retry_count=0, retry_backoff_seconds=0.0),
            transport=httpx.MockTransport(self.recorder),
            resolver=fake_resolver(),
            sleep=lambda seconds: None,
        )

    def agent(self, **kwargs: Any) -> FetchExtractAgent:
        kwargs.setdefault("fetcher", self.fetcher())
        return FetchExtractAgent(deps=self.deps, **kwargs)

    def start_run(self) -> str:
        with self.session_factory() as session:
            upsert_sources(session, self.config)
            run = start_run(session, config_hash=effective_config_hash(self.config))
            session.commit()
            return run.id

    def add_articles(self, run_id: str, *specs: dict) -> dict[str, str]:
        ids: dict[str, str] = {}
        with self.session_factory() as session:
            for index, spec in enumerate(specs):
                url = spec["url"]
                row = ArticleRow(
                    source_id="example",
                    title=spec.get("title", f"Article {index}"),
                    original_url=url,
                    canonical_url=url,
                    discovered_at=NOW.replace(tzinfo=None) - timedelta(minutes=index),
                    first_seen_run_id=run_id,
                    status=spec.get("status", constants.ARTICLE_STATE_DISCOVERED),
                    fetch_attempts=spec.get("fetch_attempts", 0),
                    last_error_code=spec.get("last_error_code"),
                    created_at=NOW.replace(tzinfo=None),
                    updated_at=NOW.replace(tzinfo=None),
                )
                session.add(row)
                session.flush()
                ids[url] = row.id
            session.commit()
        return ids

    def row(self, article_id: str) -> ArticleRow:
        with self.session_factory() as session:
            row = session.get(ArticleRow, article_id)
            assert row is not None
            return row


@pytest.fixture
def harness(tmp_path: Path, application_engine: Engine) -> Harness:
    blogwatcher_db = create_blogwatcher_database(
        tmp_path / "blogwatcher.db",
        blogs=[
            {
                "id": 1,
                "name": "Example Engineering",
                "url": "https://blog.example.test/",
                "feed_url": FEED_URL,
            }
        ],
        articles=[{"id": 1, "blog_id": 1, "title": "Chunking", "url": FULL_URL}],
    )
    config = make_config(
        tmp_path,
        sources=[
            {"id": "example", "name": "Example Engineering", "url": "https://blog.example.test/"}
        ],
        processing={"fetch_concurrency": 3, "retry_count": 0, "retry_backoff_seconds": 0},
    )
    factory = sessionmaker(bind=application_engine, expire_on_commit=False)
    return Harness(
        config=config,
        deps=IngestionDependencies(
            config=config,
            adapter=FakeIngestionAdapter(repository=BlogWatcherRepository(blogwatcher_db)),
            session_factory=factory,
        ),
        recorder=Recorder(),
        session_factory=factory,
    )


def drive(agent: Any, *, initial_state: dict[str, Any], session_id: str) -> dict[str, Any]:
    return asyncio.run(_drive(agent, initial_state=initial_state, session_id=session_id))


async def _drive(agent: Any, *, initial_state: dict[str, Any], session_id: str) -> dict[str, Any]:
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id, state=initial_state
    )
    message = genai_types.Content(role="user", parts=[genai_types.Part(text="acquire")])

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


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_a_feed_complete_article_skips_the_fetch_and_an_incomplete_one_does_not(
    harness: Harness,
) -> None:
    """Spec 11.6-11.10 end to end, through the ADK runner."""
    run_id = harness.start_run()
    ids = harness.add_articles(
        run_id,
        {"url": FULL_URL, "title": "Chunking is the whole game"},
        {"url": TEASER_URL, "title": "A teaser only"},
    )

    state = drive(
        harness.agent(),
        initial_state={
            state_keys.RUN_ID: run_id,
            state_keys.TO_CLASSIFY_IDS: list(ids.values()),
        },
        session_id="happy-path",
    )

    assert state["_authors"] == ["fetch_extract"]
    assert set(state[state_keys.FETCHED_IDS]) == set(ids.values())

    summary = state[state_keys.FETCH]
    assert summary["considered"] == 2
    assert summary["fetched"] == 2
    assert summary["failed"] == 0
    assert summary["feed_complete"] == 1
    assert summary["webpage_fetches"] == 1
    assert summary["feed_failures"] == 0
    assert summary["errors"] == {}

    # The feed was fetched once; only the incomplete article's page was.
    assert harness.recorder.requested == [FEED_URL, TEASER_URL]

    complete = harness.row(ids[FULL_URL])
    assert complete.status == constants.ARTICLE_STATE_FETCHED
    assert complete.feed_content_complete is True
    assert complete.fetch_attempts == 0
    assert complete.content_hash is not None

    incomplete = harness.row(ids[TEASER_URL])
    assert incomplete.status == constants.ARTICLE_STATE_FETCHED
    assert incomplete.feed_content_complete is False
    assert incomplete.fetch_attempts == 1
    assert "Retrieval-augmented generation" in (incomplete.extracted_content or "")


def test_blogwatchers_discovered_feed_url_is_used_when_yaml_has_none(
    harness: Harness,
) -> None:
    """Spec 11.6: the YAML in this harness has no `feed_url`; BlogWatcher's
    `blogs.feed_url` is what makes the feed short circuit work at all."""
    run_id = harness.start_run()
    harness.add_articles(run_id, {"url": FULL_URL, "title": "Chunking is the whole game"})

    state = drive(
        harness.agent(),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="discovered-feed",
    )

    assert FEED_URL in harness.recorder.requested
    assert state[state_keys.FETCH]["feed_complete"] == 1


# ---------------------------------------------------------------------------
# Plan §3 rule 3: what session state may carry
# ---------------------------------------------------------------------------


def test_session_state_carries_only_ids_and_small_scalars(harness: Harness) -> None:
    run_id = harness.start_run()
    ids = harness.add_articles(
        run_id,
        {"url": FULL_URL, "title": "Chunking is the whole game"},
        {"url": TEASER_URL, "title": "A teaser only"},
    )

    state = drive(
        harness.agent(),
        initial_state={
            state_keys.RUN_ID: run_id,
            state_keys.TO_CLASSIFY_IDS: list(ids.values()),
        },
        session_id="state-shape",
    )
    state.pop("_authors")

    serialized = json.dumps(state)
    assert len(serialized) < 2_000
    assert all(isinstance(item, str) for item in state[state_keys.FETCHED_IDS])

    # No article body, no title, no URL reaches session state.
    for fragment in (
        "Retrieval-augmented generation",
        "Chunking is the whole game",
        FULL_URL,
        TEASER_URL,
        FEED_URL,
    ):
        assert fragment not in serialized

    # The bodies are in SQLite instead.
    with harness.session_factory() as session:
        bodies = session.scalars(select(ArticleRow.extracted_content)).all()
    assert all(body for body in bodies)


# ---------------------------------------------------------------------------
# Spec 15.2: item-level failure isolation
# ---------------------------------------------------------------------------


def test_one_articles_failure_does_not_disturb_the_others(harness: Harness) -> None:
    run_id = harness.start_run()
    ids = harness.add_articles(
        run_id,
        {"url": FULL_URL, "title": "Chunking is the whole game"},
        {"url": TEASER_URL},
        {"url": BARE_URL},
    )
    harness.recorder.responses[BARE_URL] = lambda request: httpx.Response(404)

    state = drive(
        harness.agent(),
        initial_state={
            state_keys.RUN_ID: run_id,
            state_keys.TO_CLASSIFY_IDS: list(ids.values()),
        },
        session_id="isolation",
    )

    summary = state[state_keys.FETCH]
    assert summary["fetched"] == 2
    assert summary["failed"] == 1
    assert summary["errors"] == {constants.ERROR_FETCH_HTTP_STATUS: 1}
    assert ids[BARE_URL] not in state[state_keys.FETCHED_IDS]

    failed = harness.row(ids[BARE_URL])
    assert failed.status == constants.ARTICLE_STATE_FAILED
    assert failed.last_error_code == constants.ERROR_FETCH_HTTP_STATUS

    # The run itself is untouched -- finalization is M6's job.
    with harness.session_factory() as session:
        assert get_run(session, run_id).status == constants.RUN_STATUS_RUNNING


def test_a_feed_failure_alone_does_not_fail_anything(harness: Harness) -> None:
    """Spec 11.6: a feed fetch failure is a source-level warning."""
    run_id = harness.start_run()
    ids = harness.add_articles(run_id, {"url": FULL_URL})
    harness.recorder.responses[FEED_URL] = lambda request: httpx.Response(500)

    state = drive(
        harness.agent(),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="feed-down",
    )

    assert state[state_keys.FETCH]["feed_failures"] == 1
    assert state[state_keys.FETCH]["fetched"] == 1
    assert harness.row(ids[FULL_URL]).status == constants.ARTICLE_STATE_FETCHED


def test_every_candidate_failing_with_the_network_down_fails_the_run(harness: Harness) -> None:
    """Spec 11.6's last clause, narrowed to `looks_systemic`: everything failed
    and nothing on the network worked -- not even the feed."""
    run_id = harness.start_run()
    harness.add_articles(run_id, {"url": TEASER_URL}, {"url": BARE_URL})
    harness.recorder.responses[FEED_URL] = lambda request: httpx.Response(500)
    harness.recorder.responses[TEASER_URL] = lambda request: httpx.Response(404)
    harness.recorder.responses[BARE_URL] = lambda request: httpx.Response(410)

    with pytest.raises(ContentPipelineError):
        drive(
            harness.agent(),
            initial_state={state_keys.RUN_ID: run_id},
            session_id="all-dead",
        )

    with harness.session_factory() as session:
        run = get_run(session, run_id)
        assert run.status == constants.RUN_STATUS_FAILED
        assert run.error_code == "CONTENT_PIPELINE_ALL_UNPROCESSABLE"
        assert run.completed_at is not None


def test_every_candidate_failing_on_a_healthy_network_does_not_fail_the_run(
    harness: Harness,
) -> None:
    """The 2026-07-27 incident shape: only flaky stragglers were left to fetch,
    all of them failed, but the feed fetch proved the network fine -- the run
    must go on to select from the already-summarized pool."""
    run_id = harness.start_run()
    ids = harness.add_articles(run_id, {"url": TEASER_URL}, {"url": BARE_URL})
    harness.recorder.responses[TEASER_URL] = lambda request: httpx.Response(404)
    harness.recorder.responses[BARE_URL] = lambda request: httpx.Response(410)

    state = drive(
        harness.agent(),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="stragglers-only",
    )

    assert state[state_keys.FETCH]["fetched"] == 0
    assert state[state_keys.FETCH]["failed"] == 2
    assert harness.row(ids[TEASER_URL]).last_error_code == constants.ERROR_FETCH_HTTP_STATUS

    with harness.session_factory() as session:
        run = get_run(session, run_id)
        assert run.status == constants.RUN_STATUS_RUNNING  # not failed: the run goes on


def test_the_escalation_can_be_turned_off(harness: Harness) -> None:
    run_id = harness.start_run()
    harness.add_articles(run_id, {"url": BARE_URL})
    harness.recorder.responses[BARE_URL] = lambda request: httpx.Response(404)

    state = drive(
        harness.agent(fail_when_all_unprocessable=False),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="no-escalation",
    )

    assert state[state_keys.FETCH]["failed"] == 1
    assert state[state_keys.FETCHED_IDS] == []


# ---------------------------------------------------------------------------
# Spec 15.4: resumption across runs
# ---------------------------------------------------------------------------


def test_a_rerun_picks_up_a_retryable_failure_and_leaves_a_terminal_one(
    harness: Harness,
) -> None:
    run_id = harness.start_run()
    ids = harness.add_articles(run_id, {"url": TEASER_URL}, {"url": BARE_URL}, {"url": FULL_URL})

    # First pass: one transient failure, one permanent, one success.
    harness.recorder.responses[TEASER_URL] = lambda request: httpx.Response(503)
    harness.recorder.responses[BARE_URL] = lambda request: httpx.Response(404)

    first = drive(
        harness.agent(),
        initial_state={
            state_keys.RUN_ID: run_id,
            state_keys.TO_CLASSIFY_IDS: list(ids.values()),
        },
        session_id="run-one",
    )
    assert first[state_keys.FETCH]["failed"] == 2
    assert harness.row(ids[TEASER_URL]).last_error_code == constants.ERROR_FETCH_HTTP_TRANSIENT
    assert harness.row(ids[BARE_URL]).last_error_code == constants.ERROR_FETCH_HTTP_STATUS

    # Second run: the transient failure is now healthy, and no new candidates
    # arrive -- the resume path is the only reason it is retried at all.
    harness.recorder.responses.pop(TEASER_URL)
    harness.recorder.requested.clear()
    second_run_id = harness.start_run()

    second = drive(
        harness.agent(),
        initial_state={
            state_keys.RUN_ID: second_run_id,
            state_keys.TO_CLASSIFY_IDS: [],
        },
        session_id="run-two",
    )

    assert second[state_keys.FETCH]["considered"] == 1
    assert second[state_keys.FETCHED_IDS] == [ids[TEASER_URL]]

    resumed = harness.row(ids[TEASER_URL])
    assert resumed.status == constants.ARTICLE_STATE_FETCHED
    assert resumed.last_error_code is None
    assert resumed.fetch_attempts == 2

    # The 404 was never re-requested.
    assert BARE_URL not in harness.recorder.requested
    assert harness.row(ids[BARE_URL]).status == constants.ARTICLE_STATE_FAILED
    assert harness.row(ids[BARE_URL]).fetch_attempts == 1

    # And an already-fetched article is not fetched twice.
    assert harness.row(ids[FULL_URL]).status == constants.ARTICLE_STATE_FETCHED


def test_an_interrupted_run_leaves_fetch_pending_work_resumable(harness: Harness) -> None:
    """Spec 15.4: `fetch_pending` resumes whether or not this run listed it."""
    run_id = harness.start_run()
    ids = harness.add_articles(
        run_id, {"url": BARE_URL, "status": constants.ARTICLE_STATE_FETCH_PENDING}
    )

    state = drive(
        harness.agent(),
        initial_state={state_keys.RUN_ID: run_id, state_keys.TO_CLASSIFY_IDS: []},
        session_id="carry-over",
    )

    assert state[state_keys.FETCHED_IDS] == [ids[BARE_URL]]


def test_the_post_classification_state_set_is_a_constructor_argument(
    harness: Harness,
) -> None:
    """The seam M5 flips: with the classify stage in place, `discovered`
    articles wait for it instead of being fetched blind."""
    run_id = harness.start_run()
    harness.add_articles(run_id, {"url": FULL_URL})

    state = drive(
        harness.agent(
            eligible_states=CLASSIFIED_ELIGIBLE_STATES, fail_when_all_unprocessable=False
        ),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="classified-states",
    )

    assert state[state_keys.FETCH]["considered"] == 0
    assert harness.recorder.requested == []


def test_the_post_classification_input_key_is_a_constructor_argument(
    harness: Harness,
) -> None:
    """The other half of the M5 seam: with the classify stage in place this
    stage reads `to_fetch_ids` -- the articles spec 11.8's fetch rule admitted
    -- rather than M3's `to_classify_ids`."""
    run_id = harness.start_run()
    ids = harness.add_articles(
        run_id,
        {"url": FULL_URL, "status": constants.ARTICLE_STATE_PREFILTERED},
        {"url": TEASER_URL, "status": constants.ARTICLE_STATE_IRRELEVANT},
    )

    state = drive(
        harness.agent(
            eligible_states=CLASSIFIED_ELIGIBLE_STATES,
            input_key=state_keys.TO_FETCH_IDS,
        ),
        initial_state={
            state_keys.RUN_ID: run_id,
            # M3's key is present and would have offered both articles; the
            # classify stage's key is the one that is read.
            state_keys.TO_CLASSIFY_IDS: list(ids.values()),
            state_keys.TO_FETCH_IDS: [ids[FULL_URL]],
        },
        session_id="classified-input-key",
    )

    assert state[state_keys.FETCHED_IDS] == [ids[FULL_URL]]
    assert harness.row(ids[TEASER_URL]).status == constants.ARTICLE_STATE_IRRELEVANT


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def test_the_stage_refuses_to_run_without_a_run_id(harness: Harness) -> None:
    with pytest.raises(BlogBriefError, match="run_id"):
        drive(harness.agent(), initial_state={}, session_id="no-run-id")


def test_the_stage_composes_after_the_m3_stages_in_a_sequential_agent(
    harness: Harness,
) -> None:
    """Plan §3's sequence: what one stage writes, the next one reads.

    The classify stage (spec 11.8) belongs between discovery and this one and
    arrives in M5; until then the content stage consumes M3's key directly.
    """
    run_id = harness.start_run()
    ids = harness.add_articles(run_id, {"url": FULL_URL})

    pipeline = SequentialAgent(name="m4_content", sub_agents=[harness.agent()])
    state = drive(
        pipeline,
        initial_state={
            state_keys.RUN_ID: run_id,
            state_keys.TO_CLASSIFY_IDS: [ids[FULL_URL]],
        },
        session_id="composed",
    )

    assert state["_authors"] == ["fetch_extract"]
    assert state[state_keys.FETCHED_IDS] == [ids[FULL_URL]]


def test_an_omitted_fetcher_is_built_from_configuration(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Production builds its own fetcher per invocation and closes it again.

    The transport is still injected here (via a patched `from_config`) so the
    test stays offline; what is under test is the lifecycle, not the HTTP.
    """
    built: list[ArticleFetcher] = []
    original = ArticleFetcher.from_config

    def from_config(config: Config, **kwargs: Any) -> ArticleFetcher:
        fetcher = original(
            config,
            transport=httpx.MockTransport(harness.recorder),
            resolver=fake_resolver(),
        )
        built.append(fetcher)
        return fetcher

    monkeypatch.setattr(ArticleFetcher, "from_config", staticmethod(from_config))

    run_id = harness.start_run()
    harness.add_articles(run_id, {"url": FULL_URL})

    state = drive(
        FetchExtractAgent(deps=harness.deps),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="own-fetcher",
    )

    assert state[state_keys.FETCH]["fetched"] == 1
    assert len(built) == 1
    assert built[0]._client.is_closed is True


def test_an_injected_fetcher_survives_the_invocation(harness: Harness) -> None:
    """The caller that supplied the fetcher keeps owning it."""
    fetcher = harness.fetcher()
    run_id = harness.start_run()
    harness.add_articles(run_id, {"url": FULL_URL})

    drive(
        harness.agent(fetcher=fetcher),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="injected-fetcher",
    )

    assert fetcher._client.is_closed is False
    fetcher.close()


def test_nothing_here_resolves_a_real_hostname() -> None:
    """A guard on the guard: the suite's resolver is a dictionary lookup."""
    assert fake_resolver()("anything.invalid") == ("93.184.216.34",)
