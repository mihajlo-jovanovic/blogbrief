"""M6's acceptance test: the whole pipeline, twice, offline (spec 21.5, plan §7).

Plan §7's "first vertical slice" is what this module proves: "5-10 sources,
`FakeLlm`, local HTTP fixtures, the `SequentialAgent` run **locally**, producing
one Markdown report deterministically -- before any Agent Engine deploy."

Everything is a seam that already existed:

- **Ingestion** -- a fake `IngestionAdapter` (spec 3.3) whose "scan" inserts
  rows into a fixture `blogwatcher.db` built from the pinned binary's real
  schema, read back through the *real* read-only repository.
- **HTTP** -- an `httpx.MockTransport` plus an injected resolver, so no DNS
  query and no request leaves the process.
- **The model** -- one `FakeLlm` instance passed to `build_root_agent(model=)`,
  which reaches all three LLM stages. Its responses are derived from SHA-256 of
  the article id, never `hash()` and never a clock.

The second run is the point of spec 15.4: the same sources, the same articles,
nothing new -- and **zero duplicates**, because everything the first run
reported is now `reported` and the selector will not offer it again.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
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
from blogbrief.agent import build_root_agent
from blogbrief.blogwatcher.repository import BlogWatcherArticle, BlogWatcherRepository
from blogbrief.config import Config
from blogbrief.content.fetcher import ArticleFetcher, FetchPolicy
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import LLMCall as LLMCallRow
from blogbrief.db.models import Report as ReportRow
from blogbrief.db.models import ReportItem as ReportItemRow
from blogbrief.db.repositories import upsert_sources
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.ingestion.runs import effective_config_hash, get_run, start_run
from blogbrief.llm.fake import FakeLlm
from blogbrief.sub_agents import state_keys
from tests.conftest import create_blogwatcher_database, fake_resolver, make_config

APP_NAME = "blogbrief_m6_smoke"
USER_ID = "test-user"

REPORT_DATE = date(2026, 7, 20)

BLOG_URL = "https://blog.example.test/"
OTHER_URL = "https://other.example.test/"

# Three distinct articles across two sources. Distinct bodies matter: M5's
# real-Gemini run showed that near-duplicate inputs make synthesis narrate one
# story as two, and a smoke test should not model that.
POSTS = (
    {
        "id": 1,
        "blog_id": 1,
        "slug": "vector-index",
        "title": "What we learned putting a vector index behind a 40k-document corpus",
        "subject": "retrieval",
    },
    {
        "id": 2,
        "blog_id": 1,
        "slug": "sqlite-wal",
        "title": "SQLite's WAL mode is not a write-scaling strategy",
        "subject": "storage",
    },
    {
        "id": 3,
        "blog_id": 2,
        "slug": "npm-postmortem",
        "title": "A postmortem of the npm token leak",
        "subject": "supply-chain security",
    },
)


def post_url(post: dict[str, Any]) -> str:
    base = BLOG_URL if post["blog_id"] == 1 else OTHER_URL
    return f"{base}{post['slug']}"


def post_html(post: dict[str, Any]) -> bytes:
    """A page with enough distinct prose to clear spec 11.10's 100-word floor."""
    subject = post["subject"]
    paragraphs = "\n".join(
        f"<p>{sentence}</p>"
        for sentence in (
            f"This post is about {subject}, and it opens by describing the "
            f"measurement that changed the author's mind about {subject}.",
            f"The team ran a controlled comparison over three weeks. The baseline "
            f"configuration for {subject} was the one every tutorial recommends, "
            f"and it lost on the metric that mattered to their users.",
            f"The tradeoff is not free: the better configuration for {subject} "
            f"costs more storage and more build time, and the post is careful to "
            f"quantify both rather than waving them away.",
            f"There is a section on what did not work, which is the most useful "
            f"part. Two plausible improvements to {subject} made no measurable "
            f"difference and were removed again.",
            f"The conclusion is deliberately narrow. It claims only that for this "
            f"corpus and this workload, the default approach to {subject} was the "
            f"wrong starting point, and shows the numbers behind that claim.",
        )
    )
    return (
        f"<!DOCTYPE html><html lang='en'><head><title>{post['title']}</title></head>"
        f"<body><main><article><h1>{post['title']}</h1>{paragraphs}"
        "</article></main></body></html>"
    ).encode()


@dataclass
class Recorder:
    """A `MockTransport` handler serving one page per article URL."""

    pages: dict[str, bytes]
    requested: list[str] = field(default_factory=list)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requested.append(url)
        body = self.pages.get(url)
        if body is None:
            return httpx.Response(404)
        return httpx.Response(
            200, headers={"content-type": "text/html; charset=utf-8"}, content=body
        )


@dataclass
class FakeIngestionAdapter:
    """An `IngestionAdapter` whose "scan" writes to the fixture database."""

    repository: BlogWatcherRepository
    inserted: bool = False
    scans: int = 0

    def scan(self, *, workers: int | None = None, timeout_seconds: int | None = None) -> Any:
        self.scans += 1
        if not self.inserted:
            _insert_posts(self.repository.database_path)
            self.inserted = True
        return _ScanResult()

    def list_articles(self) -> list[BlogWatcherArticle]:
        return self.repository.list_articles()


@dataclass(frozen=True)
class _ScanResult:
    """Shaped like `blogwatcher.client.CommandResult`."""

    command: tuple[str, ...] = ("blogwatcher", "scan")
    exit_code: int = 0
    stdout: str = "Scanning 2 blog(s)...\nFound 3 new article(s) total!\n"
    stderr: str = ""
    duration_seconds: float = 0.2


def _insert_posts(database_path: Path) -> None:
    discovered = datetime.now(UTC).isoformat()
    connection = sqlite3.connect(database_path)
    try:
        for post in POSTS:
            connection.execute(
                "INSERT INTO articles (id, blog_id, title, url, published_date, "
                "discovered_date, is_read) VALUES (?, ?, ?, ?, ?, ?, 0)",
                (
                    post["id"],
                    post["blog_id"],
                    post["title"],
                    post_url(post),
                    None,
                    discovered,
                ),
            )
        connection.commit()
    finally:
        connection.close()


@dataclass
class Harness:
    config: Config
    deps: IngestionDependencies
    adapter: FakeIngestionAdapter
    recorder: Recorder
    session_factory: Callable[[], Session]
    reports_directory: Path

    def agent(self, *, model: FakeLlm | None = None, **kwargs: Any) -> SequentialAgent:
        return build_root_agent(
            deps=self.deps,
            model=model or FakeLlm(),
            fetcher=ArticleFetcher(
                policy=FetchPolicy(retry_count=0, retry_backoff_seconds=0.0),
                transport=httpx.MockTransport(self.recorder),
                resolver=fake_resolver(),
                sleep=lambda seconds: None,
            ),
            report_date=REPORT_DATE,
            **kwargs,
        )

    def start_run(self) -> str:
        with self.session_factory() as session:
            upsert_sources(session, self.config)
            run = start_run(session, config_hash=effective_config_hash(self.config))
            session.commit()
            return run.id

    def articles(self) -> list[ArticleRow]:
        with self.session_factory() as session:
            return list(session.scalars(select(ArticleRow)).all())

    def report_items(self) -> list[ReportItemRow]:
        with self.session_factory() as session:
            return list(session.scalars(select(ReportItemRow)).all())

    def reports(self) -> list[ReportRow]:
        with self.session_factory() as session:
            return list(session.scalars(select(ReportRow)).all())

    def llm_calls(self) -> list[LLMCallRow]:
        with self.session_factory() as session:
            return list(session.scalars(select(LLMCallRow)).all())


@pytest.fixture
def harness(tmp_path: Path, application_engine: Engine) -> Harness:
    blogwatcher_db = create_blogwatcher_database(
        tmp_path / "blogwatcher.db",
        blogs=[
            {"id": 1, "name": "Example Engineering", "url": BLOG_URL},
            {"id": 2, "name": "Other Blog", "url": OTHER_URL},
        ],
    )
    reports = tmp_path / "reports"
    config = make_config(
        tmp_path,
        interests=["retrieval-augmented generation", "databases", "supply-chain security"],
        sources=[
            {"id": "example", "name": "Example Engineering", "url": BLOG_URL},
            {"id": "other", "name": "Other Blog", "url": OTHER_URL},
        ],
        editorial={
            # The thresholds are opened up on purpose. `FakeLlm`'s dimension
            # values are deterministic but arbitrary (SHA-256 of a UUID article
            # id), so a threshold in the middle of their range would make this
            # test's *coverage* depend on which uuid4 the database handed out.
            # What is under test is that the stages compose and that a second
            # run duplicates nothing -- not the thresholds, which
            # `tests/unit/test_scoring_selector.py` covers exhaustively.
            "minimum_relevance": 0.0,
            "minimum_final_score": 0.0,
            "fetch_full_text_threshold": 0.0,
            "minimum_distinct_sources": 2,
            "report_word_budget": 900,
        },
        processing={
            "fetch_concurrency": 2,
            "summarization_concurrency": 2,
            "retry_count": 0,
            "retry_backoff_seconds": 0,
            "unknown_date_limit_per_source": 5,
        },
        llm={
            "provider": constants.LLM_PROVIDER_GOOGLE,
            "classification_batch_size": 2,
        },
    )
    factory = sessionmaker(bind=application_engine, expire_on_commit=False)
    adapter = FakeIngestionAdapter(repository=BlogWatcherRepository(blogwatcher_db))
    return Harness(
        config=config,
        deps=IngestionDependencies(
            config=config, adapter=adapter, session_factory=factory
        ),
        adapter=adapter,
        recorder=Recorder(pages={post_url(post): post_html(post) for post in POSTS}),
        session_factory=factory,
        reports_directory=reports,
    )


def drive(agent: Any, *, initial_state: dict[str, Any], session_id: str) -> dict[str, Any]:
    return asyncio.run(_drive(agent, initial_state=initial_state, session_id=session_id))


async def _drive(agent: Any, *, initial_state: dict[str, Any], session_id: str) -> dict[str, Any]:
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id, state=initial_state
    )
    message = genai_types.Content(
        role="user", parts=[genai_types.Part(text="Produce today's briefing.")]
    )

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


def run_pipeline(harness: Harness, *, session_id: str, model: FakeLlm | None = None) -> dict:
    """One whole run: a `runs` row, then the assembled pipeline over it."""
    run_id = harness.start_run()
    state = drive(
        harness.agent(model=model),
        initial_state={state_keys.RUN_ID: run_id, state_keys.FORCE: False},
        session_id=session_id,
    )
    state["_run_id"] = run_id
    return state


# ---------------------------------------------------------------------------
# Run 1: the vertical slice
# ---------------------------------------------------------------------------


def test_one_run_produces_a_markdown_report_end_to_end(harness: Harness) -> None:
    state = run_pipeline(harness, session_id="smoke-1")

    # Every stage in plan §3's order ran exactly once.
    assert state["_authors"] == [
        "blogwatcher_scan",
        "candidate_discovery",
        "classify",
        "fetch_extract",
        "summarize_articles",
        "rank_select",
        "synthesize",
        "render_report",
    ]

    # The candidates travelled the whole pipeline.
    assert len(state[state_keys.CANDIDATE_IDS]) == 3
    assert len(state[state_keys.TO_CLASSIFY_IDS]) == 3
    assert len(state[state_keys.TO_FETCH_IDS]) == 3
    assert len(state[state_keys.FETCHED_IDS]) == 3
    assert len(state[state_keys.SUMMARY_IDS]) == 3
    assert len(state[state_keys.SELECTED_IDS]) == 3

    report_path = Path(state[state_keys.REPORT_PATH])
    assert report_path == harness.reports_directory / "2026-07-20.md"
    text = report_path.read_text(encoding="utf-8")

    assert text.startswith("# Daily Blog Brief — July 20, 2026\n")
    assert "## Key themes" in text
    for post in POSTS:
        assert post["title"] in text
        assert post_url(post) in text
    assert "Sources checked: 2" in text
    assert "Articles included: 3" in text

    with harness.session_factory() as session:
        run = get_run(session, state["_run_id"])
    assert run.status == constants.RUN_STATUS_SUCCEEDED
    assert run.selected_count == 3
    assert run.report_path == str(report_path)


def test_the_run_leaves_the_database_in_the_state_the_spec_describes(
    harness: Harness,
) -> None:
    run_pipeline(harness, session_id="smoke-db")

    assert {row.status for row in harness.articles()} == {
        constants.ARTICLE_STATE_REPORTED
    }
    assert len(harness.reports()) == 1
    items = sorted(harness.report_items(), key=lambda item: item.rank)
    assert [item.rank for item in items] == [1, 2, 3]
    assert all(item.allocated_words > 0 for item in items)

    # One classification batch per two articles, one summary call per article,
    # one synthesis call per report (spec 13.5).
    operations = sorted(call.operation for call in harness.llm_calls())
    assert operations == [
        constants.LLM_OPERATION_CLASSIFICATION,
        constants.LLM_OPERATION_CLASSIFICATION,
        constants.LLM_OPERATION_SUMMARY,
        constants.LLM_OPERATION_SUMMARY,
        constants.LLM_OPERATION_SUMMARY,
        constants.LLM_OPERATION_SYNTHESIS,
    ]


def test_no_article_body_ever_reaches_session_state(harness: Harness) -> None:
    """Plan §3 rule 3, over the whole pipeline rather than one stage."""
    import json

    state = run_pipeline(harness, session_id="smoke-state")
    state.pop("_authors")
    state.pop("_run_id")
    # The one structured payload that legitimately travels is the brief -- the
    # model's prose about the day, which the renderer consumes directly.
    state.pop(state_keys.BRIEF)
    state.pop(state_keys.REPORT_PATH)

    serialized = json.dumps(state)
    for fragment in (
        "This post is about",
        "controlled comparison",
        POSTS[0]["title"],
        BLOG_URL,
    ):
        assert fragment not in serialized


def test_nothing_in_the_pipeline_touches_the_network(harness: Harness) -> None:
    """Every request went through the mock transport, and every host through
    the fake resolver."""
    run_pipeline(harness, session_id="smoke-offline")

    assert sorted(harness.recorder.requested) == sorted(post_url(post) for post in POSTS)


# ---------------------------------------------------------------------------
# Run 2: spec 15.4's cross-run dedup
# ---------------------------------------------------------------------------


def test_a_second_run_over_the_same_inputs_reports_zero_duplicates(
    harness: Harness,
) -> None:
    """M6's acceptance test (plan §7: "second run: zero duplicates").

    Nothing changed between the runs: the same sources, the same BlogWatcher
    rows, the same fixtures. "Zero duplicates" is a statement about the stored
    rows -- one report for the date, each article in it once -- and three
    mechanisms have to agree for it to hold: discovery skips known canonical
    URLs, the content stage's eligible states exclude `reported`, and no
    article is ever selected into two *different* reports.

    Both runs target the same date, so spec 11.15's "replace the existing file
    after generating a complete new report" applies: the replacement is the
    same complete report, not the leftovers. Spec 15.4's exclusion is what run
    3 on a later date would see.
    """
    first = run_pipeline(harness, session_id="dedup-1")
    first_text = Path(first[state_keys.REPORT_PATH]).read_text(encoding="utf-8")
    first_items = {item.article_id for item in harness.report_items()}
    assert len(first_items) == 3

    second = run_pipeline(harness, session_id="dedup-2")

    # Nothing new was discovered, nothing was re-fetched, nothing was re-summarized.
    assert second[state_keys.TO_CLASSIFY_IDS] == []
    assert second[state_keys.FETCHED_IDS] == []
    assert second[state_keys.SUMMARY_IDS] == []
    # But the report being replaced put its own articles back in contention.
    assert set(second[state_keys.SELECTED_IDS]) == first_items

    # The rebuilt report is the same report, not the next-best set and not an
    # empty one. Its footer differs: this run discovered and analyzed nothing.
    second_text = Path(second[state_keys.REPORT_PATH]).read_text(encoding="utf-8")
    assert "No sufficiently relevant updates were found today." not in second_text
    for post in POSTS:
        assert post["title"] in second_text
    assert "Articles included: 3" in second_text
    assert "New articles discovered: 0" in second_text
    assert first_text != second_text

    # One report row for the date, and every article in it exactly once.
    reports = harness.reports()
    assert len(reports) == 1  # same date, so the second replaced the first
    items = harness.report_items()
    assert len(items) == 3
    assert {item.article_id for item in items} == first_items

    with harness.session_factory() as session:
        run = get_run(session, second["_run_id"])
    assert run.status == constants.RUN_STATUS_SUCCEEDED
    assert run.selected_count == 3


def test_the_second_run_makes_no_classification_or_summary_call(harness: Harness) -> None:
    """Zero duplicates is also zero wasted spend: with nothing new to look at,
    only the one-per-report synthesis call happens."""
    run_pipeline(harness, session_id="spend-1")
    before = len(harness.llm_calls())

    run_pipeline(harness, session_id="spend-2")

    added = [call.operation for call in harness.llm_calls()[before:]]
    assert added == [constants.LLM_OPERATION_SYNTHESIS]


def test_force_lets_a_second_run_report_the_same_articles_again(harness: Harness) -> None:
    """Spec 15.4's escape hatch: "unless `--force` is used"."""
    first = run_pipeline(harness, session_id="force-1")
    first_ids = set(first[state_keys.SELECTED_IDS])

    run_id = harness.start_run()
    second = drive(
        harness.agent(),
        initial_state={state_keys.RUN_ID: run_id, state_keys.FORCE: True},
        session_id="force-2",
    )

    assert set(second[state_keys.SELECTED_IDS]) == first_ids
    text = Path(second[state_keys.REPORT_PATH]).read_text(encoding="utf-8")
    for post in POSTS:
        assert post["title"] in text


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_the_pipelines_decisions_reproduce_over_the_same_articles(harness: Harness) -> None:
    """Determinism, which is the milestone's whole claim.

    The rendered *counts* legitimately differ on a rerun -- nothing is newly
    discovered the second time -- so what is compared is everything the
    pipeline decided: which articles were selected, in what order, which
    sections they were placed in, how many words each was allocated, and the
    synthesized prose. `FakeLlm` derives its answers from SHA-256 of the article
    id (never `hash()`, never a clock) and the selector is a total order, so
    none of it may move.

    Byte-for-byte identity over fixed article ids is pinned separately by
    `tests/golden/daily_brief.md`.
    """
    first = run_pipeline(harness, session_id="repeat-1")
    first_decisions = _decisions(harness, first)

    run_id = harness.start_run()
    second = drive(
        harness.agent(),
        initial_state={state_keys.RUN_ID: run_id, state_keys.FORCE: True},
        session_id="repeat-2",
    )

    assert _decisions(harness, second) == first_decisions


def _decisions(harness: Harness, state: dict[str, Any]) -> dict[str, Any]:
    """Everything the pipeline chose, with nothing that legitimately varies."""
    text = Path(state[state_keys.REPORT_PATH]).read_text(encoding="utf-8")
    above_footer, _, _ = text.partition("\n---\n")
    # Everything from the first section heading down: headings, prose, links,
    # ordering. The title and the subtitle are excluded because the subtitle
    # counts newly discovered articles, which is exactly what a rerun changes.
    _, _, body = above_footer.partition("## Key themes")
    return {
        "selected_ids": list(state[state_keys.SELECTED_IDS]),
        "items": sorted(
            (item.rank, item.article_id, item.section, item.allocated_words)
            for item in harness.report_items()
        ),
        "body": body,
    }
