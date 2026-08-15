"""Integration tests for `RenderReportAgent` (spec 11.15-11.16, 12, plan §3).

The stage is driven through a real ADK `Runner` against a real migrated
BlogBrief database under `tmp_path`, with the report directory pointed at
`tmp_path` too. No model runs: the brief is seeded into session state exactly
as ADK's `output_key` would leave it -- a dict, not a `DailyBrief`.

The golden test is the point of this module. Article ids, the report date, and
every piece of prose are fixed, so the rendered file is byte-for-byte
reproducible and `tests/golden/daily_brief.md` is the executable statement of
spec 12's format. Regenerate it deliberately, never automatically:

    BLOGBRIEF_REGENERATE_GOLDEN=1 uv run pytest \\
        tests/integration/test_render_report_agent.py
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest
from google.adk.runners import InMemoryRunner
from google.genai import types as genai_types
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from blogbrief import constants
from blogbrief.blogwatcher.repository import BlogWatcherArticle
from blogbrief.config import Config
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import Report as ReportRow
from blogbrief.db.models import ReportItem as ReportItemRow
from blogbrief.db.repositories import upsert_sources
from blogbrief.errors import ReportGenerationError
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.ingestion.runs import effective_config_hash, get_run, start_run
from blogbrief.report.render import WORTH_NOTING_SECTION
from blogbrief.schemas import BriefSection, DailyBrief
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.render_report import RenderReportAgent
from tests.conftest import make_config
from tests.llm_helpers import summarize_article
from tests.unit.test_state_sync import FakeStorage

APP_NAME = "blogbrief_m6_render"
USER_ID = "test-user"

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "golden"
REPORT_DATE = date(2026, 7, 20)
SEEDED_AT = datetime(2026, 7, 20, 6, 0)

# Six genuinely distinct articles from two sources, in two themed sections plus
# a "Worth noting" mention. Two things the fixture is deliberately shaped for:
#
# - Distinctness. M5 learned that near-duplicate inputs make a real model
#   narrate one story as if it were two, and a golden fixture that models the
#   failure mode is a bad fixture.
# - Density. Since 2026-07-27 the report is a 12-15 article scan, not four
#   essays, so the golden has to be long enough to *look* like one: several
#   entries in a row, each a framing sentence and a few bullets. A three-article
#   golden could not show whether the format survives repetition, which is the
#   only thing that matters about it.
#
# Each spec's prose is written to the `article-summary-v2` contract: `summary`
# is one sentence, `details` are bullet-length facts, `why_it_matters` is one
# clause. `article-observability` carries no facts at all, which is how a
# commentary piece renders (one bullet, the consequence).
ARTICLES = (
    {
        "id": "article-chunking",
        "source_id": "example",
        "title": "What we learned putting a vector index behind a 40k-document corpus",
        "url": "https://blog.example.test/vector-index",
        "topic": "retrieval",
        "words": 110,
        "relevance": 0.95,
        "summary": (
            "A team swapped a keyword index for a vector one and found the chunking "
            "strategy mattered more than the embedding model."
        ),
        "why_it_matters": "Measure chunking before shopping for a better embedding model",
        "takeaway": "Chunking dominated every other retrieval choice they measured.",
        "details": (
            "Recall@10 went from 61% to 72% at the same token budget",
            "Fixed-size 512-token splits cut sentences in half; sentence windows did not",
            "The sentence-window index cost 2.3x the storage and 4x the build time",
        ),
    },
    {
        "id": "article-sqlite",
        "source_id": "example",
        "title": "SQLite's WAL mode is not a write-scaling strategy",
        "url": "https://blog.example.test/sqlite-wal",
        "topic": "databases",
        "words": 95,
        "relevance": 0.85,
        "summary": (
            "WAL mode removes the reader-blocks-writer problem but leaves the single "
            "writer exactly where it was."
        ),
        "why_it_matters": "A single-writer database is a capacity decision WAL does not defer",
        "takeaway": "WAL fixes read concurrency, not write throughput.",
        "details": (
            "p50 improved 40%; p99 write latency was unchanged",
            "A reader-scaling benchmark reads as a write win and is not one",
            "Checkpoint starvation appeared only under sustained reads",
        ),
    },
    {
        "id": "article-postgres",
        "source_id": "example",
        "title": "Partial indexes paid for themselves in a week",
        "url": "https://blog.example.test/partial-indexes",
        "topic": "databases",
        "words": 80,
        "relevance": 0.80,
        "summary": (
            "Replacing three full indexes with partial ones on a 400M-row table cut "
            "write amplification without touching read plans."
        ),
        "why_it_matters": "Index size is a write cost, and most rows are never queried",
        "takeaway": "Most of an index covers rows nobody queries.",
        "details": (
            "Index footprint fell from 71GB to 9GB",
            "Bulk insert throughput rose 3.1x; no query plan regressed",
        ),
    },
    {
        "id": "article-tokenizer",
        "source_id": "other",
        "title": "Your tokenizer is quietly changing your eval numbers",
        "url": "https://other.example.test/tokenizer-drift",
        "topic": "evaluation",
        "words": 90,
        "relevance": 0.88,
        "summary": (
            "Two tokenizer revisions of the same model family produced a four-point "
            "gap on an unchanged benchmark."
        ),
        "why_it_matters": "Pin the tokenizer revision or the eval measures the tokenizer",
        "takeaway": "An eval without a pinned tokenizer measures two things at once.",
        "details": (
            "Four points of accuracy moved with no change to weights or prompts",
            "Whitespace handling accounted for most of the gap",
        ),
    },
    {
        "id": "article-observability",
        "source_id": "other",
        "title": "Against dashboards",
        "url": "https://other.example.test/against-dashboards",
        "topic": "operations",
        "words": 45,
        "relevance": 0.72,
        "summary": (
            "An argument that dashboards encode yesterday's outage and quietly stop "
            "being read."
        ),
        "why_it_matters": "Alerting on a question beats maintaining a wall of answered ones",
        "takeaway": "A dashboard is a frozen answer to a question nobody is asking now.",
        "details": (),
    },
    {
        "id": "article-supply-chain",
        "source_id": "other",
        "title": "A postmortem of the npm token leak",
        "url": "https://other.example.test/npm-postmortem",
        "topic": "security",
        "words": 70,
        "relevance": 0.70,
        "summary": (
            "A publish token reached a CI log that echoed the environment, and stayed "
            "valid for nine days afterwards."
        ),
        "why_it_matters": "Token lifetime, not token secrecy, was the control that failed",
        "takeaway": "The token leaked through a CI log, and stayed valid for nine days.",
        "details": (),
    },
)

BRIEF = DailyBrief(
    headline="Storage and retrieval choices dominated today's writing.",
    key_themes=(
        "Today's posts are mostly about defaults that turned out to be expensive, in "
        "retrieval indexes, in database indexes, and in evaluation harnesses."
    ),
    sections=[
        BriefSection(
            title="Retrieval and storage",
            overview=(
                "Three posts measure a default rather than asserting one, and all "
                "three report the size of the tradeoff they found."
            ),
            article_ids=["article-chunking", "article-sqlite", "article-postgres"],
        ),
        BriefSection(
            title="Measurement and operations",
            overview="Two arguments about instruments that quietly stop telling the truth.",
            article_ids=["article-tokenizer", "article-observability"],
        ),
    ],
    worth_noting_article_ids=["article-supply-chain"],
)


@dataclass
class FakeIngestionAdapter:
    def scan(self, **kwargs: Any) -> Any:
        raise AssertionError("the report stage must not run a scan")

    def list_articles(self) -> list[BlogWatcherArticle]:
        return []


@dataclass
class Harness:
    config: Config
    deps: IngestionDependencies
    session_factory: Callable[[], Session]
    reports_directory: Path

    def agent(self, **kwargs: Any) -> RenderReportAgent:
        kwargs.setdefault("report_date", REPORT_DATE)
        kwargs.setdefault("reports_directory", str(self.reports_directory))
        return RenderReportAgent(deps=self.deps, **kwargs)

    def start_run(self) -> str:
        with self.session_factory() as session:
            upsert_sources(session, self.config, now=SEEDED_AT)
            run = start_run(session, config_hash=effective_config_hash(self.config))
            session.commit()
            return run.id

    def seed_articles(self, run_id: str) -> list[str]:
        """Insert the three fixture articles with *fixed* ids."""
        with self.session_factory() as session:
            for index, spec in enumerate(ARTICLES):
                session.add(
                    ArticleRow(
                        id=str(spec["id"]),
                        source_id=str(spec["source_id"]),
                        title=str(spec["title"]),
                        original_url=str(spec["url"]),
                        canonical_url=str(spec["url"]),
                        published_at=datetime(2026, 7, 19, 12 - index, 0),
                        discovered_at=SEEDED_AT,
                        first_seen_run_id=run_id,
                        status=constants.ARTICLE_STATE_FETCHED,
                        created_at=SEEDED_AT,
                        updated_at=SEEDED_AT,
                    )
                )
            session.commit()

        for spec in ARTICLES:
            summarize_article(
                self.session_factory,
                str(spec["id"]),
                config=self.config,
                relevance=float(spec["relevance"]),
                primary_topic=str(spec["topic"]),
                estimated_report_words=int(spec["words"]),
                summary=str(spec["summary"]),
                key_takeaway=str(spec["takeaway"]),
                why_it_matters=str(spec["why_it_matters"]),
                technical_details=tuple(spec["details"]),  # type: ignore[arg-type]
            )
        return [str(spec["id"]) for spec in ARTICLES]

    def row(self, article_id: str) -> ArticleRow:
        with self.session_factory() as session:
            row = session.get(ArticleRow, article_id)
            assert row is not None
            return row

    def report_rows(self) -> list[ReportRow]:
        with self.session_factory() as session:
            return list(session.scalars(select(ReportRow)).all())

    def report_items(self) -> list[ReportItemRow]:
        with self.session_factory() as session:
            return list(session.scalars(select(ReportItemRow)).all())


def build_harness(
    tmp_path: Path, application_engine: Engine, **config_overrides: Any
) -> Harness:
    reports = tmp_path / "reports"
    config = make_config(
        tmp_path,
        sources=[
            {"id": "example", "name": "Example Engineering", "url": "https://blog.example.test/"},
            {"id": "other", "name": "Other Blog", "url": "https://other.example.test/"},
        ],
        editorial={"minimum_relevance": 0.55, "minimum_final_score": 0.58},
        **config_overrides,
    )
    factory = sessionmaker(bind=application_engine, expire_on_commit=False)
    return Harness(
        config=config,
        deps=IngestionDependencies(
            config=config, adapter=FakeIngestionAdapter(), session_factory=factory
        ),
        session_factory=factory,
        reports_directory=reports,
    )


@pytest.fixture
def harness(tmp_path: Path, application_engine: Engine) -> Harness:
    return build_harness(tmp_path, application_engine)


@pytest.fixture
def gcs_harness(tmp_path: Path, application_engine: Engine) -> Harness:
    """`harness` with a bucket configured, so the stage persists as it renders."""
    return build_harness(
        tmp_path, application_engine, gcs={"bucket": "blogbrief-state", "prefix": "p"}
    )


def drive(agent: Any, *, initial_state: dict[str, Any], session_id: str) -> dict[str, Any]:
    return asyncio.run(_drive(agent, initial_state=initial_state, session_id=session_id))


async def _drive(agent: Any, *, initial_state: dict[str, Any], session_id: str) -> dict[str, Any]:
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id, state=initial_state
    )
    message = genai_types.Content(role="user", parts=[genai_types.Part(text="render")])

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


def base_state(run_id: str, selected: list[str], **overrides: Any) -> dict[str, Any]:
    """Session state as the earlier stages would have left it."""
    state: dict[str, Any] = {
        state_keys.RUN_ID: run_id,
        state_keys.SELECTED_IDS: selected,
        # ADK's `output_key` stores the dumped model, not the model.
        state_keys.BRIEF: BRIEF.model_dump(exclude_none=True),
        state_keys.FETCH: {"fetched": 6, "failed": 1},
        state_keys.SUMMARIZATION: {"summarized": 6, "failed": 0},
        state_keys.SCORES: {"unscored": 0},
    }
    state.update(overrides)
    return state


def assert_golden(name: str, actual: str) -> None:
    """Compare against `tests/golden/<name>`, or rewrite it when asked to."""
    path = GOLDEN_DIR / name
    if os.environ.get("BLOGBRIEF_REGENERATE_GOLDEN"):  # pragma: no cover - manual
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual, encoding="utf-8")
    assert path.exists(), f"missing golden file {path}"
    assert actual == path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# The golden report (spec 12)
# ---------------------------------------------------------------------------


def test_the_rendered_report_matches_the_golden_file(harness: Harness) -> None:
    """Spec 12's format, byte for byte, from fixed inputs."""
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)

    state = drive(
        harness.agent(),
        initial_state=base_state(run_id, ids),
        session_id="golden",
    )

    path = Path(state[state_keys.REPORT_PATH])
    assert path == harness.reports_directory / "2026-07-20.md"
    assert_golden("daily_brief.md", path.read_text(encoding="utf-8"))


def test_an_empty_day_matches_the_empty_golden_file(harness: Harness) -> None:
    """Spec 11.16: an empty report is still a report, and still a success."""
    run_id = harness.start_run()
    harness.seed_articles(run_id)

    state = drive(
        harness.agent(),
        initial_state=base_state(
            run_id,
            [],
            **{
                state_keys.BRIEF: DailyBrief(
                    headline="Nothing sufficiently relevant was published today.",
                    key_themes="No article cleared the thresholds.",
                    sections=[],
                ).model_dump(exclude_none=True),
                state_keys.SUMMARIZATION: {"summarized": 0, "failed": 0},
                state_keys.FETCH: {"fetched": 0, "failed": 0},
            },
        ),
        session_id="golden-empty",
    )

    path = Path(state[state_keys.REPORT_PATH])
    assert_golden("empty_brief.md", path.read_text(encoding="utf-8"))
    with harness.session_factory() as session:
        assert get_run(session, run_id).status == constants.RUN_STATUS_SUCCEEDED


def test_the_report_is_byte_identical_when_rendered_twice(harness: Harness) -> None:
    """Determinism is the milestone's whole claim (plan §7's vertical slice)."""
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)

    first = drive(harness.agent(), initial_state=base_state(run_id, ids), session_id="det-1")
    text = Path(first[state_keys.REPORT_PATH]).read_text(encoding="utf-8")

    # Re-render from the same rows, with `--force` semantics standing in for
    # the fact that the first render marked them `reported`.
    second = drive(harness.agent(), initial_state=base_state(run_id, ids), session_id="det-2")

    assert Path(second[state_keys.REPORT_PATH]).read_text(encoding="utf-8") == text


# ---------------------------------------------------------------------------
# Placement (spec 11.14 -> 12)
# ---------------------------------------------------------------------------


def test_a_selected_article_the_brief_forgot_is_still_reported(harness: Harness) -> None:
    """`llm.synthesis.require_valid_brief` warns that "the renderer will place
    them"; this is that promise."""
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)
    forgetful = DailyBrief(
        headline="h",
        key_themes="k",
        sections=[BriefSection(title="Only one", overview="o", article_ids=[ids[0]])],
    )

    state = drive(
        harness.agent(),
        initial_state=base_state(run_id, ids, **{state_keys.BRIEF: forgetful.model_dump()}),
        session_id="forgotten",
    )

    text = Path(state[state_keys.REPORT_PATH]).read_text(encoding="utf-8")
    assert f"## {WORTH_NOTING_SECTION}" in text
    assert "SQLite's WAL mode" in text
    assert "npm token leak" in text
    assert state[state_keys.REPORT]["articles"] == 6


def test_a_section_whose_articles_all_vanished_is_not_rendered(harness: Harness) -> None:
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)
    with_ghost_section = DailyBrief(
        headline="h",
        key_themes="k",
        sections=[
            BriefSection(title="Real", overview="o", article_ids=[ids[0]]),
            # Every id here is selected elsewhere, so nothing is left to place.
            BriefSection(title="Empty theme", overview="o", article_ids=[ids[0]]),
        ],
    )

    state = drive(
        harness.agent(),
        initial_state=base_state(
            run_id, ids[:1], **{state_keys.BRIEF: with_ghost_section.model_dump()}
        ),
        session_id="ghost-section",
    )

    text = Path(state[state_keys.REPORT_PATH]).read_text(encoding="utf-8")
    assert "## Empty theme" not in text
    assert state[state_keys.REPORT]["sections"] == 1


def test_a_title_already_polluted_in_the_database_renders_sanitized(
    harness: Harness,
) -> None:
    """The render-time half of the 2026-07-27 title fix (`content.titles`).

    Ingestion now sanitizes, but rows written before it did still hold whole
    listing cards, and this is the layer that keeps them out of an `###`
    heading without a data migration. The stored string is the real one, from
    the Anthropic Engineering source (scraped, not a feed).
    """
    polluted = (
        "FeaturedHow we contain Claude across productsAs agents grow more capable, "
        "so does their potential blast radius. The engineering question is how to "
        "cap it. Here’s what we’ve learned building containment for "
        "claude.ai, Claude Code, and Cowork."
    )
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)
    with harness.session_factory() as session:
        row = session.get(ArticleRow, ids[0])
        assert row is not None
        row.title = polluted
        session.commit()

    state = drive(
        harness.agent(),
        initial_state=base_state(run_id, ids),
        session_id="polluted-title",
    )
    text = Path(state[state_keys.REPORT_PATH]).read_text(encoding="utf-8")

    heading = next(line for line in text.splitlines() if line.startswith("### [Featured"))
    label = "FeaturedHow we contain Claude across productsAs agents grow more capable, " \
        "so does their potential blast radius. The engineering question is how to cap it…"
    assert heading == f"### [{label}](https://blog.example.test/vector-index)"
    assert len(label) <= constants.MAX_ARTICLE_TITLE_CHARS
    # The teaser's tail is gone, and the database is left exactly as it was:
    # this layer defends the report, it does not migrate rows.
    assert "Cowork" not in text
    assert harness.row(ids[0]).title == polluted


def test_an_article_without_a_stored_summary_is_left_out(harness: Harness) -> None:
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)

    state = drive(
        harness.agent(),
        initial_state=base_state(run_id, [*ids, "no-such-article"]),
        session_id="missing-summary",
    )

    assert state[state_keys.REPORT]["articles"] == 6


# ---------------------------------------------------------------------------
# Spec 11.15 steps 4-6: persistence, transitions, run finalization
# ---------------------------------------------------------------------------


def test_the_report_and_its_items_are_persisted(harness: Harness) -> None:
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)

    state = drive(harness.agent(), initial_state=base_state(run_id, ids), session_id="persist")

    reports = harness.report_rows()
    assert len(reports) == 1
    stored = reports[0]
    assert stored.run_id == run_id
    assert stored.file_path == state[state_keys.REPORT_PATH]
    assert stored.report_date == REPORT_DATE
    assert stored.selected_article_count == 6
    assert stored.source_count == 2
    assert stored.word_count == state[state_keys.REPORT]["word_count"]
    # Spec 9.2 keeps the structured synthesis alongside the rendered file.
    assert json.loads(stored.synthesis_json)["sections"][0]["title"] == "Retrieval and storage"

    items = sorted(harness.report_items(), key=lambda item: item.rank)
    assert [item.article_id for item in items] == ids
    assert [item.rank for item in items] == [1, 2, 3, 4, 5, 6]
    assert [item.section for item in items] == [
        "Retrieval and storage",
        "Retrieval and storage",
        "Retrieval and storage",
        "Measurement and operations",
        "Measurement and operations",
        WORTH_NOTING_SECTION,
    ]
    assert [item.allocated_words for item in items] == [110, 95, 80, 90, 45, 70]


def test_the_selected_articles_become_reported(harness: Harness) -> None:
    """Spec 11.15 step 5, and the mechanism behind cross-run dedup (15.4)."""
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)

    drive(harness.agent(), initial_state=base_state(run_id, ids), session_id="reported")

    for article_id in ids:
        assert harness.row(article_id).status == constants.ARTICLE_STATE_REPORTED


def test_the_run_is_marked_succeeded_with_its_report_path(harness: Harness) -> None:
    """Spec 11.15 step 6."""
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)

    state = drive(harness.agent(), initial_state=base_state(run_id, ids), session_id="finalize")

    with harness.session_factory() as session:
        run = get_run(session, run_id)
    assert run.status == constants.RUN_STATUS_SUCCEEDED
    assert run.completed_at is not None
    assert run.report_path == state[state_keys.REPORT_PATH]


def test_finalization_can_be_turned_off(harness: Harness) -> None:
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)

    drive(
        harness.agent(finalize_run=False),
        initial_state=base_state(run_id, ids),
        session_id="no-finalize",
    )

    with harness.session_factory() as session:
        assert get_run(session, run_id).status == constants.RUN_STATUS_RUNNING


def test_a_rerun_on_the_same_date_replaces_the_rows_rather_than_adding_to_them(
    harness: Harness,
) -> None:
    """Spec 11.15: "A rerun on the same date MAY replace the existing file"."""
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)

    drive(harness.agent(), initial_state=base_state(run_id, ids), session_id="replace-1")
    drive(harness.agent(), initial_state=base_state(run_id, ids), session_id="replace-2")

    assert len(harness.report_rows()) == 1
    assert len(harness.report_items()) == 6
    assert len(list(harness.reports_directory.glob("*.md"))) == 1


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def test_state_carries_the_report_path_and_a_flat_summary(harness: Harness) -> None:
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)

    state = drive(harness.agent(), initial_state=base_state(run_id, ids), session_id="state-shape")
    state.pop("_authors")
    state.pop(state_keys.BRIEF)  # the model's prose, written by the synthesis stage

    summary = state[state_keys.REPORT]
    assert summary["articles"] == 6
    assert summary["sections"] == 2
    assert summary["worth_noting"] == 1
    assert summary["empty"] is False
    assert summary["sources_checked"] == 2
    assert summary["new_articles"] == 6
    assert summary["analyzed"] == 6
    assert summary["failed"] == 1  # one fetch failure, from state["fetch"]

    serialized = json.dumps(state)
    for fragment in ("SQLite's WAL mode", "https://blog.example.test/sqlite-wal"):
        assert fragment not in serialized


def test_selected_ids_is_preferred_over_summary_ids(harness: Harness) -> None:
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)

    state = drive(
        harness.agent(),
        initial_state=base_state(
            run_id, ids[:1], **{state_keys.SUMMARY_IDS: ids}
        ),
        session_id="prefers-selected",
    )

    assert state[state_keys.REPORT]["articles"] == 1


def test_a_brief_that_will_not_validate_fails_the_run(harness: Harness) -> None:
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)

    with pytest.raises(ReportGenerationError, match="not a valid DailyBrief"):
        drive(
            harness.agent(),
            initial_state=base_state(run_id, ids, **{state_keys.BRIEF: {"headline": 1}}),
            session_id="bad-brief",
        )

    with harness.session_factory() as session:
        run = get_run(session, run_id)
    assert run.status == constants.RUN_STATUS_FAILED
    assert run.error_code == "REPORT_GENERATION_FAILED"


def test_selected_articles_without_a_brief_refuse_to_render(harness: Harness) -> None:
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)

    with pytest.raises(ReportGenerationError, match="produced no brief"):
        drive(
            harness.agent(),
            initial_state={state_keys.RUN_ID: run_id, state_keys.SELECTED_IDS: ids},
            session_id="no-brief",
        )


def test_the_stage_refuses_to_run_without_a_run_id(harness: Harness) -> None:
    with pytest.raises(Exception, match="run_id"):
        drive(harness.agent(), initial_state={}, session_id="no-run-id")


# ---------------------------------------------------------------------------
# Persisting the report as it is written (2026-08-14)
# ---------------------------------------------------------------------------


def test_the_report_reaches_gcs_without_the_push_stage(gcs_harness: Harness) -> None:
    """The regression test for 2026-08-14.

    Two runs that day rendered a brief and then lost it: the invocation's
    stream was torn down, `PushStateAgent` never completed, and the report died
    in the container's `/tmp`. This drives the render stage *alone* -- no push
    stage in the pipeline at all -- and the report must still be in the bucket.
    """
    run_id = gcs_harness.start_run()
    ids = gcs_harness.seed_articles(run_id)
    storage = FakeStorage()

    state = drive(
        gcs_harness.agent(storage_client=storage),
        initial_state=base_state(run_id, ids),
        session_id="persists-early",
    )

    written = Path(state[state_keys.REPORT_PATH])
    assert storage.objects[f"p/reports/{written.name}"] == written.read_bytes()


def test_the_report_is_persisted_before_the_stage_yields_its_event(
    gcs_harness: Harness,
) -> None:
    """Ordering is the whole point: after the yield is already too late.

    Everything past the yield -- the stage boundary, the trailing push -- is
    work a cancelled generator never performs.
    """
    run_id = gcs_harness.start_run()
    ids = gcs_harness.seed_articles(run_id)
    uploaded_before_event: list[bool] = []
    storage = FakeStorage()

    async def run() -> None:
        agent = gcs_harness.agent(storage_client=storage)
        runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
        await runner.session_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id="ordering",
            state=base_state(run_id, ids),
        )
        message = genai_types.Content(role="user", parts=[genai_types.Part(text="render")])
        async for _event in runner.run_async(
            user_id=USER_ID, session_id="ordering", new_message=message
        ):
            uploaded_before_event.append(bool(storage.names("copy")))

    asyncio.run(run())

    assert uploaded_before_event and all(uploaded_before_event)


def test_a_failed_early_upload_does_not_throw_away_the_brief(
    gcs_harness: Harness,
) -> None:
    """The report is on disk and the push stage will retry, so the run stands."""
    run_id = gcs_harness.start_run()
    ids = gcs_harness.seed_articles(run_id)
    storage = FakeStorage(fail_upload_of="reports/")

    state = drive(
        gcs_harness.agent(storage_client=storage),
        initial_state=base_state(run_id, ids),
        session_id="upload-fails",
    )

    assert Path(state[state_keys.REPORT_PATH]).is_file()
    assert state[state_keys.REPORT]["articles"] == len(ids)
    with gcs_harness.session_factory() as session:
        assert get_run(session, run_id).status == constants.RUN_STATUS_SUCCEEDED


def test_local_mode_never_touches_storage(harness: Harness) -> None:
    """No bucket configured means no upload attempted, as with the sync stages."""
    run_id = harness.start_run()
    ids = harness.seed_articles(run_id)
    storage = FakeStorage()

    drive(
        harness.agent(storage_client=storage),
        initial_state=base_state(run_id, ids),
        session_id="local-mode",
    )

    assert storage.calls == []
