"""Integration tests for `RankSelectAgent` (spec 11.12-11.13, plan §3).

The algorithm itself is exhaustively covered in
`tests/unit/test_scoring_selector.py` without a database. What is under test
here is the wiring: what the stage reads out of SQLite, what it writes into
session state, what it records on the `runs` row, and spec 15.4's rules about
which articles a later run may still select. No model is involved -- selection
makes no LLM call at all.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest
from google.adk.runners import InMemoryRunner
from google.genai import types as genai_types
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from blogbrief import constants
from blogbrief.blogwatcher.repository import BlogWatcherArticle
from blogbrief.config import Config
from blogbrief.db.models import Article as ArticleRow
from blogbrief.errors import BlogBriefError
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.ingestion.runs import get_run
from blogbrief.scoring import selector
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.rank_select import RankSelectAgent
from tests.llm_helpers import (
    add_articles,
    make_llm_config,
    record_report,
    seed_run,
    summarize_article,
)

APP_NAME = "blogbrief_m6_select"
USER_ID = "test-user"

#: The date the dedup tests generate their report for. Pinned, because "already
#: reported" is now a question about report *dates* -- see `scoring.selection`.
TODAY = date(2026, 7, 26)
YESTERDAY = TODAY - timedelta(days=1)


@dataclass
class FakeIngestionAdapter:
    """The selection stage never scans; this only satisfies the deps bundle."""

    def scan(self, **kwargs: Any) -> Any:
        raise AssertionError("the selection stage must not run a scan")

    def list_articles(self) -> list[BlogWatcherArticle]:
        return []


@dataclass
class Harness:
    config: Config
    deps: IngestionDependencies
    session_factory: Callable[[], Session]

    def summarize(self, article_id: str, **kwargs: Any) -> float:
        return summarize_article(
            self.session_factory, article_id, config=self.config, **kwargs
        )

    def row(self, article_id: str) -> ArticleRow:
        with self.session_factory() as session:
            row = session.get(ArticleRow, article_id)
            assert row is not None
            return row


@pytest.fixture
def harness(tmp_path: Path, application_engine: Engine) -> Harness:
    config = make_llm_config(
        tmp_path,
        editorial={
            "minimum_relevance": 0.55,
            "minimum_final_score": 0.58,
            "maximum_articles": 10,
            "maximum_articles_per_topic": 4,
            "minimum_distinct_sources": 1,
            "report_word_budget": 900,
        },
    )
    factory = sessionmaker(bind=application_engine, expire_on_commit=False)
    return Harness(
        config=config,
        deps=IngestionDependencies(
            config=config, adapter=FakeIngestionAdapter(), session_factory=factory
        ),
        session_factory=factory,
    )


def drive(agent: Any, *, initial_state: dict[str, Any], session_id: str) -> dict[str, Any]:
    return asyncio.run(_drive(agent, initial_state=initial_state, session_id=session_id))


async def _drive(agent: Any, *, initial_state: dict[str, Any], session_id: str) -> dict[str, Any]:
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id, state=initial_state
    )
    message = genai_types.Content(role="user", parts=[genai_types.Part(text="select")])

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


def test_the_stage_writes_ranked_selected_ids_and_a_count_summary(harness: Harness) -> None:
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(
        harness.session_factory, run_id, {"slug": "a"}, {"slug": "b"}, {"slug": "c"}
    )
    harness.summarize(ids[0], relevance=0.70, primary_topic="databases")
    harness.summarize(ids[1], relevance=0.95, primary_topic="retrieval")
    harness.summarize(ids[2], relevance=0.60, primary_topic="security")

    state = drive(
        RankSelectAgent(deps=harness.deps),
        initial_state={state_keys.RUN_ID: run_id, state_keys.SUMMARY_IDS: ids},
        session_id="select-happy",
    )

    assert state["_authors"] == ["rank_select"]
    # Highest relevance first: spec 11.13 ranks by final score, which relevance
    # dominates at weight 0.50.
    assert state[state_keys.SELECTED_IDS] == [ids[1], ids[0], ids[2]]

    summary = state[state_keys.SELECTION]
    assert summary["considered"] == 3
    assert summary["selected"] == 3
    assert summary["distinct_topics"] == 3
    assert summary["word_budget"] == 675
    assert summary["allocated_words"] == 300
    assert summary["excluded"] == {}


def test_the_run_row_records_how_many_articles_were_selected(harness: Harness) -> None:
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(harness.session_factory, run_id, {"slug": "a"}, {"slug": "b"})
    harness.summarize(ids[0])
    harness.summarize(ids[1], relevance=0.10)  # below minimum_relevance

    drive(
        RankSelectAgent(deps=harness.deps),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="select-count",
    )

    with harness.session_factory() as session:
        assert get_run(session, run_id).selected_count == 1


def test_selection_changes_no_article_state(harness: Harness) -> None:
    """The `reported` transition belongs to the render stage (spec 11.15)."""
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(harness.session_factory, run_id, {"slug": "a"})
    harness.summarize(ids[0])

    drive(
        RankSelectAgent(deps=harness.deps),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="select-no-transition",
    )

    assert harness.row(ids[0]).status == constants.ARTICLE_STATE_SUMMARIZED


# ---------------------------------------------------------------------------
# What the database contributes
# ---------------------------------------------------------------------------


def test_an_article_with_no_score_cannot_be_ranked_and_is_counted(harness: Harness) -> None:
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(harness.session_factory, run_id, {"slug": "a"}, {"slug": "b"})
    harness.summarize(ids[0])
    with harness.session_factory() as session:
        row = session.get(ArticleRow, ids[1])
        assert row is not None
        row.status = constants.ARTICLE_STATE_SUMMARIZED  # summarized, never scored
        session.commit()

    state = drive(
        RankSelectAgent(deps=harness.deps),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="select-unscored",
    )

    assert state[state_keys.SELECTED_IDS] == [ids[0]]
    assert state[state_keys.SELECTION]["unscored"] == 1
    assert state[state_keys.SELECTION]["considered"] == 2


def test_the_final_score_is_recomputed_under_the_current_editorial_weights(
    tmp_path: Path, application_engine: Engine
) -> None:
    """`article_scores.final_score` records what the formula produced when the
    score was written; ranking recomputes it, so retuning the weights retunes
    tomorrow's report without rewriting a single row."""
    factory = sessionmaker(bind=application_engine, expire_on_commit=False)
    technical = make_llm_config(
        tmp_path,
        editorial={"technical_weight": 1.0, "commentary_weight": 0.0, "maximum_articles": 1},
    )
    deps = IngestionDependencies(
        config=technical, adapter=FakeIngestionAdapter(), session_factory=factory
    )

    run_id = seed_run(factory, technical)
    ids = add_articles(factory, run_id, {"slug": "deep"}, {"slug": "chatty"})
    # Identical relevance; they differ only in the editorial dimensions.
    summarize_article(
        factory,
        ids[0],
        config=technical,
        relevance=0.8,
        technical_depth=1.0,
        commentary_value=0.0,
        primary_topic="deep",
    )
    summarize_article(
        factory,
        ids[1],
        config=technical,
        relevance=0.8,
        technical_depth=0.0,
        commentary_value=1.0,
        primary_topic="chatty",
    )

    technical_state = drive(
        RankSelectAgent(deps=deps),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="weights-technical",
    )
    assert technical_state[state_keys.SELECTED_IDS] == [ids[0]]

    # Same rows, opposite editorial split -- and the other article wins.
    commentary = make_llm_config(
        tmp_path,
        editorial={"technical_weight": 0.0, "commentary_weight": 1.0, "maximum_articles": 1},
    )
    commentary_state = drive(
        RankSelectAgent(
            deps=IngestionDependencies(
                config=commentary, adapter=FakeIngestionAdapter(), session_factory=factory
            )
        ),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="weights-commentary",
    )
    assert commentary_state[state_keys.SELECTED_IDS] == [ids[1]]


def test_the_primary_topic_comes_from_the_stored_summary(harness: Harness) -> None:
    """`maximum_articles_per_topic` counts against `article_summaries`."""
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(
        harness.session_factory, run_id, {"slug": "a"}, {"slug": "b"}, {"slug": "c"}
    )
    for index, article_id in enumerate(ids):
        harness.summarize(article_id, relevance=0.9 - index * 0.05, primary_topic="databases")

    state = drive(
        RankSelectAgent(deps=harness.deps, eligible_states=None),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="select-topic-cap",
    )

    # maximum_articles_per_topic is 4 in this harness, so all three survive;
    # what is asserted is that they were bucketed together at all.
    assert state[state_keys.SELECTION]["distinct_topics"] == 1


# ---------------------------------------------------------------------------
# Spec 15.4: what a later run may still select
# ---------------------------------------------------------------------------


def test_an_article_an_earlier_report_used_is_not_selected_again(harness: Harness) -> None:
    """Spec 15.4: "`reported` articles MUST not appear again unless `--force`".

    Across days, which is the case that clause is about: yesterday's report
    claimed this article, and today's may not have it back.
    """
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(harness.session_factory, run_id, {"slug": "a"}, {"slug": "b"})
    harness.summarize(ids[0], status=constants.ARTICLE_STATE_REPORTED)
    harness.summarize(ids[1])
    record_report(harness.session_factory, run_id, [ids[0]], report_date=YESTERDAY)

    state = drive(
        RankSelectAgent(deps=harness.deps, report_date=TODAY),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="select-dedup",
    )

    assert state[state_keys.SELECTED_IDS] == [ids[1]]


def test_the_same_days_report_is_contested_again_by_a_second_run(harness: Harness) -> None:
    """The defect this rule exists for.

    Spec 11.15 lets a rerun "replace the existing file after generating a
    complete new report", and `persist_report` deletes this date's rows to do
    it. If the morning's articles stayed excluded on status alone, the
    replacement would be assembled from the next-best set and the day's report
    would silently demote itself -- so the members of the report about to be
    replaced are candidates again, and unchanged scores re-elect them.
    """
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(
        harness.session_factory, run_id, {"slug": "top"}, {"slug": "second"}, {"slug": "third"}
    )
    harness.summarize(ids[0], relevance=0.95, status=constants.ARTICLE_STATE_REPORTED)
    harness.summarize(ids[1], relevance=0.90, status=constants.ARTICLE_STATE_REPORTED)
    harness.summarize(ids[2], relevance=0.60)
    record_report(harness.session_factory, run_id, ids[:2], report_date=TODAY)

    second_run = seed_run(harness.session_factory, harness.config)
    state = drive(
        RankSelectAgent(deps=harness.deps, report_date=TODAY),
        initial_state={state_keys.RUN_ID: second_run},
        session_id="select-same-day-rerun",
    )

    assert state[state_keys.SELECTED_IDS] == [ids[0], ids[1], ids[2]]


def test_a_reported_article_in_no_report_at_all_is_selectable_again(harness: Harness) -> None:
    """Healing the damage the defect already did.

    `_delete_existing` drops the replaced report's `report_items` without
    resetting the articles it named, so a database that lived through the bug
    holds `reported` articles belonging to no report. Membership decides, and
    they have none, so they are back in the pool.
    """
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(harness.session_factory, run_id, {"slug": "orphan"})
    harness.summarize(ids[0], status=constants.ARTICLE_STATE_REPORTED)

    state = drive(
        RankSelectAgent(deps=harness.deps, report_date=TODAY),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="select-orphan",
    )

    assert state[state_keys.SELECTED_IDS] == [ids[0]]


def test_force_reopens_an_article_an_earlier_report_used(harness: Harness) -> None:
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(harness.session_factory, run_id, {"slug": "a"})
    harness.summarize(ids[0], status=constants.ARTICLE_STATE_REPORTED)
    record_report(harness.session_factory, run_id, ids, report_date=YESTERDAY)

    state = drive(
        RankSelectAgent(deps=harness.deps, report_date=TODAY),
        initial_state={state_keys.RUN_ID: run_id, state_keys.FORCE: True},
        session_id="select-force",
    )

    assert state[state_keys.SELECTED_IDS] == [ids[0]]


def test_a_summary_left_by_an_earlier_run_is_still_selectable(harness: Harness) -> None:
    """Spec 15.4: "`summarized` articles MAY be selected without repeating
    summarization" -- so the pool is not limited to this run's `summary_ids`."""
    first_run = seed_run(harness.session_factory, harness.config)
    ids = add_articles(harness.session_factory, first_run, {"slug": "yesterday"})
    harness.summarize(ids[0])

    second_run = seed_run(harness.session_factory, harness.config)
    state = drive(
        RankSelectAgent(deps=harness.deps),
        initial_state={state_keys.RUN_ID: second_run, state_keys.SUMMARY_IDS: []},
        session_id="select-carry-over",
    )

    assert state[state_keys.SELECTED_IDS] == [ids[0]]


# ---------------------------------------------------------------------------
# Degenerate days and wiring
# ---------------------------------------------------------------------------


def test_selecting_nothing_is_a_normal_result(harness: Harness) -> None:
    """Spec 11.16: an empty report is a successful run."""
    run_id = seed_run(harness.session_factory, harness.config)

    state = drive(
        RankSelectAgent(deps=harness.deps),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="select-empty",
    )

    assert state[state_keys.SELECTED_IDS] == []
    assert state[state_keys.SELECTION]["selected"] == 0
    with harness.session_factory() as session:
        assert get_run(session, run_id).status == constants.RUN_STATUS_RUNNING


def test_every_exclusion_reason_reaches_the_summary(harness: Harness) -> None:
    """Spec 16.2: "selection counts and exclusion reasons"."""
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(
        harness.session_factory, run_id, {"slug": "good"}, {"slug": "dim"}, {"slug": "weak"}
    )
    harness.summarize(ids[0])
    harness.summarize(ids[1], relevance=0.10)
    harness.summarize(ids[2], relevance=0.60, technical_depth=0.0, practical_value=0.0,
                      novelty=0.0, commentary_value=0.0)

    state = drive(
        RankSelectAgent(deps=harness.deps),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="select-reasons",
    )

    excluded = state[state_keys.SELECTION]["excluded"]
    assert excluded[selector.EXCLUDED_BELOW_MINIMUM_RELEVANCE] == 1
    assert excluded[selector.EXCLUDED_BELOW_MINIMUM_FINAL_SCORE] == 1


def test_session_state_carries_only_ids_and_small_scalars(harness: Harness) -> None:
    """Plan §3 rule 3, checked again at the stage that could most easily break
    it: a selection summary must not carry titles, URLs, or prose."""
    run_id = seed_run(harness.session_factory, harness.config)
    ids = add_articles(
        harness.session_factory, run_id, {"slug": "a", "title": "Chunking is the whole game"}
    )
    harness.summarize(ids[0])

    state = drive(
        RankSelectAgent(deps=harness.deps),
        initial_state={state_keys.RUN_ID: run_id},
        session_id="select-state-shape",
    )
    state.pop("_authors")

    serialized = json.dumps(state)
    assert len(serialized) < 2_000
    for fragment in ("Chunking is the whole game", "https://blog.example.test", "Takeaway"):
        assert fragment not in serialized


def test_the_stage_refuses_to_run_without_a_run_id(harness: Harness) -> None:
    with pytest.raises(BlogBriefError, match="run_id"):
        drive(
            RankSelectAgent(deps=harness.deps),
            initial_state={},
            session_id="select-no-run",
        )
