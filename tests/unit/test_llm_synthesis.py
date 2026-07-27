"""Unit tests for `llm.synthesis` -- spec 11.14's input assembly and its two
mandatory rejections."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.db.models import ArticleScore as ArticleScoreRow
from blogbrief.db.repositories import upsert_article_score, upsert_article_summary
from blogbrief.errors import LLMInvalidStructuredOutput
from blogbrief.llm import synthesis
from blogbrief.prompts import synthesize as synthesize_prompt
from blogbrief.schemas import ArticleScore, ArticleSummary, BriefSection, DailyBrief
from tests.llm_helpers import NAIVE_NOW, add_articles, fetched_articles, make_llm_config, seed_run


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return make_llm_config(tmp_path)


@pytest.fixture
def run_id(session_factory: Callable[[], Session], config: Config) -> str:
    return seed_run(session_factory, config)


def brief(*, sections: list[BriefSection], noting: list[str] | None = None) -> DailyBrief:
    return DailyBrief(
        headline="h",
        key_themes="k",
        sections=sections,
        worth_noting_article_ids=noting or [],
    )


def summarize_into_db(
    session_factory: Callable[[], Session],
    article_id: str,
    *,
    topic: str = "rag",
    relevance: float = 0.8,
    with_score: bool = True,
) -> None:
    with session_factory() as session:
        upsert_article_summary(
            session,
            ArticleSummary(
                article_id=article_id,
                primary_topic=topic,
                key_takeaway=f"takeaway for {topic}",
                summary=f"summary for {topic}",
                why_it_matters=f"matters for {topic}",
                technical_details=[f"detail for {topic}"],
                estimated_report_words=80,
            ),
            provider=constants.LLM_PROVIDER_GOOGLE,
            model="gemini-2.5-pro",
            prompt_version="article-summary-v1",
            now=NAIVE_NOW,
        )
        if with_score:
            upsert_article_score(
                session,
                ArticleScore(
                    article_id=article_id,
                    topics=[topic],
                    relevance=relevance,
                    technical_depth=0.6,
                    commentary_value=0.4,
                    practical_value=0.5,
                    novelty=0.2,
                    reason="r",
                ),
                stage=constants.SCORE_STAGE_FULL_CONTENT,
                final_score=0.7,
                provider=constants.LLM_PROVIDER_GOOGLE,
                model="gemini-2.5-pro",
                prompt_version="article-summary-v1",
                now=NAIVE_NOW,
            )
        session.commit()


# ---------------------------------------------------------------------------
# Input assembly (spec 11.14: "structured article summaries and scores")
# ---------------------------------------------------------------------------


def test_selected_articles_are_assembled_in_the_order_given(
    session_factory, config, run_id
) -> None:
    ids = add_articles(session_factory, run_id, *fetched_articles(3))
    for index, article_id in enumerate(ids):
        summarize_into_db(session_factory, article_id, topic=f"topic-{index}")

    with session_factory() as session:
        assembled = synthesis.load_selected_articles(session, [ids[2], ids[0], ids[1]])

    assert [item.article_id for item in assembled] == [ids[2], ids[0], ids[1]]
    assert [item.primary_topic for item in assembled] == ["topic-2", "topic-0", "topic-1"]


def test_scores_and_titles_come_from_the_database(session_factory, config, run_id) -> None:
    ids = add_articles(
        session_factory, run_id, *fetched_articles(1, title="Chunking is the whole game")
    )
    summarize_into_db(session_factory, ids[0], relevance=0.83)

    with session_factory() as session:
        assembled = synthesis.load_selected_articles(session, ids)

    item = assembled[0]
    assert item.title == "Chunking is the whole game"
    assert item.source_name == "Example Engineering"
    assert item.relevance == pytest.approx(0.83)
    assert item.final_score == pytest.approx(0.7)
    assert item.technical_details == ("detail for rag",)


def test_an_article_without_a_summary_is_dropped(session_factory, config, run_id) -> None:
    """Spec 11.13 forbids selecting one, so reaching here is an upstream bug;
    sending the model an article it cannot describe is worse."""
    ids = add_articles(session_factory, run_id, *fetched_articles(2))
    summarize_into_db(session_factory, ids[0])

    with session_factory() as session:
        assembled = synthesis.load_selected_articles(session, ids)

    assert [item.article_id for item in assembled] == [ids[0]]


def test_an_unknown_article_id_is_dropped(session_factory, config, run_id) -> None:
    with session_factory() as session:
        assert synthesis.load_selected_articles(session, ["nope"]) == []


def test_duplicate_input_ids_are_collapsed(session_factory, config, run_id) -> None:
    ids = add_articles(session_factory, run_id, *fetched_articles(1))
    summarize_into_db(session_factory, ids[0])

    with session_factory() as session:
        assembled = synthesis.load_selected_articles(session, [ids[0], ids[0]])
    assert len(assembled) == 1


def test_an_article_with_no_full_content_score_still_assembles(
    session_factory, config, run_id
) -> None:
    ids = add_articles(session_factory, run_id, *fetched_articles(1))
    summarize_into_db(session_factory, ids[0], with_score=False)

    with session_factory() as session:
        assembled = synthesis.load_selected_articles(session, ids)

    assert assembled[0].relevance is None
    assert assembled[0].final_score is None


def test_the_newest_score_row_wins_when_a_prompt_version_was_bumped(
    session_factory, config, run_id
) -> None:
    """`uq_article_scores_identity` includes `prompt_version`, so re-scoring
    under a new prompt leaves two rows (spec 13.4)."""
    ids = add_articles(session_factory, run_id, *fetched_articles(1))
    summarize_into_db(session_factory, ids[0], relevance=0.4)
    with session_factory() as session:
        session.add(
            ArticleScoreRow(
                article_id=ids[0],
                stage=constants.SCORE_STAGE_FULL_CONTENT,
                topics_json="[]",
                relevance=0.95,
                technical_depth=0.5,
                commentary_value=0.5,
                practical_value=0.5,
                novelty=0.5,
                final_score=0.9,
                reason="v2",
                provider=constants.LLM_PROVIDER_GOOGLE,
                model="gemini-2.5-pro",
                prompt_version="article-summary-v2",
                created_at=NAIVE_NOW.replace(hour=23),
            )
        )
        session.commit()

    with session_factory() as session:
        assembled = synthesis.load_selected_articles(session, ids)
    assert assembled[0].relevance == pytest.approx(0.95)


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------


def test_the_prompt_names_the_usable_ids_only(session_factory, config, run_id) -> None:
    ids = add_articles(session_factory, run_id, *fetched_articles(2))
    summarize_into_db(session_factory, ids[0])

    with session_factory() as session:
        prompt = synthesis.build_prompt_for(session, ids, config=config)

    assert prompt.article_ids == (ids[0],)
    assert ids[1] not in prompt.payload


def test_an_empty_day_still_gets_a_prompt(session_factory, config, run_id) -> None:
    """Spec 11.16: an empty report is a successful run, and still needs a brief."""
    with session_factory() as session:
        prompt = synthesis.build_prompt_for(session, [], config=config)

    assert prompt.article_ids == ()
    assert synthesize_prompt.EMPTY_PAYLOAD_NOTE in prompt.payload


def test_the_word_budget_can_be_overridden(session_factory, config, run_id) -> None:
    ids = add_articles(session_factory, run_id, *fetched_articles(1))
    summarize_into_db(session_factory, ids[0])

    with session_factory() as session:
        prompt = synthesis.build_prompt_for(session, ids, config=config, word_budget=450)
    assert "report body is 450 words" in prompt.payload


def test_summary_prose_is_fenced_as_untrusted(session_factory, config, run_id) -> None:
    """It is BlogBrief's own earlier LLM output, but derived from an untrusted
    page, so it gets the same treatment (spec 17)."""
    ids = add_articles(session_factory, run_id, *fetched_articles(1))
    summarize_into_db(session_factory, ids[0])

    with session_factory() as session:
        prompt = synthesis.build_prompt_for(session, ids, config=config)

    assert "<<<BLOGBRIEF SUMMARY >>>" in prompt.payload
    assert "<<<BLOGBRIEF KEY_TAKEAWAY >>>" in prompt.payload


# ---------------------------------------------------------------------------
# Spec 11.14: "MUST reject a synthesis response containing unknown or
# duplicate article IDs"
# ---------------------------------------------------------------------------


def test_a_well_formed_brief_validates() -> None:
    findings = synthesis.validate_brief(
        brief(sections=[BriefSection(title="t", overview="o", article_ids=["a", "b"])]),
        ["a", "b"],
    )
    assert not findings.fatal
    assert findings == synthesis.BriefValidation()


def test_an_unknown_article_id_is_fatal() -> None:
    findings = synthesis.validate_brief(
        brief(sections=[BriefSection(title="t", overview="o", article_ids=["a", "ghost"])]),
        ["a"],
    )
    assert findings.unknown_ids == ("ghost",)
    assert findings.fatal


def test_a_duplicated_article_id_is_fatal() -> None:
    findings = synthesis.validate_brief(
        brief(
            sections=[
                BriefSection(title="t1", overview="o", article_ids=["a"]),
                BriefSection(title="t2", overview="o", article_ids=["a"]),
            ]
        ),
        ["a"],
    )
    assert findings.duplicate_ids == ("a",)
    assert findings.fatal


def test_an_id_in_both_a_section_and_worth_noting_is_a_duplicate() -> None:
    findings = synthesis.validate_brief(
        brief(
            sections=[BriefSection(title="t", overview="o", article_ids=["a"])],
            noting=["a"],
        ),
        ["a"],
    )
    assert findings.duplicate_ids == ("a",)


def test_an_omitted_article_is_reported_but_not_fatal() -> None:
    """Spec 11.14 rejects unknown and duplicate ids; it does not require every
    id to be placed, and M6's renderer can place a leftover."""
    findings = synthesis.validate_brief(
        brief(sections=[BriefSection(title="t", overview="o", article_ids=["a"])]),
        ["a", "b"],
    )
    assert findings.missing_ids == ("b",)
    assert not findings.fatal


def test_require_valid_brief_raises_on_unknown_ids() -> None:
    with pytest.raises(LLMInvalidStructuredOutput, match="unknown article id"):
        synthesis.require_valid_brief(
            brief(sections=[BriefSection(title="t", overview="o", article_ids=["ghost"])]),
            ["a"],
        )


def test_require_valid_brief_raises_on_duplicates() -> None:
    with pytest.raises(LLMInvalidStructuredOutput, match="duplicated article id"):
        synthesis.require_valid_brief(
            brief(
                sections=[BriefSection(title="t", overview="o", article_ids=["a", "a"])]
            ),
            ["a"],
        )


def test_require_valid_brief_returns_the_brief_when_it_is_usable() -> None:
    original = brief(sections=[BriefSection(title="t", overview="o", article_ids=["a"])])
    assert synthesis.require_valid_brief(original, ["a"]) is original


def test_an_empty_brief_for_an_empty_day_is_valid() -> None:
    assert not synthesis.validate_brief(brief(sections=[]), []).fatal
