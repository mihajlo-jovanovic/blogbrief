"""Unit tests for spec 11.13's deterministic selection.

Spec 11.13's last line is the requirement these tests exist for: "The selector
MUST be fully unit tested without LLM calls." Nothing here touches a database,
a clock, a model, or the filesystem -- `selector.Candidate` is a plain record,
which is the whole point of keeping the algorithm pure.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from blogbrief import constants
from blogbrief.config import Editorial
from blogbrief.prompts.synthesize import build_prompt
from blogbrief.scoring.selector import (
    EXCLUDED_ARTICLE_CAP,
    EXCLUDED_BELOW_MINIMUM_FINAL_SCORE,
    EXCLUDED_BELOW_MINIMUM_RELEVANCE,
    EXCLUDED_DUPLICATE_URL,
    EXCLUDED_NO_SUMMARY,
    EXCLUDED_TOPIC_CAP,
    EXCLUDED_WORD_BUDGET,
    UNTOPICED,
    Candidate,
    Exclusion,
    allocated_words_for,
    article_word_budget,
    connective_word_reserve,
    eligible_candidates,
    exclusion_reason,
    rank_candidates,
    select_articles,
    sort_key,
)
from tests.conftest import make_config

NOW = datetime(2026, 7, 20, 12, 0, tzinfo=UTC)

# Permissive by default so each test constrains exactly the one thing it is
# about. Individual tests tighten what they need.
OPEN = Editorial(
    minimum_relevance=0.0,
    minimum_final_score=0.0,
    maximum_articles=100,
    maximum_articles_per_topic=100,
    minimum_distinct_sources=0,
    report_word_budget=100_000,
)


def candidate(
    article_id: str,
    *,
    final_score: float = 0.9,
    relevance: float = 0.9,
    source_id: str = "source-a",
    topic: str = "topic-a",
    url: str | None = None,
    published_at: datetime | None = NOW,
    words: int = 100,
    has_summary: bool = True,
) -> Candidate:
    return Candidate(
        article_id=article_id,
        source_id=source_id,
        canonical_url=url if url is not None else f"https://example.test/{article_id}",
        relevance=relevance,
        final_score=final_score,
        primary_topic=topic,
        published_at=published_at,
        estimated_report_words=words,
        has_summary=has_summary,
    )


def ids(selection) -> list[str]:  # type: ignore[no-untyped-def]
    return list(selection.article_ids)


# ---------------------------------------------------------------------------
# Ordering (spec 11.13's four-level chain)
# ---------------------------------------------------------------------------


def test_final_score_descending_is_the_primary_order() -> None:
    ranked = rank_candidates(
        [candidate("low", final_score=0.10), candidate("high", final_score=0.90)]
    )
    assert [item.article_id for item in ranked] == ["high", "low"]


def test_relevance_breaks_a_final_score_tie() -> None:
    ranked = rank_candidates(
        [
            candidate("less", final_score=0.5, relevance=0.60),
            candidate("more", final_score=0.5, relevance=0.95),
        ]
    )
    assert [item.article_id for item in ranked] == ["more", "less"]


def test_publication_date_descending_breaks_a_relevance_tie() -> None:
    ranked = rank_candidates(
        [
            candidate("older", published_at=NOW - timedelta(days=3)),
            candidate("newer", published_at=NOW),
        ]
    )
    assert [item.article_id for item in ranked] == ["newer", "older"]


def test_undated_articles_sort_last_among_equals() -> None:
    """Spec 11.13: "Publication date descending, nulls last"."""
    ranked = rank_candidates(
        [
            candidate("undated", published_at=None),
            candidate("ancient", published_at=datetime(1999, 1, 1, tzinfo=UTC)),
        ]
    )
    assert [item.article_id for item in ranked] == ["ancient", "undated"]


def test_canonical_url_ascending_is_the_final_tie_breaker() -> None:
    ranked = rank_candidates(
        [
            candidate("z", url="https://example.test/z"),
            candidate("a", url="https://example.test/a"),
        ]
    )
    assert [item.article_id for item in ranked] == ["a", "z"]


def test_a_naive_publication_date_is_read_as_utc() -> None:
    """The application stores naive UTC (spec 9.1); mixing the two must not
    silently reorder anything."""
    naive_newer = candidate("naive", published_at=datetime(2026, 7, 20, 13, 0))
    aware_older = candidate("aware", published_at=datetime(2026, 7, 20, 12, 0, tzinfo=UTC))
    ranked = rank_candidates([aware_older, naive_newer])
    assert [item.article_id for item in ranked] == ["naive", "aware"]


def test_the_ordering_is_total_so_input_order_cannot_matter() -> None:
    """Determinism is the requirement, so shuffle the input and re-rank."""
    pool = [
        candidate(
            f"a{index}",
            final_score=round(0.4 + (index % 4) * 0.1, 4),
            relevance=round(0.5 + (index % 3) * 0.1, 4),
            published_at=None if index % 5 == 0 else NOW - timedelta(days=index % 7),
        )
        for index in range(40)
    ]
    expected = [item.article_id for item in rank_candidates(pool)]

    shuffler = random.Random(20260720)
    for _ in range(25):
        shuffled = list(pool)
        shuffler.shuffle(shuffled)
        assert [item.article_id for item in rank_candidates(shuffled)] == expected


def test_sort_key_is_exactly_the_specs_chain() -> None:
    key = sort_key(candidate("a", final_score=0.8, relevance=0.7))
    assert key[0] == pytest.approx(-0.8)
    assert key[1] == pytest.approx(-0.7)
    assert key[2][0] == 0  # dated articles sort before undated ones
    assert key[3] == "https://example.test/a"


# ---------------------------------------------------------------------------
# Eligibility (spec 11.12's last clause)
# ---------------------------------------------------------------------------


def test_eligibility_needs_relevance_score_and_a_summary() -> None:
    editorial = Editorial(minimum_relevance=0.55, minimum_final_score=0.58)

    assert exclusion_reason(candidate("ok"), editorial) is None
    assert (
        exclusion_reason(candidate("dim", relevance=0.54), editorial)
        == EXCLUDED_BELOW_MINIMUM_RELEVANCE
    )
    assert (
        exclusion_reason(candidate("weak", final_score=0.57), editorial)
        == EXCLUDED_BELOW_MINIMUM_FINAL_SCORE
    )
    assert (
        exclusion_reason(candidate("bare", has_summary=False), editorial)
        == EXCLUDED_NO_SUMMARY
    )


def test_the_thresholds_are_inclusive() -> None:
    editorial = Editorial(minimum_relevance=0.55, minimum_final_score=0.58)
    exactly = candidate("edge", relevance=0.55, final_score=0.58)
    assert exclusion_reason(exactly, editorial) is None


def test_a_missing_summary_is_reported_before_a_low_score() -> None:
    """A data problem is more useful in a log than an editorial judgement."""
    editorial = Editorial(minimum_relevance=0.55, minimum_final_score=0.58)
    both = candidate("both", relevance=0.1, final_score=0.1, has_summary=False)
    assert exclusion_reason(both, editorial) == EXCLUDED_NO_SUMMARY


def test_a_duplicate_canonical_url_keeps_the_higher_ranked_row() -> None:
    """Spec 11.13: "no duplicate canonical URLs"."""
    shared = "https://example.test/same"
    eligible, excluded = eligible_candidates(
        [
            candidate("loser", final_score=0.5, url=shared),
            candidate("winner", final_score=0.9, url=shared),
        ],
        OPEN,
    )
    assert [item.article_id for item in eligible] == ["winner"]
    assert excluded == (Exclusion("loser", EXCLUDED_DUPLICATE_URL),)


# ---------------------------------------------------------------------------
# Caps
# ---------------------------------------------------------------------------


def test_the_article_cap_is_enforced() -> None:
    editorial = Editorial(
        minimum_relevance=0.0,
        minimum_final_score=0.0,
        maximum_articles=3,
        maximum_articles_per_topic=100,
        minimum_distinct_sources=0,
        report_word_budget=100_000,
    )
    pool = [candidate(f"a{i}", final_score=1 - i / 100) for i in range(10)]

    selection = select_articles(pool, editorial)

    assert ids(selection) == ["a0", "a1", "a2"]
    assert selection.reason_counts == {EXCLUDED_ARTICLE_CAP: 7}


def test_the_per_topic_cap_is_enforced() -> None:
    editorial = Editorial(
        minimum_relevance=0.0,
        minimum_final_score=0.0,
        maximum_articles=100,
        maximum_articles_per_topic=2,
        minimum_distinct_sources=0,
        report_word_budget=100_000,
    )
    pool = [
        candidate("a0", final_score=0.99, topic="databases"),
        candidate("a1", final_score=0.98, topic="databases"),
        candidate("a2", final_score=0.97, topic="databases"),
        candidate("a3", final_score=0.96, topic="security"),
    ]

    selection = select_articles(pool, editorial)

    assert ids(selection) == ["a0", "a1", "a3"]
    assert selection.reason_counts == {EXCLUDED_TOPIC_CAP: 1}


def test_topic_matching_ignores_case_and_surrounding_space() -> None:
    editorial = Editorial(
        minimum_relevance=0.0,
        minimum_final_score=0.0,
        maximum_articles_per_topic=1,
        minimum_distinct_sources=0,
        report_word_budget=100_000,
    )
    pool = [
        candidate("a0", final_score=0.9, topic="Databases"),
        candidate("a1", final_score=0.8, topic="  databases "),
    ]
    assert ids(select_articles(pool, editorial)) == ["a0"]


def test_articles_without_a_topic_share_one_bucket() -> None:
    editorial = Editorial(
        minimum_relevance=0.0,
        minimum_final_score=0.0,
        maximum_articles_per_topic=1,
        minimum_distinct_sources=0,
        report_word_budget=100_000,
    )
    pool = [candidate("a0", final_score=0.9, topic=""), candidate("a1", final_score=0.8, topic="")]

    selection = select_articles(pool, editorial)

    assert ids(selection) == ["a0"]
    assert selection.selected[0].candidate.topic_key == UNTOPICED


def test_the_word_budget_stops_the_fill() -> None:
    editorial = Editorial(
        minimum_relevance=0.0,
        minimum_final_score=0.0,
        maximum_articles=100,
        maximum_articles_per_topic=100,
        minimum_distinct_sources=0,
        report_word_budget=400,  # 400 - max(80, 100) = 300 words of articles
    )
    pool = [candidate(f"a{i}", final_score=1 - i / 100, words=200) for i in range(4)]

    selection = select_articles(pool, editorial)

    assert selection.word_budget == 300
    assert ids(selection) == ["a0"]
    assert selection.allocated_words == 200
    assert selection.reason_counts == {EXCLUDED_WORD_BUDGET: 3}


def test_the_fill_pass_keeps_going_past_an_article_that_does_not_fit() -> None:
    """Spec 11.13 says to *fill* the budget, so one over-long article must not
    end the pass while shorter ones would still fit."""
    editorial = Editorial(
        minimum_relevance=0.0,
        minimum_final_score=0.0,
        maximum_articles=100,
        maximum_articles_per_topic=100,
        minimum_distinct_sources=0,
        report_word_budget=400,  # 300 words of articles
    )
    pool = [
        candidate("big-1", final_score=0.99, words=200),
        candidate("big-2", final_score=0.98, words=200),
        candidate("small", final_score=0.97, words=50),
    ]

    selection = select_articles(pool, editorial)

    assert ids(selection) == ["big-1", "small"]
    assert selection.allocated_words == 250


def test_the_top_ranked_article_is_selected_even_if_it_blows_the_budget() -> None:
    """Spec 11.16 reserves the empty report for "no articles qualified"; one
    over-long estimate is not that."""
    editorial = Editorial(
        minimum_relevance=0.0,
        minimum_final_score=0.0,
        minimum_distinct_sources=0,
        report_word_budget=100,
    )
    selection = select_articles([candidate("huge", words=10_000)], editorial)

    assert ids(selection) == ["huge"]
    assert selection.allocated_words == constants.MAXIMUM_ARTICLE_REPORT_WORDS


# ---------------------------------------------------------------------------
# Source diversity (spec 11.13's first pass)
# ---------------------------------------------------------------------------


def test_the_diversity_pass_reaches_into_a_second_source() -> None:
    editorial = Editorial(
        minimum_relevance=0.0,
        minimum_final_score=0.0,
        maximum_articles=2,
        maximum_articles_per_topic=100,
        minimum_distinct_sources=2,
        report_word_budget=100_000,
    )
    pool = [
        candidate("a0", final_score=0.99, source_id="alpha"),
        candidate("a1", final_score=0.98, source_id="alpha"),
        candidate("b0", final_score=0.10, source_id="beta"),
    ]

    selection = select_articles(pool, editorial)

    # Without the diversity pass this would be alpha's two articles.
    assert ids(selection) == ["a0", "b0"]
    assert selection.distinct_sources == 2


def test_diversity_never_reorders_the_report() -> None:
    """The diversity pass changes *which* articles appear, never their order:
    the selected set is re-sorted into spec 11.13's rank order at the end."""
    editorial = Editorial(
        minimum_relevance=0.0,
        minimum_final_score=0.0,
        maximum_articles=3,
        minimum_distinct_sources=3,
        report_word_budget=100_000,
    )
    pool = [
        candidate("a0", final_score=0.99, source_id="alpha"),
        candidate("b0", final_score=0.80, source_id="beta"),
        candidate("c0", final_score=0.60, source_id="gamma"),
    ]

    selection = select_articles(pool, editorial)

    assert ids(selection) == ["a0", "b0", "c0"]
    assert [item.rank for item in selection.selected] == [1, 2, 3]


def test_diversity_is_satisfied_as_far_as_it_can_be_when_sources_run_out() -> None:
    """"...until `minimum_distinct_sources` is met or impossible"."""
    editorial = Editorial(
        minimum_relevance=0.0,
        minimum_final_score=0.0,
        maximum_articles=2,
        minimum_distinct_sources=5,
        report_word_budget=100_000,
    )
    pool = [candidate("a0", final_score=0.9), candidate("a1", final_score=0.8)]

    selection = select_articles(pool, editorial)

    assert ids(selection) == ["a0", "a1"]
    assert selection.distinct_sources == 1


def test_diversity_does_not_overrun_the_article_cap() -> None:
    editorial = Editorial(
        minimum_relevance=0.0,
        minimum_final_score=0.0,
        maximum_articles=1,
        minimum_distinct_sources=3,
        report_word_budget=100_000,
    )
    pool = [
        candidate("a0", final_score=0.99, source_id="alpha"),
        candidate("b0", final_score=0.98, source_id="beta"),
        candidate("c0", final_score=0.97, source_id="gamma"),
    ]

    selection = select_articles(pool, editorial)

    assert ids(selection) == ["a0"]


def test_diversity_respects_the_topic_cap() -> None:
    editorial = Editorial(
        minimum_relevance=0.0,
        minimum_final_score=0.0,
        maximum_articles=5,
        maximum_articles_per_topic=1,
        minimum_distinct_sources=2,
        report_word_budget=100_000,
    )
    pool = [
        candidate("a0", final_score=0.99, source_id="alpha", topic="shared"),
        candidate("b0", final_score=0.98, source_id="beta", topic="shared"),
        candidate("b1", final_score=0.50, source_id="beta", topic="other"),
    ]

    selection = select_articles(pool, editorial)

    assert ids(selection) == ["a0", "b1"]


# ---------------------------------------------------------------------------
# Degenerate inputs
# ---------------------------------------------------------------------------


def test_no_candidates_selects_nothing_without_complaining() -> None:
    """Spec 11.16: an empty report is a successful run."""
    selection = select_articles([], Editorial())

    assert selection.selected == ()
    assert selection.excluded == ()
    assert selection.reason_counts == {}
    assert selection.distinct_sources == 0
    assert selection.allocated_words == 0


def test_every_candidate_ineligible_selects_nothing_and_says_why() -> None:
    editorial = Editorial(minimum_relevance=0.55, minimum_final_score=0.58)
    pool = [
        candidate("dim", relevance=0.10, final_score=0.90),
        candidate("weak", relevance=0.90, final_score=0.10),
        candidate("bare", has_summary=False),
    ]

    selection = select_articles(pool, editorial)

    assert selection.selected == ()
    assert selection.reason_counts == {
        EXCLUDED_NO_SUMMARY: 1,
        EXCLUDED_BELOW_MINIMUM_RELEVANCE: 1,
        EXCLUDED_BELOW_MINIMUM_FINAL_SCORE: 1,
    }


def test_every_offered_candidate_is_either_selected_or_excluded_exactly_once() -> None:
    """The accounting has to close: spec 16.2 wants selection counts *and*
    exclusion reasons, and an article in neither list is invisible."""
    editorial = Editorial(
        minimum_relevance=0.55,
        minimum_final_score=0.58,
        maximum_articles=4,
        maximum_articles_per_topic=2,
        minimum_distinct_sources=2,
        report_word_budget=600,
    )
    pool = [
        candidate(
            f"a{index}",
            final_score=round(0.3 + index * 0.05, 4),
            relevance=round(0.4 + index * 0.04, 4),
            source_id=f"source-{index % 3}",
            topic=f"topic-{index % 2}",
            words=60 + index * 10,
        )
        for index in range(12)
    ]

    selection = select_articles(pool, editorial)

    accounted = [item.article_id for item in selection.selected]
    accounted += [item.article_id for item in selection.excluded]
    assert sorted(accounted) == sorted(item.article_id for item in pool)
    assert len(accounted) == len(set(accounted))


def test_the_same_input_always_produces_the_same_selection() -> None:
    editorial = Editorial(
        minimum_relevance=0.5,
        minimum_final_score=0.5,
        maximum_articles=5,
        maximum_articles_per_topic=2,
        minimum_distinct_sources=2,
        report_word_budget=800,
    )
    pool = [
        candidate(
            f"a{index}",
            final_score=round(0.5 + (index % 5) * 0.05, 4),
            relevance=round(0.6 + (index % 4) * 0.05, 4),
            source_id=f"source-{index % 4}",
            topic=f"topic-{index % 3}",
            words=70,
            published_at=None if index % 6 == 0 else NOW - timedelta(hours=index),
        )
        for index in range(30)
    ]
    expected = ids(select_articles(pool, editorial))

    shuffler = random.Random(11)
    for _ in range(20):
        shuffled = list(pool)
        shuffler.shuffle(shuffled)
        assert ids(select_articles(shuffled, editorial)) == expected


# ---------------------------------------------------------------------------
# Word-budget arithmetic
# ---------------------------------------------------------------------------


def test_the_connective_reserve_is_a_quarter_with_a_floor() -> None:
    assert connective_word_reserve(900) == 225
    assert connective_word_reserve(100) == constants.MINIMUM_CONNECTIVE_WORDS


def test_the_article_budget_is_what_is_left_over() -> None:
    assert article_word_budget(Editorial(report_word_budget=900)) == 675


def test_the_article_budget_never_goes_below_one_article() -> None:
    tiny = article_word_budget(Editorial(report_word_budget=1))
    assert tiny == constants.MINIMUM_ARTICLE_REPORT_WORDS


def test_the_models_word_estimate_is_clamped_both_ways() -> None:
    """Spec 11.11 documents 40-200 but nothing enforces it at the boundary."""
    assert allocated_words_for(5) == constants.MINIMUM_ARTICLE_REPORT_WORDS
    assert allocated_words_for(5_000) == constants.MAXIMUM_ARTICLE_REPORT_WORDS
    assert allocated_words_for(120) == 120


def test_the_synthesis_prompt_reserves_exactly_what_the_selector_holds_back(
    tmp_path: Path,
) -> None:
    """The two halves of one budget, from one function -- so they cannot drift."""
    config = make_config(tmp_path, editorial={"report_word_budget": 900})

    prompt = build_prompt([], config=config)

    assert f"roughly {connective_word_reserve(900)} words" in prompt.payload
    assert article_word_budget(config.editorial) + connective_word_reserve(900) == 900
