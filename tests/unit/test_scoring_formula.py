"""Unit tests for spec 11.12's scoring formula."""

from __future__ import annotations

import pytest

from blogbrief.config import Editorial
from blogbrief.schemas import ArticleScore
from blogbrief.scoring.formula import (
    ScoreDimensions,
    clamp_unit,
    compute_final_score,
    editorial_component,
)

DEFAULT = Editorial()


def dims(**overrides: float) -> ScoreDimensions:
    data = {
        "relevance": 0.0,
        "technical_depth": 0.0,
        "commentary_value": 0.0,
        "practical_value": 0.0,
        "novelty": 0.0,
    }
    data.update(overrides)
    return ScoreDimensions(**data)  # type: ignore[arg-type]


def test_all_ones_scores_one() -> None:
    """The four spec weights sum to 1.0, so a perfect article scores 1.0."""
    perfect = dims(
        relevance=1.0,
        technical_depth=1.0,
        commentary_value=1.0,
        practical_value=1.0,
        novelty=1.0,
    )
    assert compute_final_score(perfect, DEFAULT) == pytest.approx(1.0)


def test_all_zeros_scores_zero() -> None:
    assert compute_final_score(dims(), DEFAULT) == 0.0


def test_each_dimension_contributes_its_spec_weight() -> None:
    """Spec 11.12's coefficients, one at a time."""
    assert compute_final_score(dims(relevance=1.0), DEFAULT) == pytest.approx(0.50)
    assert compute_final_score(dims(practical_value=1.0), DEFAULT) == pytest.approx(0.15)
    assert compute_final_score(dims(novelty=1.0), DEFAULT) == pytest.approx(0.10)
    # The editorial component is worth 0.25, split by the configured weights.
    assert compute_final_score(dims(technical_depth=1.0), DEFAULT) == pytest.approx(0.25 * 0.70)
    assert compute_final_score(dims(commentary_value=1.0), DEFAULT) == pytest.approx(0.25 * 0.30)


def test_the_editorial_split_is_configurable_but_the_outer_weights_are_not() -> None:
    """Spec 7.2 tunes only the technical/commentary split."""
    commentary_heavy = Editorial(technical_weight=0.2, commentary_weight=0.8)
    both = dims(technical_depth=1.0, commentary_value=0.0)
    assert editorial_component(both, DEFAULT) == pytest.approx(0.70)
    assert editorial_component(both, commentary_heavy) == pytest.approx(0.20)


def test_a_worked_example() -> None:
    example = dims(
        relevance=0.8,
        technical_depth=0.6,
        commentary_value=0.4,
        practical_value=0.5,
        novelty=0.2,
    )
    expected = (
        0.50 * 0.8 + 0.25 * (0.70 * 0.6 + 0.30 * 0.4) + 0.15 * 0.5 + 0.10 * 0.2
    )
    assert compute_final_score(example, DEFAULT) == pytest.approx(expected)


def test_dimensions_are_clamped_on_construction() -> None:
    """Spec 11.12: "All inputs MUST be clamped to `[0,1]`"."""
    clamped = dims(relevance=1.7, novelty=-3.0)
    assert clamped.relevance == 1.0
    assert clamped.novelty == 0.0
    assert 0.0 <= compute_final_score(clamped, DEFAULT) <= 1.0


def test_the_score_is_never_rounded() -> None:
    """Spec 11.12: "The final score MUST be rounded only for display, not for
    ordering" -- so two articles a thousandth apart must still order."""
    lower = compute_final_score(dims(relevance=0.5001), DEFAULT)
    higher = compute_final_score(dims(relevance=0.5002), DEFAULT)
    assert lower < higher


def test_from_score_adapts_an_llm_supplied_score() -> None:
    score = ArticleScore(
        article_id="a1",
        topics=["db"],
        relevance=0.9,
        technical_depth=0.8,
        commentary_value=0.1,
        practical_value=0.7,
        novelty=0.3,
        reason="r",
    )
    adapted = ScoreDimensions.from_score(score)
    assert adapted.relevance == 0.9
    assert adapted.novelty == 0.3


@pytest.mark.parametrize(("raw", "expected"), [(-1.0, 0.0), (0.4, 0.4), (2.0, 1.0)])
def test_clamp_unit(raw: float, expected: float) -> None:
    assert clamp_unit(raw) == expected
