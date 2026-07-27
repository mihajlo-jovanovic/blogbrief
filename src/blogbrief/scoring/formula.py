"""Spec 11.12's scoring formula -- pure, no database, no clock, no model.

```text
editorial_component =
    technical_weight * technical_depth
  + commentary_weight * commentary_value

final_score =
    0.50 * relevance
  + 0.25 * editorial_component
  + 0.15 * practical_value
  + 0.10 * novelty
```

The four outer coefficients are spec constants, not configuration; only the
technical/commentary split is tunable (spec 7.2's `editorial` block, validated
to sum to 1.0 in `config._validate_editorial`).

Spec 11.12: "All inputs MUST be clamped to `[0,1]`" and "The final score MUST
be rounded only for display, not for ordering" -- so nothing here rounds.
"""

from __future__ import annotations

from dataclasses import dataclass

from blogbrief.config import Editorial
from blogbrief.schemas import ArticleScore

# Spec 11.12's fixed weights.
RELEVANCE_WEIGHT = 0.50
EDITORIAL_WEIGHT = 0.25
PRACTICAL_WEIGHT = 0.15
NOVELTY_WEIGHT = 0.10


def clamp_unit(value: float) -> float:
    """Clamp to `[0, 1]` (spec 11.12).

    `schemas.UnitInterval` already does this at the model boundary; this
    function is what makes the formula safe for any caller, including one
    replaying dimension values straight out of the database.
    """
    return min(1.0, max(0.0, float(value)))


@dataclass(frozen=True)
class ScoreDimensions:
    """The five dimensions the formula consumes, clamped on construction."""

    relevance: float
    technical_depth: float
    commentary_value: float
    practical_value: float
    novelty: float

    def __post_init__(self) -> None:
        for field_name in (
            "relevance",
            "technical_depth",
            "commentary_value",
            "practical_value",
            "novelty",
        ):
            object.__setattr__(self, field_name, clamp_unit(getattr(self, field_name)))

    @classmethod
    def from_score(cls, score: ArticleScore) -> ScoreDimensions:
        """Adapt an LLM-supplied `schemas.ArticleScore`."""
        return cls(
            relevance=score.relevance,
            technical_depth=score.technical_depth,
            commentary_value=score.commentary_value,
            practical_value=score.practical_value,
            novelty=score.novelty,
        )


def editorial_component(dimensions: ScoreDimensions, editorial: Editorial) -> float:
    """The configurable half of spec 11.12's formula."""
    return (
        editorial.technical_weight * dimensions.technical_depth
        + editorial.commentary_weight * dimensions.commentary_value
    )


def compute_final_score(dimensions: ScoreDimensions, editorial: Editorial) -> float:
    """Spec 11.12's `final_score`, unrounded and in `[0, 1]`."""
    return (
        RELEVANCE_WEIGHT * dimensions.relevance
        + EDITORIAL_WEIGHT * editorial_component(dimensions, editorial)
        + PRACTICAL_WEIGHT * dimensions.practical_value
        + NOVELTY_WEIGHT * dimensions.novelty
    )


__all__ = [
    "EDITORIAL_WEIGHT",
    "NOVELTY_WEIGHT",
    "PRACTICAL_WEIGHT",
    "RELEVANCE_WEIGHT",
    "ScoreDimensions",
    "clamp_unit",
    "compute_final_score",
    "editorial_component",
]
