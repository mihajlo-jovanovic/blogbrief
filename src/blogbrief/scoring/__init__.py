"""Deterministic scoring and selection (spec 11.12-11.13).

Plan §1 keeps this half of the pipeline out of the model's hands entirely:
"The LLM supplies dimension values only; application code computes
`final_score`, ranks, and selects. This is what keeps the daily brief
reproducible."

M5 needed only the formula -- `article_scores.final_score` is `NOT NULL`, so a
score row cannot be persisted without it. M6 added the other half:

- `selector.py` (spec 11.13) -- pure ranking and selection over plain
  `Candidate` records, so the algorithm that decides what the reader sees is
  unit-testable without a database or a model;
- `selection.py` -- the thin database-aware pass that builds those candidates
  from `articles` + `article_scores` + `article_summaries` and hands them over.
"""

from __future__ import annotations

from blogbrief.scoring.formula import ScoreDimensions, compute_final_score
from blogbrief.scoring.selection import select_for_report
from blogbrief.scoring.selector import Candidate, Selection, select_articles

__all__ = [
    "Candidate",
    "ScoreDimensions",
    "Selection",
    "compute_final_score",
    "select_articles",
    "select_for_report",
]
