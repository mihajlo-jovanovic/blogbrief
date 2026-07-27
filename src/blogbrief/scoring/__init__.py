"""Deterministic scoring and selection (spec 11.12-11.13).

Plan §1 keeps this half of the pipeline out of the model's hands entirely:
"The LLM supplies dimension values only; application code computes
`final_score`, ranks, and selects. This is what keeps the daily brief
reproducible."

M5 needs only the formula -- `article_scores.final_score` is `NOT NULL`, so a
score row cannot be persisted without it. The ranking and selection half
(`selector.py`, spec 11.13) arrives with `RankSelectAgent` in M6.
"""

from __future__ import annotations

from blogbrief.scoring.formula import ScoreDimensions, compute_final_score

__all__ = ["ScoreDimensions", "compute_final_score"]
