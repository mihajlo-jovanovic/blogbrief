"""Daily synthesis (spec 11.14) -- input assembly and response validation.

Unlike the other two stages this one has no orchestrator loop: spec 13.5 makes
synthesis "one call per report", which is exactly what a bare `LlmAgent` does
inside a `SequentialAgent`. So the stage itself is an `LlmAgent`
(`sub_agents/synthesize.py`) and this module supplies the two halves an
`LlmAgent` cannot express:

- `build_prompt_for` -- reads the selected articles' metadata and summaries out
  of SQLite and renders the user turn. It runs as the agent's
  `InstructionProvider`, which is how article text reaches a prompt without
  ever entering session state (plan §3 rule 3).
- `validate_brief` -- spec 11.14's hard rule: "The application MUST reject a
  synthesis response containing unknown or duplicate article IDs."
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import ArticleScore as ArticleScoreRow
from blogbrief.db.models import ArticleSummary as ArticleSummaryRow
from blogbrief.db.models import Source as SourceRow
from blogbrief.errors import LLMInvalidStructuredOutput
from blogbrief.logging_config import get_logger
from blogbrief.prompts import synthesize as synthesize_prompt
from blogbrief.schemas import DailyBrief

_logger = get_logger("llm.synthesis")


@dataclass(frozen=True)
class BriefValidation:
    """What `validate_brief` found, whether or not it was fatal."""

    unknown_ids: tuple[str, ...] = ()
    duplicate_ids: tuple[str, ...] = ()
    missing_ids: tuple[str, ...] = ()

    @property
    def fatal(self) -> bool:
        """Spec 11.14 rejects unknown and duplicate ids. Omissions are not fatal."""
        return bool(self.unknown_ids or self.duplicate_ids)


def load_selected_articles(
    session: Session, article_ids: Sequence[str]
) -> list[synthesize_prompt.SelectedArticleInput]:
    """Assemble spec 11.14's input: "structured article summaries and scores".

    Order follows `article_ids`, which in M6 is `RankSelectAgent`'s ranking
    (spec 11.13). An id with no stored summary is dropped with a warning: spec
    11.13 forbids selecting an article with a missing summary, so reaching here
    means something upstream is wrong, and sending the model an article it
    cannot describe is worse than sending one fewer.
    """
    wanted = list(dict.fromkeys(article_ids))
    if not wanted:
        return []

    rows = {
        row.id: row
        for row in session.scalars(select(ArticleRow).where(ArticleRow.id.in_(wanted))).all()
    }
    summaries = {
        row.article_id: row
        for row in session.scalars(
            select(ArticleSummaryRow).where(ArticleSummaryRow.article_id.in_(wanted))
        ).all()
    }
    names = {
        row.id: row.name
        for row in session.scalars(
            select(SourceRow).where(
                SourceRow.id.in_({row.source_id for row in rows.values()})
            )
        ).all()
    }
    scores = _best_full_content_scores(session, wanted)

    assembled: list[synthesize_prompt.SelectedArticleInput] = []
    for article_id in wanted:
        row = rows.get(article_id)
        summary = summaries.get(article_id)
        if row is None or summary is None:
            _logger.warning(
                "article %s was selected for synthesis but has no stored %s; skipping it",
                article_id,
                "row" if row is None else "summary",
            )
            continue
        score = scores.get(article_id)
        assembled.append(
            synthesize_prompt.SelectedArticleInput(
                article_id=article_id,
                title=row.title,
                source_name=names.get(row.source_id, row.source_id),
                primary_topic=summary.primary_topic,
                key_takeaway=summary.key_takeaway,
                summary=summary.summary,
                why_it_matters=summary.why_it_matters,
                technical_details=tuple(_load_details(summary)),
                relevance=score.relevance if score else None,
                final_score=score.final_score if score else None,
                estimated_report_words=summary.estimated_report_words,
            )
        )
    return assembled


def build_prompt_for(
    session: Session,
    article_ids: Sequence[str],
    *,
    config: Config,
    word_budget: int | None = None,
) -> synthesize_prompt.SynthesisPrompt:
    """Load the selected articles and render the synthesis user turn."""
    articles = load_selected_articles(session, article_ids)
    prompt = synthesize_prompt.build_prompt(articles, config=config, word_budget=word_budget)
    if not articles:
        # Spec 11.16: an empty day still produces a report, so it still needs a
        # brief -- just one that says so.
        return synthesize_prompt.SynthesisPrompt(
            payload=f"{prompt.payload}\n\n{synthesize_prompt.EMPTY_PAYLOAD_NOTE}",
            article_ids=(),
        )
    return prompt


def validate_brief(brief: DailyBrief, known_ids: Sequence[str]) -> BriefValidation:
    """Check spec 11.14's id rules. Returns the findings; does not raise."""
    known = set(known_ids)
    referenced = brief.all_article_ids()

    seen: set[str] = set()
    duplicates: list[str] = []
    unknown: list[str] = []
    for article_id in referenced:
        if article_id not in known and article_id not in unknown:
            unknown.append(article_id)
        if article_id in seen and article_id not in duplicates:
            duplicates.append(article_id)
        seen.add(article_id)

    missing = [article_id for article_id in known_ids if article_id not in seen]
    return BriefValidation(
        unknown_ids=tuple(unknown),
        duplicate_ids=tuple(duplicates),
        missing_ids=tuple(missing),
    )


def require_valid_brief(brief: DailyBrief, known_ids: Sequence[str]) -> DailyBrief:
    """`validate_brief`, but spec 11.14's rejection is enforced.

    Raises:
        LLMInvalidStructuredOutput: the brief referenced an article id that was
            not supplied, or referenced one twice.
    """
    findings = validate_brief(brief, known_ids)
    if findings.missing_ids:
        _logger.warning(
            "synthesis omitted %d selected article(s); the renderer will place them",
            len(findings.missing_ids),
        )
    if not findings.fatal:
        return brief

    problems: list[str] = []
    if findings.unknown_ids:
        problems.append(f"{len(findings.unknown_ids)} unknown article id(s)")
    if findings.duplicate_ids:
        problems.append(f"{len(findings.duplicate_ids)} duplicated article id(s)")
    raise LLMInvalidStructuredOutput(
        "the synthesis response is unusable: " + ", ".join(problems) + " (spec 11.14)"
    )


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------


def _best_full_content_scores(
    session: Session, article_ids: Sequence[str]
) -> dict[str, ArticleScoreRow]:
    """The highest full-content score per article.

    `uq_article_scores_identity` includes `prompt_version`, so an article
    re-scored under a bumped prompt has more than one row (spec 13.4). The
    newest is the one that matters; ties fall back to the highest score so the
    choice is deterministic.
    """
    rows = session.scalars(
        select(ArticleScoreRow).where(
            ArticleScoreRow.article_id.in_(set(article_ids)),
            ArticleScoreRow.stage == constants.SCORE_STAGE_FULL_CONTENT,
        )
    ).all()

    best: dict[str, ArticleScoreRow] = {}
    for row in sorted(rows, key=lambda r: (r.created_at, r.final_score)):
        best[row.article_id] = row
    return best


def _load_details(summary: ArticleSummaryRow) -> list[str]:
    try:
        details = json.loads(summary.technical_details_json)
    except (TypeError, ValueError):
        return []
    return [str(item) for item in details] if isinstance(details, list) else []


__all__ = [
    "BriefValidation",
    "build_prompt_for",
    "load_selected_articles",
    "require_valid_brief",
    "validate_brief",
]
