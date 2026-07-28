"""One selection pass over the database (spec 11.12-11.13) -- the orchestrator.

`selector.py` is pure and knows nothing about SQLAlchemy; this module is the
thin layer that feeds it, exactly as `llm/synthesis.py` feeds the synthesis
prompt and `content/acquisition.py` feeds the fetcher. The ADK stage
(`sub_agents.rank_select`) is bookkeeping over this one function.

Two things worth stating plainly, because both are decisions rather than
transcription:

1. **`final_score` is recomputed, not read.** `article_scores.final_score` is a
   *record* of what the formula produced when the score was written. Ranking
   recomputes it from the stored dimensions under the configuration in force
   right now (`scoring.formula.compute_final_score`), so changing
   `editorial.technical_weight` changes tomorrow's ranking without needing every
   score row rewritten. Plan §1 says the same thing from the other side:
   "application code computes `final_score`, ranks, and selects".
2. **The candidate pool is every `summarized` article, not just this run's, plus
   the `reported` ones no *earlier* report claims.** Spec 15.4: "`summarized`
   articles MAY be selected without repeating summarization". An article
   summarized by a run that then failed before rendering is therefore picked up
   by the next run rather than being lost -- the same resumption the content
   stage gets from its eligible-state filter.

   `reported` is not by itself proof that an article is spent. Spec 11.15 lets a
   second run on the same day "replace the existing file after generating a
   complete new report", and `persist_report` replaces that date's
   `reports`/`report_items` rows with it -- so the replaced report's members must
   be free to win their places back, or the day's report silently demotes itself
   to the next-best set. The two clauses reconcile on *membership*, not status:
   an article is already-reported when it appears in a report dated earlier than
   the one being generated. Everything else in a selectable state is a
   candidate, including an article whose only membership is in the same-day
   report about to be replaced, and an orphan left `reported` with no membership
   at all by a replacement that already happened. Spec 15.4's "`reported`
   articles MUST not appear again unless `--force`" is thereby honoured across
   days -- which is the case it is about -- and `--force` still reopens
   everything, earlier reports included.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from sqlalchemy import ColumnElement, and_, or_, select
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import ArticleSummary as ArticleSummaryRow
from blogbrief.db.models import Report as ReportRow
from blogbrief.db.models import ReportItem as ReportItemRow
from blogbrief.db.repositories import best_full_content_scores
from blogbrief.logging_config import get_logger
from blogbrief.scoring.formula import ScoreDimensions, compute_final_score
from blogbrief.scoring.selector import Candidate, Selection, select_articles

_logger = get_logger("scoring.selection")

# Spec 11.13 forbids selecting "an article with failed or missing summary", and
# `summarized` is exactly the state that says one exists (spec 9.2).
ELIGIBLE_STATES: tuple[str, ...] = (constants.ARTICLE_STATE_SUMMARIZED,)

# Spec 15.4: "`reported` articles MUST not appear again unless `--force` is
# used". `--force` is the only thing that reopens a `reported` article
# *unconditionally*; without it, only the date-aware rule in `load_candidates`
# lets one back in.
FORCED_ELIGIBLE_STATES: tuple[str, ...] = (
    constants.ARTICLE_STATE_SUMMARIZED,
    constants.ARTICLE_STATE_REPORTED,
)


@dataclass(frozen=True)
class SelectionOutcome:
    """Everything the stage agent needs to report on one pass."""

    selection: Selection
    considered: int = 0
    #: Articles in an eligible state that carry no usable full-content score.
    #: They are offered to the selector anyway (as ineligible candidates) so
    #: they appear in the exclusion counts rather than vanishing silently.
    unscored_ids: tuple[str, ...] = ()

    @property
    def selected_ids(self) -> tuple[str, ...]:
        return self.selection.article_ids


def eligible_states_for(*, force: bool) -> tuple[str, ...]:
    """Which `articles.status` values this pass may select from."""
    return FORCED_ELIGIBLE_STATES if force else ELIGIBLE_STATES


def claimed_by_an_earlier_report(report_date: date) -> ColumnElement[bool]:
    """`True` for an article a report dated before `report_date` already used.

    A correlated `EXISTS` over `report_items` joined to `reports`, rather than a
    set of ids read into Python: the membership table grows by one row per
    article per day forever, and the question being asked of it is a single
    predicate on the article row the outer query is already looking at.
    """
    return (
        select(ReportItemRow.article_id)
        .join(ReportRow, ReportRow.id == ReportItemRow.report_id)
        .where(
            ReportItemRow.article_id == ArticleRow.id,
            ReportRow.report_date < report_date,
        )
        .correlate(ArticleRow)
        .exists()
    )


def load_candidates(
    session: Session,
    *,
    config: Config,
    report_date: date,
    eligible_states: Sequence[str] = ELIGIBLE_STATES,
) -> tuple[list[Candidate], tuple[str, ...]]:
    """Build spec 11.13's candidate set from `articles` + scores + summaries.

    Returns the candidates and the ids of articles that had no full-content
    score. An article with no score cannot be ranked at all, so it is dropped
    from the pool rather than being given an invented one; an article with a
    score but no summary *is* included, as an ineligible candidate, because
    spec 11.13 names "missing summary" as a selection rule and the count of
    them belongs in the exclusion reasons.

    Args:
        report_date: The date of the report being generated. `reported`
            articles are admitted alongside `eligible_states` unless an
            *earlier* report claims them (see the module docstring), so a rerun
            that is about to replace this date's report contests it with the
            same pool the first run had. Under `--force`, `eligible_states`
            already names `reported` and this clause adds nothing.
    """
    rows = list(
        session.scalars(
            select(ArticleRow).where(
                or_(
                    ArticleRow.status.in_(tuple(eligible_states)),
                    and_(
                        ArticleRow.status == constants.ARTICLE_STATE_REPORTED,
                        ~claimed_by_an_earlier_report(report_date),
                    ),
                )
            )
        ).all()
    )
    if not rows:
        return [], ()

    article_ids = [row.id for row in rows]
    scores = best_full_content_scores(session, article_ids)
    summaries = {
        row.article_id: row
        for row in session.scalars(
            select(ArticleSummaryRow).where(ArticleSummaryRow.article_id.in_(article_ids))
        ).all()
    }

    candidates: list[Candidate] = []
    unscored: list[str] = []
    for row in rows:
        score = scores.get(row.id)
        if score is None:
            unscored.append(row.id)
            continue
        summary = summaries.get(row.id)
        dimensions = ScoreDimensions(
            relevance=score.relevance,
            technical_depth=score.technical_depth,
            commentary_value=score.commentary_value,
            practical_value=score.practical_value,
            novelty=score.novelty,
        )
        candidates.append(
            Candidate(
                article_id=row.id,
                source_id=row.source_id,
                canonical_url=row.canonical_url,
                relevance=dimensions.relevance,
                final_score=compute_final_score(dimensions, config.editorial),
                primary_topic=_primary_topic(summary, score),
                published_at=row.published_at,
                # The freshness gate's fallback for a feed that gave no date
                # (`selector.Candidate.discovered_at`). Not null in the schema,
                # so every candidate has *some* date and none is immortal.
                discovered_at=row.discovered_at,
                estimated_report_words=(
                    summary.estimated_report_words
                    if summary is not None
                    else constants.MINIMUM_ARTICLE_REPORT_WORDS
                ),
                has_summary=summary is not None,
            )
        )

    if unscored:
        _logger.warning(
            "%d article(s) in a selectable state have no full-content score and "
            "cannot be ranked; they stay selectable for a later run",
            len(unscored),
        )
    return candidates, tuple(unscored)


def select_for_report(
    session: Session,
    *,
    config: Config,
    report_date: date,
    force: bool = False,
    eligible_states: Sequence[str] | None = None,
) -> SelectionOutcome:
    """Run one selection pass (spec 11.12's eligibility + spec 11.13's algorithm).

    Args:
        session: An open session; nothing here writes to it.
        config: Effective configuration; `editorial` supplies every threshold
            and cap, and the weights `final_score` is recomputed under.
        report_date: The date of the report this pass is selecting for. It has
            to be the date the render stage will use, or the two stages disagree
            about which report is being replaced -- which is why both agents
            take the same `report_date` parameter and `build_root_agent` hands
            them the same value. It is also the anchor
            `editorial.max_article_age_days` is measured back from.
        force: Spec 14.3's `--force`, which reopens every `reported` article
            rather than only the ones no earlier report claims.
        eligible_states: Overrides the state filter, following the house pattern
            for the other stages. The date-aware clause for `reported` articles
            still applies on top of it.

    Returns:
        A `SelectionOutcome`. Selecting nothing is a normal result, not an
        error: spec 11.16 makes an empty report a successful run.
    """
    states = tuple(eligible_states) if eligible_states is not None else eligible_states_for(
        force=force
    )
    candidates, unscored = load_candidates(
        session, config=config, report_date=report_date, eligible_states=states
    )
    # `report_date` is the freshness anchor as well as the dedup anchor: the
    # selector measures `editorial.max_article_age_days` back from it.
    selection = select_articles(candidates, config.editorial, report_date=report_date)

    _logger.info(
        "selection: %d candidate(s) -> %d selected across %d source(s) and %d topic(s), "
        "%d/%d words allocated; excluded=%s",
        len(candidates),
        len(selection.selected),
        selection.distinct_sources,
        selection.distinct_topics,
        selection.allocated_words,
        selection.word_budget,
        selection.reason_counts or "{}",
    )
    return SelectionOutcome(
        selection=selection,
        considered=len(candidates) + len(unscored),
        unscored_ids=unscored,
    )


def _primary_topic(summary: ArticleSummaryRow | None, score: object) -> str:
    """The topic `maximum_articles_per_topic` counts against.

    The summary's `primary_topic` (spec 11.11) is authoritative. Its fallback
    is the first label of the score's `topics` list, which spec 11.8 documents
    as "the first one is treated as the primary topic" -- so an article that
    somehow has a score but no summary is still bucketed sensibly, even though
    it is ineligible for other reasons.
    """
    if summary is not None and summary.primary_topic.strip():
        return summary.primary_topic.strip()
    topics_json = getattr(score, "topics_json", None)
    if isinstance(topics_json, str):
        try:
            topics = json.loads(topics_json)
        except ValueError:
            return ""
        if isinstance(topics, list) and topics:
            return str(topics[0]).strip()
    return ""


__all__ = [
    "ELIGIBLE_STATES",
    "FORCED_ELIGIBLE_STATES",
    "SelectionOutcome",
    "claimed_by_an_earlier_report",
    "eligible_states_for",
    "load_candidates",
    "select_for_report",
]
