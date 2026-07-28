"""Spec 11.13's deterministic selection -- pure, no database, no clock, no model.

The companion to `formula.py`: that module turns dimension values into a
`final_score`, this one turns scored articles into *the* set that goes into
today's report. Plan §1 keeps both out of the model's hands entirely -- "the
LLM supplies dimension values only; application code computes `final_score`,
ranks, and selects. This is what keeps the daily brief reproducible."

Reproducible is the whole requirement, so everything here is a total order.
Spec 11.13's tie-breaking chain is:

1. final score descending;
2. relevance descending;
3. publication date descending, nulls last;
4. canonical URL ascending as a stable final tie-breaker.

`canonical_url` is `UNIQUE` in the `articles` table, so the chain terminates:
two distinct candidates can never compare equal, and the result does not depend
on the order the caller happened to load rows in.

Selection then runs spec 11.13's "simple two-pass algorithm":

1. **Diversity pass** -- take the highest-ranked article of each distinct
   source until `minimum_distinct_sources` is met or no further source exists.
2. **Fill pass** -- take the remaining highest-ranked articles.

Both passes enforce the same three caps (`maximum_articles`,
`maximum_articles_per_topic`, and the word budget), and the selected set is
re-sorted into rank order at the end, so the diversity pass changes *which*
articles appear, never the order they appear in.

One rule here is not in spec 11.13 and was added on 2026-07-27: the freshness
gate (`is_stale`). Publication date used to matter only as a tie-breaker, which
left a high-scoring month-old article free to win a place in today's briefing.
See `editorial.max_article_age_days`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

from blogbrief import constants
from blogbrief.config import Editorial

# Exclusion reasons. Spec 16.2 requires logging "selection counts and exclusion
# reasons", so every eligible-but-unselected article carries one of these.
EXCLUDED_NO_SUMMARY = "no_summary"
EXCLUDED_STALE = "stale"
EXCLUDED_BELOW_MINIMUM_RELEVANCE = "below_minimum_relevance"
EXCLUDED_BELOW_MINIMUM_FINAL_SCORE = "below_minimum_final_score"
EXCLUDED_DUPLICATE_URL = "duplicate_canonical_url"
EXCLUDED_ARTICLE_CAP = "maximum_articles"
EXCLUDED_TOPIC_CAP = "maximum_articles_per_topic"
EXCLUDED_WORD_BUDGET = "word_budget"

EXCLUSION_REASONS: tuple[str, ...] = (
    EXCLUDED_NO_SUMMARY,
    EXCLUDED_STALE,
    EXCLUDED_BELOW_MINIMUM_RELEVANCE,
    EXCLUDED_BELOW_MINIMUM_FINAL_SCORE,
    EXCLUDED_DUPLICATE_URL,
    EXCLUDED_ARTICLE_CAP,
    EXCLUDED_TOPIC_CAP,
    EXCLUDED_WORD_BUDGET,
)

UNTOPICED = "(untopiced)"
"""Bucket for an article whose summary supplied no primary topic.

They share one bucket rather than getting a free pass each, so a day on which
the model returned no topics still respects `maximum_articles_per_topic`.
"""


@dataclass(frozen=True)
class Candidate:
    """One scored, summarized article offered to the selector.

    Deliberately not an ORM row: everything spec 11.13 needs is a scalar, and
    keeping it that way is what lets the whole algorithm be unit tested without
    a database (spec 11.13: "The selector MUST be fully unit tested without LLM
    calls", spec 21.1).
    """

    article_id: str
    source_id: str
    canonical_url: str
    relevance: float
    final_score: float
    primary_topic: str = ""
    published_at: datetime | None = None
    discovered_at: datetime | None = None
    """When BlogBrief first saw the article. The freshness gate's fallback.

    Only a fallback: `published_at` is the article's own date and is what the
    reader means by "how old is this". `discovered_at` exists here so an
    *undated* article is not immortal -- without it, a feed that omits dates
    would leave its items eligible forever, which is the failure the gate is
    for.
    """
    estimated_report_words: int = constants.MINIMUM_ARTICLE_REPORT_WORDS
    has_summary: bool = True

    @property
    def topic_key(self) -> str:
        """The bucket `maximum_articles_per_topic` counts against."""
        return self.primary_topic.strip().lower() or UNTOPICED

    @property
    def allocated_words(self) -> int:
        """This article's cost against the word budget (spec 11.13)."""
        return allocated_words_for(self.estimated_report_words)

    @property
    def article_date(self) -> date | None:
        """The date the freshness gate judges, or `None` when there is none.

        `published_at` first, then `discovered_at`. A naive timestamp is read as
        UTC, matching how the application stores them (spec 9.1), so the answer
        does not depend on the accident of which rows carry tzinfo.
        """
        for value in (self.published_at, self.discovered_at):
            if value is None:
                continue
            aware = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
            return aware.astimezone(UTC).date()
        return None


@dataclass(frozen=True)
class SelectedArticle:
    """One selected article, with the two facts `report_items` stores."""

    candidate: Candidate
    rank: int
    allocated_words: int

    @property
    def article_id(self) -> str:
        return self.candidate.article_id


@dataclass(frozen=True)
class Exclusion:
    """One article that was offered and not selected, and why."""

    article_id: str
    reason: str


@dataclass(frozen=True)
class Selection:
    """The outcome of one selection pass."""

    selected: tuple[SelectedArticle, ...] = ()
    excluded: tuple[Exclusion, ...] = ()
    word_budget: int = 0

    @property
    def article_ids(self) -> tuple[str, ...]:
        """The selected article ids, in rank order. This is `selected_ids`."""
        return tuple(item.article_id for item in self.selected)

    @property
    def allocated_words(self) -> int:
        return sum(item.allocated_words for item in self.selected)

    @property
    def distinct_sources(self) -> int:
        return len({item.candidate.source_id for item in self.selected})

    @property
    def distinct_topics(self) -> int:
        return len({item.candidate.topic_key for item in self.selected})

    @property
    def reason_counts(self) -> dict[str, int]:
        """Exclusions by reason, ordered as `EXCLUSION_REASONS` lists them."""
        counts: dict[str, int] = {}
        for exclusion in self.excluded:
            counts[exclusion.reason] = counts.get(exclusion.reason, 0) + 1
        return {reason: counts[reason] for reason in EXCLUSION_REASONS if reason in counts}


# ---------------------------------------------------------------------------
# Word budget (spec 11.13: "fill the configured report word budget")
# ---------------------------------------------------------------------------


def connective_word_reserve(report_word_budget: int) -> int:
    """Words held back from the article budget for the synthesized prose.

    The headline, key themes, and section overviews come from the synthesis
    stage (spec 11.14) and are part of the same `editorial.report_word_budget`
    as the per-article text. `prompts.synthesize.build_prompt` tells the model
    this same number, from this same function, so the two halves of the budget
    cannot drift apart.
    """
    return max(
        constants.MINIMUM_CONNECTIVE_WORDS,
        report_word_budget // constants.CONNECTIVE_WORDS_DIVISOR,
    )


def article_word_budget(editorial: Editorial) -> int:
    """The share of `report_word_budget` the selected articles may spend."""
    remaining = editorial.report_word_budget - connective_word_reserve(
        editorial.report_word_budget
    )
    return max(constants.MINIMUM_ARTICLE_REPORT_WORDS, remaining)


def allocated_words_for(estimated_report_words: int) -> int:
    """Clamp the model's estimate into spec 11.11's documented range.

    Nothing validates `estimated_report_words` at the wire boundary, so this is
    where an absurd value stops being able to swallow the whole report.
    """
    return min(
        constants.MAXIMUM_ARTICLE_REPORT_WORDS,
        max(constants.MINIMUM_ARTICLE_REPORT_WORDS, int(estimated_report_words)),
    )


# ---------------------------------------------------------------------------
# Ordering (spec 11.13's four-level chain)
# ---------------------------------------------------------------------------


def _published_ordinal(value: datetime | None) -> tuple[int, float]:
    """Sort key fragment for "publication date descending, nulls last".

    A naive timestamp is read as UTC, matching how the application stores them
    (spec 9.1), so a mixed batch cannot be ordered by accident of tzinfo.
    """
    if value is None:
        return (1, 0.0)
    normalized = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return (0, -normalized.timestamp())


def sort_key(candidate: Candidate) -> tuple[float, float, tuple[int, float], str]:
    """Spec 11.13's ordering, as a `sorted()` key."""
    return (
        -candidate.final_score,
        -candidate.relevance,
        _published_ordinal(candidate.published_at),
        candidate.canonical_url,
    )


def rank_candidates(candidates: Iterable[Candidate]) -> tuple[Candidate, ...]:
    """Spec 11.13's sort. Total, so the input order cannot affect the output."""
    return tuple(sorted(candidates, key=sort_key))


# ---------------------------------------------------------------------------
# Eligibility (spec 11.12's last clause)
# ---------------------------------------------------------------------------


def freshness_cutoff(editorial: Editorial, report_date: date) -> date:
    """The oldest article date this report may still carry.

    Inclusive: an article dated exactly on the cutoff is the seventh day of a
    seven-day window and belongs in it.
    """
    return report_date - timedelta(days=max(1, editorial.max_article_age_days))


def is_stale(candidate: Candidate, editorial: Editorial, report_date: date) -> bool:
    """Is this article too old for a report dated `report_date`?

    The pool is every `summarized` article no earlier report claimed, which
    accumulates across days with nothing to age it out (`scoring.selection`).
    Without this the report can lead with a month-old post purely because it
    scored well, and the whole point of a daily briefing is the opposite.

    An article with neither a publication date nor a discovery timestamp is
    treated as stale rather than as fresh: "we have no idea when this is from"
    is not a reason to put it at the top of today's reading.
    """
    day = candidate.article_date
    if day is None:
        return True
    return day < freshness_cutoff(editorial, report_date)


def exclusion_reason(
    candidate: Candidate, editorial: Editorial, *, report_date: date | None = None
) -> str | None:
    """Why this candidate is ineligible, or `None` when it is eligible.

    Spec 11.12: eligible when `relevance >= minimum_relevance` **and**
    `final_score >= minimum_final_score` **and** a valid summary exists. The
    missing summary is checked first because it is a data problem rather than
    an editorial judgement, and saying so is more useful in a log; freshness
    comes next, because "too old to report" is a fact about the article and not
    a judgement about its quality.

    Args:
        report_date: The date of the report being generated, which is what
            `editorial.max_article_age_days` is measured back from. `None`
            disables the freshness gate -- the selector owns no clock, so a
            caller with no report date in hand (an ad-hoc ranking, a unit test
            about the caps) gets the pre-freshness behaviour rather than a
            silently invented "today".
    """
    if not candidate.has_summary:
        return EXCLUDED_NO_SUMMARY
    if report_date is not None and is_stale(candidate, editorial, report_date):
        return EXCLUDED_STALE
    if candidate.relevance < editorial.minimum_relevance:
        return EXCLUDED_BELOW_MINIMUM_RELEVANCE
    if candidate.final_score < editorial.minimum_final_score:
        return EXCLUDED_BELOW_MINIMUM_FINAL_SCORE
    return None


def eligible_candidates(
    candidates: Iterable[Candidate],
    editorial: Editorial,
    *,
    report_date: date | None = None,
) -> tuple[tuple[Candidate, ...], tuple[Exclusion, ...]]:
    """Rank, then keep the eligible ones, dropping duplicate canonical URLs.

    Ranking happens *before* deduplication on purpose: when two rows somehow
    share a canonical URL, the one that survives is the higher-ranked one, not
    whichever the caller loaded first (spec 11.13: "no duplicate canonical
    URLs").
    """
    eligible: list[Candidate] = []
    excluded: list[Exclusion] = []
    seen_urls: set[str] = set()

    for candidate in rank_candidates(candidates):
        reason = exclusion_reason(candidate, editorial, report_date=report_date)
        if reason is not None:
            excluded.append(Exclusion(candidate.article_id, reason))
            continue
        if candidate.canonical_url in seen_urls:
            excluded.append(Exclusion(candidate.article_id, EXCLUDED_DUPLICATE_URL))
            continue
        seen_urls.add(candidate.canonical_url)
        eligible.append(candidate)

    return tuple(eligible), tuple(excluded)


# ---------------------------------------------------------------------------
# Selection (spec 11.13's two passes)
# ---------------------------------------------------------------------------


@dataclass
class _Fill:
    """The mutable half of a selection pass: what has been taken so far."""

    editorial: Editorial
    budget: int
    taken: dict[str, Candidate] = field(default_factory=dict)
    topics: dict[str, int] = field(default_factory=dict)
    sources: set[str] = field(default_factory=set)
    used_words: int = 0
    reasons: dict[str, str] = field(default_factory=dict)

    def offer(self, candidate: Candidate) -> bool:
        """Take `candidate` if every cap allows it; record the reason if not."""
        if candidate.article_id in self.taken:
            return False

        if len(self.taken) >= self.editorial.maximum_articles:
            self.reasons[candidate.article_id] = EXCLUDED_ARTICLE_CAP
            return False

        if self.topics.get(candidate.topic_key, 0) >= self.editorial.maximum_articles_per_topic:
            self.reasons[candidate.article_id] = EXCLUDED_TOPIC_CAP
            return False

        words = candidate.allocated_words
        # The highest-ranked eligible article is always taken, however long it
        # claims to be: spec 11.16 reserves the empty report for "no articles
        # qualified", and one over-long estimate is not that.
        if self.taken and self.used_words + words > self.budget:
            self.reasons[candidate.article_id] = EXCLUDED_WORD_BUDGET
            return False

        self.taken[candidate.article_id] = candidate
        self.topics[candidate.topic_key] = self.topics.get(candidate.topic_key, 0) + 1
        self.sources.add(candidate.source_id)
        self.used_words += words
        self.reasons.pop(candidate.article_id, None)
        return True


def select_articles(
    candidates: Sequence[Candidate],
    editorial: Editorial,
    *,
    report_date: date | None = None,
) -> Selection:
    """Spec 11.13's deterministic selection over already-scored candidates.

    Args:
        candidates: Every article with a stored summary and score that this run
            may report. Order is irrelevant -- the first thing that happens is
            spec 11.13's sort.
        editorial: Supplies the thresholds and every cap: `minimum_relevance`,
            `minimum_final_score`, `max_article_age_days`, `maximum_articles`,
            `maximum_articles_per_topic`, `minimum_distinct_sources`, and
            `report_word_budget`.
        report_date: The date the report is for, which the freshness gate
            measures `max_article_age_days` back from. `None` leaves the gate
            off; see `exclusion_reason`.

    Returns:
        A `Selection` whose `selected` is in rank order (spec 11.13's chain,
        *not* the order the two passes happened to take them in) and whose
        `excluded` carries one reason per unselected candidate.
    """
    eligible, excluded = eligible_candidates(candidates, editorial, report_date=report_date)
    budget = article_word_budget(editorial)
    fill = _Fill(editorial=editorial, budget=budget)

    # Pass 1 -- diversity. "Select the highest-scored article from distinct
    # sources until `minimum_distinct_sources` is met or impossible": the
    # target is capped by how many distinct sources are actually eligible, and
    # by `maximum_articles`, so "impossible" simply ends the pass.
    target_sources = min(
        editorial.minimum_distinct_sources,
        len({candidate.source_id for candidate in eligible}),
        editorial.maximum_articles,
    )
    for candidate in eligible:
        if len(fill.sources) >= target_sources:
            break
        if candidate.source_id in fill.sources:
            continue
        fill.offer(candidate)

    # Pass 2 -- fill. A candidate the budget rejected here may be followed by a
    # shorter one that fits, so the pass continues rather than stopping at the
    # first miss: spec 11.13 says to *fill* the budget.
    for candidate in eligible:
        fill.offer(candidate)

    ordered = rank_candidates(fill.taken.values())
    selected = tuple(
        SelectedArticle(candidate=candidate, rank=index, allocated_words=candidate.allocated_words)
        for index, candidate in enumerate(ordered, start=1)
    )

    unselected = tuple(
        Exclusion(
            candidate.article_id,
            fill.reasons.get(candidate.article_id, EXCLUDED_ARTICLE_CAP),
        )
        for candidate in eligible
        if candidate.article_id not in fill.taken
    )

    return Selection(
        selected=selected,
        excluded=excluded + unselected,
        word_budget=budget,
    )


__all__ = [
    "EXCLUDED_ARTICLE_CAP",
    "EXCLUDED_BELOW_MINIMUM_FINAL_SCORE",
    "EXCLUDED_BELOW_MINIMUM_RELEVANCE",
    "EXCLUDED_DUPLICATE_URL",
    "EXCLUDED_NO_SUMMARY",
    "EXCLUDED_STALE",
    "EXCLUDED_TOPIC_CAP",
    "EXCLUDED_WORD_BUDGET",
    "EXCLUSION_REASONS",
    "UNTOPICED",
    "Candidate",
    "Exclusion",
    "SelectedArticle",
    "Selection",
    "allocated_words_for",
    "article_word_budget",
    "connective_word_reserve",
    "eligible_candidates",
    "exclusion_reason",
    "freshness_cutoff",
    "is_stale",
    "rank_candidates",
    "select_articles",
    "sort_key",
]
