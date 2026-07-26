"""Candidate discovery: which BlogWatcher articles this run should process
(spec 11.4).

The rules differ between the first successful run (a bounded backfill) and
every later run (incremental, and bounded too -- see below). Both are
implemented here as a pure filter over `BlogWatcherArticle` values plus a
handful of lookups against the application database -- the `sources` table,
the set of canonical URLs already known, which sources have any history, and
when the last successful run began -- so the whole decision table is
unit-testable without an agent, a runner, or a subprocess.

Nothing here writes: persistence is `ingestion.persistence` (spec 11.5).

Three deliberate deviations from spec 11.4 as written live here, all forced
by live smoke tests against real blogs. Each is documented at its
implementation site:

- `_load_known_canonical_urls`: redirect-rewritten canonical URLs must not
  make an already-ingested article look new again.
- `_applies_backfill_window`: a source seen for the first time gets the
  first-run backfill window even on a later run.
- `_incremental_reason`: even an established source's later-run admissions
  are bounded -- recent publication *or* discovery since the last successful
  run -- rather than "anything not already known".
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from blogbrief.blogwatcher.repository import BlogWatcherArticle
from blogbrief.config import Config
from blogbrief.content.canonical_url import try_canonicalize_url
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import Run
from blogbrief.db.models import Source as SourceRow
from blogbrief.errors import BlogBriefError
from blogbrief.ingestion.runs import has_successful_run, last_successful_run_completed_at
from blogbrief.ingestion.timestamps import parse_blogwatcher_timestamp
from blogbrief.logging_config import get_logger

_logger = get_logger("ingestion.discovery")

# Reasons an article was not made a candidate. Kept as constants so log
# lines, counters, and tests cannot drift apart. The three backfill reasons
# are shared between a first run and a newly-seen source on a later run: the
# rule applied is literally the same one, and `DiscoveryOutcome.new_source_ids`
# already says which sources it was applied to.
SKIP_UNCANONICALIZABLE_URL = "uncanonicalizable_url"
SKIP_UNKNOWN_SOURCE = "unknown_source"
SKIP_DUPLICATE_IN_BATCH = "duplicate_in_batch"
SKIP_ALREADY_KNOWN = "already_known"
SKIP_SOURCE_DISABLED = "source_disabled"
SKIP_OUTSIDE_BACKFILL_WINDOW = "outside_backfill_window"
SKIP_NOT_RECENT = "not_recent"
SKIP_UNKNOWN_DATE_NOT_THIS_RUN = "unknown_date_not_discovered_this_run"
SKIP_UNKNOWN_DATE_LIMIT = "unknown_date_limit_per_source"
SKIP_BEFORE_SINCE = "before_since"


@dataclass(frozen=True)
class Candidate:
    """One article that this run should ingest (spec 11.4 -> 11.5)."""

    source_id: str
    blogwatcher_article_id: int
    title: str
    original_url: str
    canonical_url: str
    published_at: datetime | None
    discovered_at: datetime

    @property
    def effective_date(self) -> datetime:
        """Publication date when known, discovery date otherwise.

        This is spec 11.4's `--since` rule ("by publication date when
        available and discovery date otherwise"), and it doubles as the
        ordering key so candidates come out newest-first.
        """
        return self.published_at or self.discovered_at


@dataclass(frozen=True)
class DiscoveryOutcome:
    """Everything a caller needs to report on one discovery pass."""

    candidates: tuple[Candidate, ...] = ()
    first_successful_run: bool = False
    considered: int = 0
    skipped: dict[str, int] = field(default_factory=dict)
    #: Sources that had no BlogBrief article at all when this pass began, and
    #: were therefore backfilled as if this were the first run (see
    #: `_applies_backfill_window`). Empty on a first run, where every source
    #: is new by definition and the distinction carries no information.
    new_source_ids: frozenset[str] = frozenset()

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)


@dataclass(frozen=True)
class _SourceInfo:
    id: str
    enabled: bool


def discover_candidates(
    session: Session,
    articles: Sequence[BlogWatcherArticle],
    *,
    config: Config,
    run: Run,
    now: datetime | None = None,
    scan_started_at: datetime | None = None,
    force: bool = False,
    since: date | None = None,
) -> DiscoveryOutcome:
    """Apply spec 11.4's candidate criteria to `articles`.

    Args:
        session: Application-database session (read-only here).
        articles: Rows from the BlogWatcher join (spec 8.3).
        config: Effective configuration; supplies
            `processing.initial_backfill_days`,
            `processing.unknown_date_limit_per_source`, and
            `network.allowed_schemes`.
        run: The current `running` run row. Only its ID is used, to exclude
            it when asking whether an earlier run ever succeeded.
        now: Reference "now" (aware UTC). Defaults to the current time.
        scan_started_at: When this run's BlogWatcher scan began. Articles
            whose `discovered_date` is at or after it were "discovered by
            BlogWatcher during the current run" (spec 11.4). `None` means
            that information is unavailable, in which case every null-date
            article is treated as discovered this run -- the `run` pipeline
            always supplies it, so `None` only arises for direct callers.
        force: Spec 14.3 `--force`: keep articles whose canonical URL is
            already in BlogBrief.
        since: Spec 14.3 `--since`: drop anything older than this date.

    Returns:
        A `DiscoveryOutcome` whose candidates are ordered newest-first.
    """
    reference_now = _aware(now) if now is not None else datetime.now(UTC)
    allowed_schemes = config.network.allowed_schemes
    first_run = not has_successful_run(session, exclude_run_id=run.id)

    sources_by_canonical = _load_sources(session, allowed_schemes=allowed_schemes)
    known_canonical_urls = _load_known_canonical_urls(session, allowed_schemes=allowed_schemes)
    # Computed once per pass, not per article: "new" is a property of the
    # source's history as it stood when discovery started, and a source must
    # not stop being new halfway through its own batch.
    new_source_ids: frozenset[str] = (
        frozenset() if first_run else _load_new_source_ids(session, sources_by_canonical)
    )
    last_success_end = None if first_run else _last_success_end(session, run=run)

    backfill_cutoff = reference_now - timedelta(days=config.processing.initial_backfill_days)
    scan_start = _aware(scan_started_at) if scan_started_at is not None else None

    skipped: dict[str, int] = defaultdict(int)
    seen_in_batch: set[str] = set()
    accepted: list[Candidate] = []
    # Null-publication-date candidates are held back: spec 11.4 caps them at
    # `unknown_date_limit_per_source` newest per source, which cannot be
    # decided article-by-article.
    undated: dict[str, list[Candidate]] = defaultdict(list)

    for article in articles:
        canonical = try_canonicalize_url(article.url, allowed_schemes=allowed_schemes)
        if canonical is None:
            _logger.warning(
                "skipping BlogWatcher article %d: url %r cannot be canonicalized",
                article.id,
                article.url,
            )
            skipped[SKIP_UNCANONICALIZABLE_URL] += 1
            continue

        source = _match_source(
            article, sources_by_canonical=sources_by_canonical, allowed_schemes=allowed_schemes
        )
        if source is None:
            _logger.warning(
                "skipping BlogWatcher article %d (%s): blog %r is not a known BlogBrief source",
                article.id,
                canonical,
                article.blog_url,
            )
            skipped[SKIP_UNKNOWN_SOURCE] += 1
            continue

        if canonical in seen_in_batch:
            _logger.warning(
                "skipping BlogWatcher article %d: canonical url %s already seen in this batch",
                article.id,
                canonical,
            )
            skipped[SKIP_DUPLICATE_IN_BATCH] += 1
            continue

        if canonical in known_canonical_urls and not force:
            skipped[SKIP_ALREADY_KNOWN] += 1
            continue

        published_at = parse_blogwatcher_timestamp(
            article.published_date, field="published_date", context=article.url
        )
        discovered_at = (
            parse_blogwatcher_timestamp(
                article.discovered_date, field="discovered_date", context=article.url
            )
            or reference_now
        )

        candidate = Candidate(
            source_id=source.id,
            blogwatcher_article_id=article.id,
            title=article.title,
            original_url=article.url,
            canonical_url=canonical,
            published_at=published_at,
            discovered_at=discovered_at,
        )

        backfilling = _applies_backfill_window(
            first_run=first_run, source=source, new_source_ids=new_source_ids
        )
        reason = _reject_reason(
            candidate,
            first_run=first_run,
            backfilling=backfilling,
            source=source,
            backfill_cutoff=backfill_cutoff,
            scan_started_at=scan_start,
            last_success_end=last_success_end,
            since=since,
        )
        if reason is not None:
            skipped[reason] += 1
            continue

        seen_in_batch.add(canonical)
        if backfilling and candidate.published_at is None:
            undated[candidate.source_id].append(candidate)
        else:
            accepted.append(candidate)

    accepted.extend(_apply_unknown_date_limit(undated, config=config, skipped=skipped))

    # Newest-first, with the BlogWatcher id as a deterministic tie-break so
    # two runs over identical data produce identical ordering. Two stable
    # sorts rather than one composite key, because the tie-break runs the
    # *opposite* way to the date: BlogWatcher inserts a scan's articles in
    # page/feed order, which is newest-first, so within one timestamp the
    # lower id is the newer article (see `_apply_unknown_date_limit`).
    accepted.sort(key=lambda c: c.blogwatcher_article_id)
    accepted.sort(key=lambda c: c.effective_date, reverse=True)

    outcome = DiscoveryOutcome(
        candidates=tuple(accepted),
        first_successful_run=first_run,
        considered=len(articles),
        skipped=dict(skipped),
        new_source_ids=new_source_ids,
    )
    _logger.info(
        "candidate discovery: first_run=%s new_sources=%s considered=%d candidates=%d skipped=%s",
        first_run,
        sorted(new_source_ids) or "[]",
        outcome.considered,
        outcome.candidate_count,
        dict(sorted(outcome.skipped.items())) or "{}",
    )
    return outcome


def _applies_backfill_window(
    *,
    first_run: bool,
    source: _SourceInfo,
    new_source_ids: frozenset[str],
) -> bool:
    """Whether this article is subject to the bounded-backfill criteria.

    **Deliberate deviation from spec 11.4.** The spec attaches the
    `initial_backfill_days` window (and the null-date "discovered during this
    run" rule, and the `unknown_date_limit_per_source` cap) to the first
    successful run only; every later run admits any not-yet-known article
    regardless of age.

    A live smoke test showed why that cannot stand: adding a source *after*
    the first run makes its entire feed history "not yet known", so the next
    run ingests all of it. One source with a full-history RSS feed produced
    162 candidates reaching back roughly to 2008 -- and from M5 on, every one
    of those costs LLM calls. The spec's rule is only correct because it
    silently assumes the set of sources never grows.

    So a *newly-seen* source -- one with no row at all in BlogBrief's
    `articles` table when the pass began -- is treated exactly like a
    first-run source: it gets the same bounded backfill. Sources that already
    have history keep the strictly-incremental behavior the spec describes,
    which stays correct for them (a genuinely new post is inside any sane
    window anyway, and narrowing an established source's rule could drop
    real articles after an outage).
    """
    return first_run or source.id in new_source_ids


def _reject_reason(
    candidate: Candidate,
    *,
    first_run: bool,
    backfilling: bool,
    source: _SourceInfo,
    backfill_cutoff: datetime,
    scan_started_at: datetime | None,
    last_success_end: datetime | None,
    since: date | None,
) -> str | None:
    """Spec 11.4's criteria, minus the per-source cap (decided in bulk)."""
    if not first_run and not source.enabled:
        # Spec 11.4 attaches "the source is currently enabled" to later runs
        # only; the first-run criteria list omits it, and it is implemented
        # exactly as written. A newly-seen source on a later run is still a
        # later-run article, so the check applies to it too -- and it is
        # checked before the age rules, since an article from a disabled
        # source is out regardless of its age.
        return SKIP_SOURCE_DISABLED

    reason = (
        _backfill_reason(
            candidate, backfill_cutoff=backfill_cutoff, scan_started_at=scan_started_at
        )
        if backfilling
        else _incremental_reason(
            candidate, backfill_cutoff=backfill_cutoff, last_success_end=last_success_end
        )
    )
    if reason is not None:
        return reason

    # `--since` is applied last: it narrows an already-qualifying set, so the
    # age rule that would have dropped the article anyway is the more
    # informative reason to report.
    if since is not None and candidate.effective_date.date() < since:
        return SKIP_BEFORE_SINCE

    return None


def _backfill_reason(
    candidate: Candidate,
    *,
    backfill_cutoff: datetime,
    scan_started_at: datetime | None,
) -> str | None:
    """Spec 11.4's first-run criteria, also applied to newly-seen sources."""
    if candidate.published_at is not None:
        if candidate.published_at < backfill_cutoff:
            return SKIP_OUTSIDE_BACKFILL_WINDOW
        return None
    if scan_started_at is not None and candidate.discovered_at < scan_started_at:
        # Spec 11.4: an undated article only qualifies during a backfill when
        # BlogWatcher discovered it during *this* run.
        return SKIP_UNKNOWN_DATE_NOT_THIS_RUN
    return None


def _incremental_reason(
    candidate: Candidate,
    *,
    backfill_cutoff: datetime,
    last_success_end: datetime | None,
) -> str | None:
    """The later-run rule for a source that already has history.

    **Deliberate deviation from spec 11.4.** The spec admits, on a later run,
    *any* article whose canonical URL is not already in BlogBrief. That is
    unbounded: it silently assumes BlogWatcher's view of a source only ever
    grows forward. It does not. A source that has landed even one article is
    "established", and the rest of its feed archive is still "not already
    known" -- so a re-scan, a feed that lengthens its window, or a source that
    simply publishes a full-history RSS drags decades of posts in. Measured on
    real data: after the newly-seen-source fix was in place, run 2 still
    admitted 160 old articles from two established sources alone. From M5 on
    each of those is an LLM call.

    An article from an established source is admitted when either:

    - it was **published** within the backfill window (`backfill_cutoff`); or
    - BlogWatcher **discovered** it at or after `R`, the `completed_at` of the
      most recent successful run.

    `R` is the previous run's *completion*, not its start -- see
    `runs.last_successful_run_completed_at`, which carries the argument and
    the single-writer assumption it rests on. Using `started_at` re-admits a
    bootstrap run's entire window-rejected backlog, because that run's own
    scan necessarily discovered everything after the run began.

    Neither clause alone is right:

    - The window alone would drop genuinely new articles whenever the
      pipeline was down longer than `initial_backfill_days` -- the late scan
      that follows an outage discovers real posts that are by then "old", and
      `discovered_at >= R` is exactly the signal that they are new *to us*.
    - The discovered-since-R clause alone cannot flood, because anything
      BlogWatcher had discovered before the last successful run finished was
      offered to that run's own discovery pass and therefore had its chance --
      but it also cannot stand alone, because the window is what covers a
      source whose rows predate `R` for benign reasons (a re-add, a
      BlogWatcher re-scan).

    Together they bound admission without losing outage recovery.

    Undated articles have only the second clause available, and get it. That
    closes the same hole for them (previously they were admitted
    unconditionally). The `unknown_date_limit_per_source` cap deliberately
    does *not* apply here: it is a backfill device for bounding a first
    sighting, and discovered-since-R already bounds an established source.
    """
    if last_success_end is None:  # pragma: no cover -- guarded by the caller
        raise BlogBriefError(
            "candidate discovery reached the incremental rule with no previous "
            "successful run; this contradicts has_successful_run()"
        )

    if candidate.published_at is not None and candidate.published_at >= backfill_cutoff:
        return None
    if candidate.discovered_at >= last_success_end:
        return None
    return SKIP_NOT_RECENT


def _apply_unknown_date_limit(
    undated: dict[str, list[Candidate]],
    *,
    config: Config,
    skipped: dict[str, int],
) -> list[Candidate]:
    """Keep the `unknown_date_limit_per_source` newest undated articles per
    source (spec 11.4), dropping the rest.

    "Newest" is `discovered_at`, then the BlogWatcher article id **ascending**
    -- which is the opposite of a naive tie-break, and deliberate. BlogWatcher
    v0.0.3 stamps one `time.Now()` per blog scan and inserts that scan's
    articles in page/feed order, and both feeds and index pages list
    newest-first. So an all-undated batch (every article from a scraped
    source: BlogWatcher never assigns a publication date to a scraped
    article) arrives with a *single* shared `discovered_at`, and the id is the
    only ordering left -- with the lowest id being the newest post.

    Sorting the id descending, as the first implementation did, therefore kept
    exactly the wrong end: verified against a real 25-article scraped index,
    where a cap of 3 kept the three oldest posts on the page instead of the
    three newest. Two stable sorts express "date descending, id ascending"
    without a composite key that would have to negate one of them.
    """
    limit = config.processing.unknown_date_limit_per_source
    kept: list[Candidate] = []

    for source_id, candidates in undated.items():
        candidates.sort(key=lambda c: c.blogwatcher_article_id)
        candidates.sort(key=lambda c: c.discovered_at, reverse=True)
        kept.extend(candidates[:limit])
        dropped = len(candidates) - len(candidates[:limit])
        if dropped:
            _logger.info(
                "source %s: dropping %d undated article(s) beyond "
                "processing.unknown_date_limit_per_source=%d",
                source_id,
                dropped,
                limit,
            )
            skipped[SKIP_UNKNOWN_DATE_LIMIT] += dropped

    return kept


def _load_sources(session: Session, *, allowed_schemes: Sequence[str]) -> dict[str, _SourceInfo]:
    """Index BlogBrief sources by canonical URL (spec 8.4 step 3's key)."""
    index: dict[str, _SourceInfo] = {}
    for row in session.scalars(select(SourceRow)).all():
        canonical = row.canonical_url or try_canonicalize_url(
            row.url, allowed_schemes=allowed_schemes
        )
        if canonical is None:
            continue
        index[canonical] = _SourceInfo(id=row.id, enabled=bool(row.enabled))
    return index


def _load_known_canonical_urls(session: Session, *, allowed_schemes: Sequence[str]) -> set[str]:
    """Every canonical URL BlogBrief has already recorded (spec 11.4).

    This is BlogBrief's own history, not BlogWatcher's -- exactly what spec
    8.4 requires, since removing a source deletes BlogWatcher's articles.

    **Deliberate extension of spec 11.4.** The spec says "article canonical
    URL is not already present in BlogBrief", which reads as a lookup against
    `articles.canonical_url` alone. That is not sufficient, because spec 10
    lets a *permanent* redirect rewrite `articles.canonical_url` after
    ingestion (`content/acquisition`): a blog that 301s `/posts/foo/` to
    `/posts/foo` leaves a row whose canonical URL no longer equals the
    canonicalized form of the URL BlogWatcher keeps handing us. The next run
    then sees every such article as brand new. Observed in production data as
    105 duplicate rows from a single source -- same titles, both slash
    variants, different `first_seen_run_id`.

    The fix is a set union: an article is "already present" if its
    canonicalized URL matches either a stored `canonical_url` *or* the
    canonicalized form of a stored `original_url`. A redirect-driven canonical
    rewrite therefore cannot make a known BlogWatcher URL look new. No schema
    change, and `--force` keeps its meaning: it bypasses this whole check
    either way.

    **This makes `original_url` immutable provenance -- the URL exactly as
    first ingested from BlogWatcher. Nothing may rewrite it, or the union
    loses the BlogWatcher-side key and this fix silently stops working.** Both
    write sites are annotated with the invariant:
    `content.acquisition._adopt_redirect_target` (which moves `canonical_url`
    only) and `ingestion.persistence._REFRESHABLE` (which excludes it). It was
    briefly violated by the first of those, and the duplicate came straight
    back: `http://engineering.block.xyz/blog/buzz` permanently redirects to
    https, both columns were moved to the https form, and the next run saw
    BlogWatcher's http URL as new.

    Stored `original_url` values that fail canonicalization are skipped --
    they could never have matched a canonicalized BlogWatcher URL anyway.
    """
    known: set[str] = set()
    for canonical_url, original_url in session.execute(
        select(ArticleRow.canonical_url, ArticleRow.original_url)
    ):
        known.add(canonical_url)
        if not original_url or original_url == canonical_url:
            continue
        canonical_original = try_canonicalize_url(original_url, allowed_schemes=allowed_schemes)
        if canonical_original is not None:
            known.add(canonical_original)
    return known


def _last_success_end(session: Session, *, run: Run) -> datetime:
    """`R` for `_incremental_reason`: when the last successful run finished.

    Only called when `has_successful_run` already said an earlier succeeded
    run exists, so `None` here means the two queries disagree -- a bug, not a
    state to paper over with a permissive fallback that would re-open the
    flood.
    """
    completed_at = last_successful_run_completed_at(
        session, exclude_run_id=run.id, before=run.started_at
    )
    if completed_at is None:  # pragma: no cover -- contradicts has_successful_run
        raise BlogBriefError(
            "no succeeded run found for the incremental discovery boundary, "
            "but has_successful_run() reported one"
        )
    return _aware(completed_at)


def _load_new_source_ids(
    session: Session, sources_by_canonical: dict[str, _SourceInfo]
) -> frozenset[str]:
    """Configured sources with no BlogBrief article yet (see
    `_applies_backfill_window`).
    """
    with_history = set(session.scalars(select(ArticleRow.source_id).distinct()).all())
    return frozenset(
        source.id for source in sources_by_canonical.values() if source.id not in with_history
    )


def _match_source(
    article: BlogWatcherArticle,
    *,
    sources_by_canonical: dict[str, _SourceInfo],
    allowed_schemes: Sequence[str],
) -> _SourceInfo | None:
    canonical_blog_url = try_canonicalize_url(article.blog_url, allowed_schemes=allowed_schemes)
    if canonical_blog_url is None:
        return None
    return sources_by_canonical.get(canonical_blog_url)


def _aware(value: datetime) -> datetime:
    """Interpret a naive datetime as UTC (spec 9.1)."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
