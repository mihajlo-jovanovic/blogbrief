"""Candidate discovery: which BlogWatcher articles this run should process
(spec 11.4).

The rules differ between the first successful run (a bounded backfill) and
every later run (strictly incremental). Both are implemented here as a pure
filter over `BlogWatcherArticle` values plus two lookups against the
application database -- the `sources` table and the set of canonical URLs
already known -- so the whole decision table is unit-testable without an
agent, a runner, or a subprocess.

Nothing here writes: persistence is `ingestion.persistence` (spec 11.5).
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
from blogbrief.ingestion.runs import has_successful_run
from blogbrief.ingestion.timestamps import parse_blogwatcher_timestamp
from blogbrief.logging_config import get_logger

_logger = get_logger("ingestion.discovery")

# Reasons an article was not made a candidate. Kept as constants so log
# lines, counters, and tests cannot drift apart.
SKIP_UNCANONICALIZABLE_URL = "uncanonicalizable_url"
SKIP_UNKNOWN_SOURCE = "unknown_source"
SKIP_DUPLICATE_IN_BATCH = "duplicate_in_batch"
SKIP_ALREADY_KNOWN = "already_known"
SKIP_SOURCE_DISABLED = "source_disabled"
SKIP_OUTSIDE_BACKFILL_WINDOW = "outside_backfill_window"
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
    known_canonical_urls = _load_known_canonical_urls(session)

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

        reason = _reject_reason(
            candidate,
            first_run=first_run,
            source=source,
            backfill_cutoff=backfill_cutoff,
            scan_started_at=scan_start,
            since=since,
        )
        if reason is not None:
            skipped[reason] += 1
            continue

        seen_in_batch.add(canonical)
        if first_run and candidate.published_at is None:
            undated[candidate.source_id].append(candidate)
        else:
            accepted.append(candidate)

    accepted.extend(_apply_unknown_date_limit(undated, config=config, skipped=skipped))

    # Newest-first, with the BlogWatcher id as a deterministic tie-break so
    # two runs over identical data produce identical ordering.
    accepted.sort(key=lambda c: (c.effective_date, c.blogwatcher_article_id), reverse=True)

    outcome = DiscoveryOutcome(
        candidates=tuple(accepted),
        first_successful_run=first_run,
        considered=len(articles),
        skipped=dict(skipped),
    )
    _logger.info(
        "candidate discovery: first_run=%s considered=%d candidates=%d skipped=%s",
        first_run,
        outcome.considered,
        outcome.candidate_count,
        dict(sorted(outcome.skipped.items())) or "{}",
    )
    return outcome


def _reject_reason(
    candidate: Candidate,
    *,
    first_run: bool,
    source: _SourceInfo,
    backfill_cutoff: datetime,
    scan_started_at: datetime | None,
    since: date | None,
) -> str | None:
    """Spec 11.4's criteria, minus the per-source cap (decided in bulk)."""
    if first_run:
        if candidate.published_at is not None:
            if candidate.published_at < backfill_cutoff:
                return SKIP_OUTSIDE_BACKFILL_WINDOW
        elif scan_started_at is not None and candidate.discovered_at < scan_started_at:
            # Spec 11.4: an undated article only qualifies on the first run
            # when BlogWatcher discovered it during *this* run.
            return SKIP_UNKNOWN_DATE_NOT_THIS_RUN
    elif not source.enabled:
        # Spec 11.4 attaches "the source is currently enabled" to later runs
        # only; the first-run criteria list omits it, and it is implemented
        # exactly as written.
        return SKIP_SOURCE_DISABLED

    if since is not None and candidate.effective_date.date() < since:
        return SKIP_BEFORE_SINCE

    return None


def _apply_unknown_date_limit(
    undated: dict[str, list[Candidate]],
    *,
    config: Config,
    skipped: dict[str, int],
) -> list[Candidate]:
    """Keep the `unknown_date_limit_per_source` newest undated articles per
    source (spec 11.4), dropping the rest.
    """
    limit = config.processing.unknown_date_limit_per_source
    kept: list[Candidate] = []

    for source_id, candidates in undated.items():
        candidates.sort(key=lambda c: (c.discovered_at, c.blogwatcher_article_id), reverse=True)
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


def _load_known_canonical_urls(session: Session) -> set[str]:
    """Every canonical URL BlogBrief has already recorded (spec 11.4).

    This is BlogBrief's own history, not BlogWatcher's -- exactly what spec
    8.4 requires, since removing a source deletes BlogWatcher's articles.
    """
    return set(session.scalars(select(ArticleRow.canonical_url)).all())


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
