"""Content acquisition: feed match -> completeness -> fetch -> extract -> state
(spec 11.6-11.10, 15.2-15.4).

This is the only module in `blogbrief.content` that knows about the database.
Everything it calls -- `feeds`, `completeness`, `fetcher`, `extractor` -- is
pure, and the ADK stage (`sub_agents.fetch_extract`) is a thin wrapper over
this one function, exactly as M3 split `ingestion` from its stages.

The shape of one pass:

1. **Select** the articles this run should acquire (spec 15.4's resumable
   states, plus whatever the previous stage handed over).
2. **Feeds**, once per source (spec 11.6), concurrently, never fatally.
3. **Match + assess** each article against its source's feed index; a complete
   feed body (spec 11.7) means the webpage is never fetched at all.
4. **Fetch** the remainder concurrently, bounded by
   `processing.fetch_concurrency`. No database work happens on those threads.
5. **Extract and persist**, serially on the calling thread, so a single
   `Session` is only ever touched by one thread.

Item-level failures stay item-level (spec 15.2): one article's timeout marks
that article `failed` and nothing else. The single exception is spec 11.6's
last clause -- if there was work to do and *nothing* survived it, the caller is
told, and turns that into a run-level failure.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.blogwatcher.repository import BlogWatcherArticle
from blogbrief.config import Config
from blogbrief.content.canonical_url import try_canonicalize_url
from blogbrief.content.completeness import CompletenessPolicy, assess_completeness
from blogbrief.content.extractor import (
    ExtractionPolicy,
    extract_article,
    from_feed_content,
)
from blogbrief.content.feeds import FeedEntry, FeedLookup, fetch_feed
from blogbrief.content.fetcher import ArticleFetcher, FetchResult
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import Source as SourceRow
from blogbrief.errors import ContentError
from blogbrief.ingestion.timestamps import to_naive_utc
from blogbrief.logging_config import get_logger, redact_secrets

_logger = get_logger("content.acquisition")

# ---------------------------------------------------------------------------
# Which articles this stage may act on.
#
# Spec 15.4 lists `discovered`, `prefiltered`, `fetch_pending`, and retryable
# `failed` as resumable. Spec 11.8's preliminary classification -- the stage
# that decides which `discovered` articles become `fetch_pending` and which
# become `irrelevant` -- is an LLM stage and lands in M5.
#
# Until it does, `discovered` is included here so the pipeline is runnable
# end-to-end: M3 persists candidates as `discovered` and nothing else would
# ever move them on. When M5 inserts the classify stage ahead of this one, the
# agent is constructed with `CLASSIFIED_ELIGIBLE_STATES` instead and the
# interim tuple goes away -- no other change is needed, because the stage reads
# its eligible set from a constructor argument rather than hard-coding it.
# ---------------------------------------------------------------------------
INTERIM_ELIGIBLE_STATES: tuple[str, ...] = (
    constants.ARTICLE_STATE_DISCOVERED,
    constants.ARTICLE_STATE_PREFILTERED,
    constants.ARTICLE_STATE_FETCH_PENDING,
)

CLASSIFIED_ELIGIBLE_STATES: tuple[str, ...] = (
    constants.ARTICLE_STATE_PREFILTERED,
    constants.ARTICLE_STATE_FETCH_PENDING,
)

# States that mean "a previous run started this article and did not finish it".
# These resume regardless of whether the current run's discovery stage listed
# them, which is what spec 15.4's resumption guarantee amounts to. `discovered`
# and `prefiltered` are deliberately *not* here: an article in one of those
# states that this run's discovery stage did not select was excluded on purpose
# (spec 11.4's incremental filter), and dragging it back in would undo that.
CARRY_OVER_STATES: tuple[str, ...] = (constants.ARTICLE_STATE_FETCH_PENDING,)


@dataclass(frozen=True)
class ArticleOutcome:
    """What happened to one article in one pass."""

    article_id: str
    source_id: str
    canonical_url: str
    status: str
    feed_matched: bool = False
    feed_complete: bool = False
    fetched_webpage: bool = False
    word_count: int = 0
    strategy: str | None = None
    error_code: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.status == constants.ARTICLE_STATE_FETCHED


@dataclass(frozen=True)
class AcquisitionResult:
    """Everything the stage agent needs to report on one pass."""

    outcomes: tuple[ArticleOutcome, ...] = ()
    feeds: tuple[FeedLookup, ...] = ()
    skipped_exhausted: int = 0

    @property
    def fetched_ids(self) -> tuple[str, ...]:
        return tuple(o.article_id for o in self.outcomes if o.succeeded)

    @property
    def failed_ids(self) -> tuple[str, ...]:
        return tuple(o.article_id for o in self.outcomes if not o.succeeded)

    @property
    def feed_complete_count(self) -> int:
        return sum(1 for o in self.outcomes if o.feed_complete)

    @property
    def webpage_fetch_count(self) -> int:
        return sum(1 for o in self.outcomes if o.fetched_webpage)

    @property
    def feed_failure_count(self) -> int:
        return sum(1 for lookup in self.feeds if not lookup.ok)

    @property
    def feed_success_count(self) -> int:
        return sum(1 for lookup in self.feeds if lookup.ok)

    @property
    def error_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for outcome in self.outcomes:
            if outcome.error_code:
                counts[outcome.error_code] = counts.get(outcome.error_code, 0) + 1
        return dict(sorted(counts.items()))

    @property
    def all_unprocessable(self) -> bool:
        """Spec 11.6's last clause: work was attempted and none of it survived."""
        return bool(self.outcomes) and not self.fetched_ids

    @property
    def looks_systemic(self) -> bool:
        """`all_unprocessable`, with no evidence anywhere that the network works.

        Spec 11.6's escalation exists to stop a run whose own plumbing is
        broken -- not to veto a report because the day's stragglers stayed
        flaky. Narrowed 2026-07-27 after a real incremental run died here:
        the only two articles left to fetch were a comments page that
        extracts below the word floor and a blog with a local TLS trust
        problem, both failed again, and the run aborted with 62 summarized
        articles sitting ready for selection.

        A fetched feed, or a fetched webpage -- even one whose extraction
        then failed -- is proof the network path works, which makes the
        failures article-specific; article-specific failures are charged to
        the articles (their `fetch_attempts` ceiling retires them), never to
        the run.
        """
        return (
            self.all_unprocessable
            and self.feed_success_count == 0
            and self.webpage_fetch_count == 0
        )


@dataclass
class _Pending:
    """One article carried between the pipeline's phases.

    `fetch_url` and `source_id` are snapshotted off the ORM row on purpose:
    the fetch phase runs on worker threads, and reading a mapped attribute
    there could emit a lazy load against a `Session` that belongs to another
    thread. Nothing on those threads touches `row` at all.
    """

    row: ArticleRow
    fetch_url: str
    source_id: str
    entry: FeedEntry | None = None
    feed_body: str | None = None
    feed_complete: bool = False
    result: FetchResult | None = None
    error: ContentError | None = None
    feed_lookup_ok: bool = True


@dataclass(frozen=True)
class _SourceContext:
    """Per-source settings the feed and fetch phases need."""

    source_id: str
    feed_url: str | None
    user_agent: str | None


def acquire_content(
    session: Session,
    *,
    config: Config,
    fetcher: ArticleFetcher,
    article_ids: Sequence[str] | None = None,
    eligible_states: Sequence[str] = INTERIM_ELIGIBLE_STATES,
    discovered_feed_urls: Mapping[str, str] | None = None,
    completeness_policy: CompletenessPolicy | None = None,
    extraction_policy: ExtractionPolicy | None = None,
    now: datetime | None = None,
) -> AcquisitionResult:
    """Run one content-acquisition pass (spec 11.6-11.10).

    Args:
        session: An open session; the caller owns the transaction.
        config: Effective configuration.
        fetcher: The guarded HTTP client, already built with this run's policy.
        article_ids: Article IDs the previous stage produced. `None` means
            "every eligible article in the database", which is what a resume-only
            run does.
        eligible_states: Which `articles.status` values may be acted on. See
            the module's `INTERIM_ELIGIBLE_STATES` note.
        discovered_feed_urls: `source_id -> feed URL` discovered by BlogWatcher,
            used only where YAML gave no `feed_url` (spec 11.6).
        now: Injected clock, for deterministic tests.
    """
    timestamp = to_naive_utc(now or datetime.now(UTC))
    completeness = completeness_policy or CompletenessPolicy()
    extraction = extraction_policy or ExtractionPolicy.from_config(config)
    allowed_schemes = config.network.allowed_schemes

    rows, exhausted = select_articles(
        session, article_ids=article_ids, eligible_states=eligible_states
    )
    if not rows:
        _logger.info("content stage: no eligible articles")
        return AcquisitionResult(skipped_exhausted=exhausted)

    contexts = _source_contexts(
        session,
        source_ids={row.source_id for row in rows},
        config=config,
        discovered_feed_urls=discovered_feed_urls or {},
    )
    lookups = _fetch_feeds(
        fetcher,
        contexts,
        concurrency=config.processing.fetch_concurrency,
        allowed_schemes=allowed_schemes,
    )

    pending = [_match_feed(row, lookups.get(row.source_id), policy=completeness) for row in rows]
    to_fetch = [item for item in pending if not item.feed_complete]

    _logger.info(
        "content stage: %d article(s) eligible, %d complete from feed, %d to fetch",
        len(pending),
        len(pending) - len(to_fetch),
        len(to_fetch),
    )

    _fetch_pages(
        fetcher,
        to_fetch,
        contexts=contexts,
        concurrency=config.processing.fetch_concurrency,
    )

    outcomes = [
        _persist(
            item,
            session,
            extraction=extraction,
            timestamp=timestamp,
            allowed_schemes=allowed_schemes,
        )
        for item in pending
    ]
    session.flush()

    result = AcquisitionResult(
        outcomes=tuple(outcomes),
        feeds=tuple(lookups.values()),
        skipped_exhausted=exhausted,
    )
    _logger.info(
        "content stage finished: %d fetched, %d failed, %d from feed content, "
        "%d feed fetch failure(s)%s",
        len(result.fetched_ids),
        len(result.failed_ids),
        result.feed_complete_count,
        result.feed_failure_count,
        f", errors={result.error_counts}" if result.error_counts else "",
    )
    return result


def select_articles(
    session: Session,
    *,
    article_ids: Sequence[str] | None,
    eligible_states: Sequence[str] = INTERIM_ELIGIBLE_STATES,
    max_attempts: int = constants.MAX_FETCH_ATTEMPTS,
) -> tuple[list[ArticleRow], int]:
    """Pick the articles to acquire, honoring spec 15.4's resumption rules.

    The result is the **union** of:

    - the articles named by `article_ids` -- the previous stage's output for
      this run -- that are in an eligible state; and
    - every carry-over: an article left `fetch_pending` by an interrupted run,
      or `failed` with a retryable `last_error_code` (spec 15.3). These resume
      whether or not this run's discovery stage listed them, which is exactly
      what spec 15.4 promises.

    A state filter applies to both halves, so naming an article that is
    `irrelevant`, `summarized`, or `reported` does not resurrect it -- spec
    15.4 forbids reconsidering those without `--force`.

    `article_ids=None` means "every eligible article", which is what a
    resume-only invocation wants.

    Returns the rows and the number of otherwise-retryable articles that were
    skipped for having exhausted `MAX_FETCH_ATTEMPTS`.
    """
    states = tuple(eligible_states)
    statement = select(ArticleRow).where(
        ArticleRow.status.in_(states + (constants.ARTICLE_STATE_FAILED,))
    )
    if article_ids is not None:
        statement = statement.where(
            or_(
                ArticleRow.id.in_(set(article_ids)),
                ArticleRow.status.in_(CARRY_OVER_STATES + (constants.ARTICLE_STATE_FAILED,)),
            )
        )

    rows = list(session.scalars(statement.order_by(ArticleRow.discovered_at.desc())).all())

    selected: list[ArticleRow] = []
    exhausted = 0
    for row in rows:
        if row.status != constants.ARTICLE_STATE_FAILED:
            selected.append(row)
            continue
        if (row.last_error_code or "") not in constants.RETRYABLE_ERROR_CODES:
            continue
        if row.fetch_attempts >= max_attempts:
            exhausted += 1
            _logger.info(
                "article %s has exhausted %d fetch attempts; not resuming it",
                row.id,
                row.fetch_attempts,
            )
            continue
        selected.append(row)

    return selected, exhausted


def map_discovered_feed_urls(
    session: Session,
    articles: Iterable[BlogWatcherArticle],
    *,
    allowed_schemes: Sequence[str],
) -> dict[str, str]:
    """Map `source_id -> feed URL discovered by BlogWatcher` (spec 11.6).

    BlogWatcher records the feed it found on the *blog* row, which BlogBrief
    only sees through the article join. Blogs are matched to BlogBrief sources
    by canonical homepage URL, the same key reconciliation uses (spec 8.4).
    """
    by_canonical = {row.canonical_url: row.id for row in session.scalars(select(SourceRow)).all()}

    discovered: dict[str, str] = {}
    for article in articles:
        if not article.feed_url:
            continue
        canonical = try_canonicalize_url(article.blog_url, allowed_schemes=allowed_schemes)
        if canonical is None:
            continue
        source_id = by_canonical.get(canonical)
        if source_id is not None:
            discovered.setdefault(source_id, article.feed_url)
    return discovered


# ---------------------------------------------------------------------------
# Phases
# ---------------------------------------------------------------------------


def _source_contexts(
    session: Session,
    *,
    source_ids: set[str],
    config: Config,
    discovered_feed_urls: Mapping[str, str],
) -> dict[str, _SourceContext]:
    """Resolve each source's feed URL and user-agent override.

    Spec 11.6: YAML's `feed_url` wins; otherwise "use the feed URL discovered
    and stored by BlogWatcher". Spec 7.3's per-source `user_agent` overrides
    `network.user_agent` for the same source's requests.
    """
    configured = {source.id: source for source in config.sources}
    rows = {
        row.id: row
        for row in session.scalars(select(SourceRow).where(SourceRow.id.in_(source_ids))).all()
    }

    contexts: dict[str, _SourceContext] = {}
    for source_id in sorted(source_ids):
        source = configured.get(source_id)
        row = rows.get(source_id)
        feed_url = (
            (source.feed_url if source else None)
            or (row.feed_url if row else None)
            or discovered_feed_urls.get(source_id)
        )
        user_agent = (source.user_agent if source else None) or (row.user_agent if row else None)
        contexts[source_id] = _SourceContext(
            source_id=source_id, feed_url=feed_url, user_agent=user_agent
        )
    return contexts


def _fetch_feeds(
    fetcher: ArticleFetcher,
    contexts: Mapping[str, _SourceContext],
    *,
    concurrency: int,
    allowed_schemes: Sequence[str],
) -> dict[str, FeedLookup]:
    """Spec 11.6 step 1: fetch each relevant source's feed exactly once."""
    if not contexts:
        return {}

    def one(context: _SourceContext) -> FeedLookup:
        return fetch_feed(
            fetcher,
            context.feed_url,
            source_id=context.source_id,
            user_agent=context.user_agent,
            allowed_schemes=allowed_schemes,
        )

    ordered = [contexts[key] for key in sorted(contexts)]
    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(ordered)))) as pool:
        lookups = list(pool.map(one, ordered))
    return {lookup.source_id: lookup for lookup in lookups}


def _match_feed(
    row: ArticleRow, lookup: FeedLookup | None, *, policy: CompletenessPolicy
) -> _Pending:
    """Spec 11.6 steps 4-5 and spec 11.7 for one article."""
    item = _Pending(
        row=row,
        # `original_url` is immutable provenance (see `_adopt_redirect_target`),
        # so refetching an article that permanently redirected re-traverses the
        # redirect -- one extra hop, and the correct trade for never losing the
        # BlogWatcher-side key that discovery deduplicates on.
        fetch_url=row.original_url,
        source_id=row.source_id,
        feed_lookup_ok=lookup.ok if lookup else True,
    )
    entry = lookup.match(row.canonical_url) if lookup else None
    if entry is None:
        return item

    item.entry = entry
    body = entry.body_text
    verdict = assess_completeness(
        body, html=entry.content_html, title=entry.title or row.title, policy=policy
    )
    item.feed_body = body
    item.feed_complete = verdict.complete

    _logger.debug(
        "feed entry matched for article %s: %d words, complete=%s%s",
        row.id,
        verdict.word_count,
        verdict.complete,
        f" ({verdict.reason})" if verdict.reason else "",
    )
    return item


def _fetch_pages(
    fetcher: ArticleFetcher,
    items: Sequence[_Pending],
    *,
    contexts: Mapping[str, _SourceContext],
    concurrency: int,
) -> None:
    """Spec 11.9, fanned out. Stores a result or an error on each item.

    Nothing here touches the session: the ORM objects are read for their URL
    and source only, and all writing happens back on the calling thread.
    """
    if not items:
        return

    def one(item: _Pending) -> None:
        context = contexts.get(item.source_id)
        try:
            item.result = fetcher.fetch(
                item.fetch_url,
                user_agent=context.user_agent if context else None,
            )
        except ContentError as exc:
            item.error = exc

    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(items)))) as pool:
        list(pool.map(one, items))


def _persist(
    item: _Pending,
    session: Session,
    *,
    extraction: ExtractionPolicy,
    timestamp: datetime,
    allowed_schemes: Sequence[str],
) -> ArticleOutcome:
    """Extract, transition, and write one article's row (spec 9.2, 11.10)."""
    row = item.row
    _store_feed_fields(row, item)

    if item.feed_complete and item.feed_body:
        content = from_feed_content(item.feed_body, policy=extraction)
        _mark_fetched(row, content.text, content.content_hash, timestamp)
        _logger.info(
            "article %s satisfied from feed content (%d words); no webpage fetch",
            row.id,
            content.word_count,
        )
        return ArticleOutcome(
            article_id=row.id,
            source_id=row.source_id,
            canonical_url=row.canonical_url,
            status=row.status,
            feed_matched=True,
            feed_complete=True,
            word_count=content.word_count,
            strategy=content.strategy,
        )

    # Every path below counts as a webpage fetch attempt (spec 9.2).
    row.fetch_attempts += 1

    if item.error is not None:
        return _mark_failed(row, item, item.error, timestamp)

    result = item.result
    if result is None:  # pragma: no cover - defensive; one of the two is always set
        return _mark_failed(row, item, ContentError("no fetch was attempted"), timestamp)

    try:
        # `feed_fallback` is spec 11.10's exemption from the 100-word floor.
        # In this control flow a feed-complete article has already returned
        # above, so the argument is a safety net rather than a live path -- it
        # matters if a future caller disables the feed short-circuit, and
        # `extractor.extract_article` is unit-tested on it directly.
        content = extract_article(
            result.content,
            url=result.final_url,
            policy=extraction,
            feed_fallback=item.feed_body if item.feed_complete else None,
        )
    except ContentError as exc:
        return _mark_failed(row, item, exc, timestamp, fetched_webpage=True)

    _adopt_redirect_target(session, row, result, allowed_schemes=allowed_schemes)
    _mark_fetched(row, content.text, content.content_hash, timestamp)
    _logger.info(
        "article %s fetched and extracted: %d words via %s%s",
        row.id,
        content.word_count,
        content.strategy,
        " (truncated)" if content.truncated else "",
    )
    return ArticleOutcome(
        article_id=row.id,
        source_id=row.source_id,
        canonical_url=row.canonical_url,
        status=row.status,
        feed_matched=item.entry is not None,
        fetched_webpage=True,
        word_count=content.word_count,
        strategy=content.strategy,
    )


def _store_feed_fields(row: ArticleRow, item: _Pending) -> None:
    """Spec 11.6 step 5: store whatever the feed gave us, matched or not."""
    if item.entry is None:
        # A source whose feed simply lacks this item is not a failure; spec
        # 15.2 lists "feed item not found" as item-level, and the item still
        # has a perfectly good webpage to fetch.
        row.feed_content_complete = False if item.feed_lookup_ok else None
        return
    row.feed_excerpt = item.entry.excerpt
    row.feed_content = item.entry.content_text
    row.feed_content_complete = item.feed_complete


def _mark_fetched(row: ArticleRow, text: str, digest: str, timestamp: datetime) -> None:
    """`fetch_pending`/`discovered` -> `fetched` (spec 9.2)."""
    row.extracted_content = text
    row.content_hash = digest
    row.status = constants.ARTICLE_STATE_FETCHED
    row.last_error_code = None
    row.last_error_message = None
    row.updated_at = timestamp


def _mark_failed(
    row: ArticleRow,
    item: _Pending,
    exc: ContentError,
    timestamp: datetime,
    *,
    fetched_webpage: bool = False,
) -> ArticleOutcome:
    """-> `failed`, with the error code spec 15.4 later reads to resume."""
    row.status = constants.ARTICLE_STATE_FAILED
    row.last_error_code = exc.error_code
    row.last_error_message = redact_secrets(exc.message)[:2000]
    row.updated_at = timestamp

    _logger.warning(
        "article %s failed: %s [%s] (attempt %d)",
        row.id,
        row.last_error_message,
        exc.error_code,
        row.fetch_attempts,
    )
    return ArticleOutcome(
        article_id=row.id,
        source_id=row.source_id,
        canonical_url=row.canonical_url,
        status=row.status,
        feed_matched=item.entry is not None,
        fetched_webpage=fetched_webpage,
        error_code=exc.error_code,
    )


def _adopt_redirect_target(
    session: Session,
    row: ArticleRow,
    result: FetchResult,
    *,
    allowed_schemes: Sequence[str],
) -> None:
    """Spec 10: adopt a permanent redirect's target as the canonical URL.

    Only for a chain that was permanent end to end (301/308), and only when no
    other row already owns the target -- `articles.canonical_url` is unique, and
    two candidates collapsing onto one destination must not abort the run.

    **Only `canonical_url` moves. `original_url` is immutable provenance: the
    URL exactly as first ingested from BlogWatcher, and nothing anywhere may
    rewrite it.** Candidate discovery recognizes an already-ingested article by
    `canonical_url` *or* by the canonicalized `original_url`
    (`ingestion.discovery._load_known_canonical_urls`), and the second half of
    that union is the only key that still matches what BlogWatcher reports
    after this function moves the first half. Rewriting `original_url` here to
    the redirect target destroyed it -- measured on real data:
    `http://engineering.block.xyz/blog/buzz` was re-ingested as a duplicate on
    the next run once both URLs had been moved to the https form.
    """
    if not result.permanently_redirected:
        return
    canonical = try_canonicalize_url(result.final_url, allowed_schemes=allowed_schemes)
    if canonical is None or canonical == row.canonical_url:
        return

    clash = session.scalars(
        select(ArticleRow.id).where(ArticleRow.canonical_url == canonical)
    ).first()
    if clash is not None and clash != row.id:
        _logger.info(
            "article %s permanently redirects to a URL already held by article %s; "
            "keeping the original canonical URL",
            row.id,
            clash,
        )
        return

    _logger.info(
        "article %s permanently redirected: canonical URL %s -> %s",
        row.id,
        redact_secrets(row.canonical_url),
        redact_secrets(canonical),
    )
    row.canonical_url = canonical


__all__ = [
    "CLASSIFIED_ELIGIBLE_STATES",
    "INTERIM_ELIGIBLE_STATES",
    "AcquisitionResult",
    "ArticleOutcome",
    "acquire_content",
    "map_discovered_feed_urls",
    "select_articles",
]
