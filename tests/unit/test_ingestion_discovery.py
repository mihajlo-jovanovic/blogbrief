"""Unit tests for `blogbrief.ingestion.discovery` (spec 11.4).

Every case here is expressed as "given these BlogWatcher rows and this
history, which canonical URLs become candidates?" -- the shape spec 11.4
itself uses.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.blogwatcher.repository import BlogWatcherArticle
from blogbrief.config import Config
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import Run
from blogbrief.db.repositories import upsert_sources
from blogbrief.ingestion.discovery import (
    SKIP_ALREADY_KNOWN,
    SKIP_BEFORE_SINCE,
    SKIP_DUPLICATE_IN_BATCH,
    SKIP_NOT_RECENT,
    SKIP_OUTSIDE_BACKFILL_WINDOW,
    SKIP_SOURCE_DISABLED,
    SKIP_UNCANONICALIZABLE_URL,
    SKIP_UNKNOWN_DATE_LIMIT,
    SKIP_UNKNOWN_DATE_NOT_THIS_RUN,
    SKIP_UNKNOWN_SOURCE,
    DiscoveryOutcome,
    discover_candidates,
)
from blogbrief.ingestion.runs import finalize_run, start_run
from tests.conftest import make_config

NOW = datetime(2026, 7, 25, 12, 0, tzinfo=UTC)
SCAN_STARTED_AT = NOW - timedelta(minutes=5)
#: `R` in discovery's later-run rule: when the last successful run *finished*.
#: Pinned to the test clock rather than left to `finalize_run`'s default,
#: since every established-source decision is measured against it.
LAST_SUCCESS_COMPLETED_AT = NOW - timedelta(hours=1)

_SOURCES = [
    {"id": "alpha", "name": "Alpha", "url": "https://alpha.example/"},
    {"id": "beta", "name": "Beta", "url": "https://beta.example/posts/"},
    {"id": "gamma", "name": "Gamma", "url": "https://gamma.example/", "enabled": False},
]


def _config(tmp_path: Path, **processing: object) -> Config:
    return make_config(
        tmp_path,
        sources=_SOURCES,
        processing={"initial_backfill_days": 7, "unknown_date_limit_per_source": 2, **processing},
    )


def _article(
    article_id: int,
    *,
    blog: str = "alpha",
    url: str | None = None,
    published: str | None = None,
    discovered: str | None = None,
    title: str = "A post",
) -> BlogWatcherArticle:
    blog_urls = {
        "alpha": ("Alpha", "https://alpha.example/"),
        "beta": ("Beta", "https://beta.example/posts/"),
        "gamma": ("Gamma", "https://gamma.example/"),
        "delta": ("Delta", "https://delta.example/"),
    }
    blog_name, blog_url = blog_urls[blog]
    return BlogWatcherArticle(
        id=article_id,
        blog_id=article_id % 10,
        blog_name=blog_name,
        blog_url=blog_url,
        feed_url=None,
        scrape_selector=None,
        user_agent=None,
        title=title,
        url=url if url is not None else f"{blog_url}post-{article_id}",
        published_date=published,
        discovered_date=discovered if discovered is not None else _iso(NOW - timedelta(minutes=1)),
        is_read=False,
    )


def _iso(value: datetime) -> str:
    return value.isoformat()


def _prepare(
    session: Session,
    config: Config,
    *,
    previous_success: bool,
    previous_success_completed_at: datetime = LAST_SUCCESS_COMPLETED_AT,
) -> Run:
    """Seed `sources`, optionally a succeeded run, and start the current one.

    The earlier run is given a five-minute duration so that "discovered while
    the previous run was in flight" is expressible -- that window is where the
    original `started_at` boundary went wrong.
    """
    upsert_sources(session, config)
    if previous_success:
        earlier = start_run(
            session,
            config_hash="earlier",
            now=previous_success_completed_at - timedelta(minutes=5),
        )
        finalize_run(
            session,
            earlier,
            status=constants.RUN_STATUS_SUCCEEDED,
            now=previous_success_completed_at,
        )
    return start_run(session, config_hash="current", now=NOW)


def _canonical_urls(outcome: DiscoveryOutcome) -> list[str]:
    return [candidate.canonical_url for candidate in outcome.candidates]


def _store_article(
    session: Session,
    run: Run,
    *,
    canonical_url: str,
    original_url: str | None = None,
    source_id: str = "alpha",
    title: str = "Existing",
) -> ArticleRow:
    """Put one already-ingested article in BlogBrief's history.

    `original_url` defaults to `canonical_url`; passing a different value
    models spec 10's permanent-redirect rewrite, which moves `canonical_url`
    while leaving `original_url` as the URL BlogWatcher still reports.
    """
    row = ArticleRow(
        source_id=source_id,
        title=title,
        original_url=original_url if original_url is not None else canonical_url,
        canonical_url=canonical_url,
        discovered_at=datetime(2026, 7, 1),
        first_seen_run_id=run.id,
        status=constants.ARTICLE_STATE_SUMMARIZED,
        created_at=datetime(2026, 7, 1),
        updated_at=datetime(2026, 7, 1),
    )
    session.add(row)
    session.flush()
    return row


# ---------------------------------------------------------------------------
# First successful run: bounded backfill
# ---------------------------------------------------------------------------


def test_first_run_backfills_within_the_window_only(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    config = _config(tmp_path)
    articles = [
        _article(1, published=_iso(NOW - timedelta(days=1))),
        _article(2, published=_iso(NOW - timedelta(days=6, hours=23))),
        _article(3, published=_iso(NOW - timedelta(days=8))),
        _article(4, published=_iso(NOW - timedelta(days=400))),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=False)
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert outcome.first_successful_run is True
    assert _canonical_urls(outcome) == [
        "https://alpha.example/post-1",
        "https://alpha.example/post-2",
    ]
    assert outcome.skipped[SKIP_OUTSIDE_BACKFILL_WINDOW] == 2
    assert outcome.considered == 4


def test_first_run_accepts_undated_articles_discovered_by_this_scan(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """Spec 11.4: `published_date IS NULL` qualifies only when BlogWatcher
    discovered the article during the current run.
    """
    config = _config(tmp_path)
    articles = [
        _article(1, discovered=_iso(NOW - timedelta(minutes=1))),
        _article(2, discovered=_iso(NOW - timedelta(days=3))),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=False)
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert _canonical_urls(outcome) == ["https://alpha.example/post-1"]
    assert outcome.skipped[SKIP_UNKNOWN_DATE_NOT_THIS_RUN] == 1


def test_first_run_caps_undated_articles_per_source(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """Spec 11.4: at most `unknown_date_limit_per_source` newest per source."""
    config = _config(tmp_path, unknown_date_limit_per_source=2)
    articles = [
        _article(1, blog="alpha", discovered=_iso(NOW - timedelta(minutes=4))),
        _article(2, blog="alpha", discovered=_iso(NOW - timedelta(minutes=3))),
        _article(3, blog="alpha", discovered=_iso(NOW - timedelta(minutes=2))),
        _article(4, blog="beta", discovered=_iso(NOW - timedelta(minutes=4))),
        _article(5, blog="beta", discovered=_iso(NOW - timedelta(minutes=1))),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=False)
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    # The two newest alpha articles and both beta articles survive; the
    # oldest alpha article is dropped by the per-source cap.
    assert sorted(_canonical_urls(outcome)) == [
        "https://alpha.example/post-2",
        "https://alpha.example/post-3",
        "https://beta.example/posts/post-4",
        "https://beta.example/posts/post-5",
    ]
    assert outcome.skipped[SKIP_UNKNOWN_DATE_LIMIT] == 1


def test_the_undated_cap_keeps_the_newest_of_a_single_scan_batch(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """BlogWatcher stamps one `discovered_date` per blog scan and inserts that
    scan's articles in page/feed order -- newest first -- so within a batch
    the *lowest* id is the newest article and the cap must keep those.

    This is the whole ordering signal for a scraped source, which never gets a
    publication date at all.
    """
    config = _config(tmp_path, unknown_date_limit_per_source=3)
    batch_discovered_at = _iso(NOW - timedelta(minutes=1))
    articles = [_article(index, discovered=batch_discovered_at) for index in range(1, 11)]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=False)
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert sorted(_canonical_urls(outcome)) == [
        "https://alpha.example/post-1",
        "https://alpha.example/post-2",
        "https://alpha.example/post-3",
    ]
    assert outcome.skipped[SKIP_UNKNOWN_DATE_LIMIT] == 7
    # ...and the surviving three come out in the same newest-first order.
    assert _canonical_urls(outcome) == sorted(_canonical_urls(outcome))


def test_first_run_cap_does_not_touch_dated_articles(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    config = _config(tmp_path, unknown_date_limit_per_source=1)
    articles = [
        _article(index, published=_iso(NOW - timedelta(days=1, minutes=index)))
        for index in range(1, 6)
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=False)
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert outcome.candidate_count == 5
    assert SKIP_UNKNOWN_DATE_LIMIT not in outcome.skipped


def test_first_run_without_a_scan_start_accepts_every_undated_article(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """`scan_started_at=None` means "unknown", and is treated permissively --
    documented behavior for direct callers outside the pipeline.
    """
    config = _config(tmp_path, unknown_date_limit_per_source=5)
    articles = [_article(1, discovered=_iso(NOW - timedelta(days=30)))]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=False)
        outcome = discover_candidates(
            session, articles, config=config, run=run, now=NOW, scan_started_at=None
        )

    assert outcome.candidate_count == 1


def test_first_run_ignores_the_enabled_flag(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """Spec 11.4 attaches "the source is currently enabled" to later runs
    only; the first-run criteria are implemented exactly as written.
    """
    config = _config(tmp_path)
    articles = [_article(1, blog="gamma", published=_iso(NOW - timedelta(days=1)))]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=False)
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert _canonical_urls(outcome) == ["https://gamma.example/post-1"]


# ---------------------------------------------------------------------------
# Later runs: strictly incremental
# ---------------------------------------------------------------------------


def test_later_run_bounds_an_established_source(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """Deliberate deviation from spec 11.4, which would admit every unknown
    URL here regardless of age.

    An article from a source that already has history is admitted only if it
    was published inside the backfill window *or* BlogWatcher discovered it
    since the last successful run started (`R`). Anything older on both counts
    had its chance in an earlier run.
    """
    config = _config(tmp_path)
    old = _iso(NOW - timedelta(days=900))
    articles = [
        # Old and long since discovered: the flood this rule exists to stop.
        _article(1, published=old, discovered=old),
        # Old, but only just discovered -- an outage-recovery scan, or a feed
        # that grew a longer window. Admitted by the `discovered_at >= R` arm.
        _article(2, published=old, discovered=_iso(NOW - timedelta(minutes=30))),
        # Recently published, discovered long ago (a backdated feed edit).
        # Admitted by the window arm.
        _article(3, published=_iso(NOW - timedelta(days=1)), discovered=old),
        # Undated has only the `R` arm available.
        _article(4, discovered=old),
        _article(5, discovered=_iso(NOW - timedelta(minutes=30))),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        _store_article(session, run, canonical_url="https://alpha.example/already-ingested")
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert outcome.first_successful_run is False
    assert sorted(_canonical_urls(outcome)) == [
        "https://alpha.example/post-2",
        "https://alpha.example/post-3",
        "https://alpha.example/post-5",
    ]
    assert outcome.skipped == {SKIP_NOT_RECENT: 2}


def test_the_undated_cap_does_not_apply_to_an_established_source(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """`unknown_date_limit_per_source` is a backfill device for bounding a
    first sighting; for an established source `discovered_at >= R` already
    bounds admission, so capping on top of it would silently drop new posts.
    """
    config = _config(tmp_path, unknown_date_limit_per_source=1)
    articles = [
        _article(index, discovered=_iso(NOW - timedelta(minutes=index))) for index in range(1, 5)
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        _store_article(session, run, canonical_url="https://alpha.example/already-ingested")
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert outcome.candidate_count == 4
    assert SKIP_UNKNOWN_DATE_LIMIT not in outcome.skipped


def test_an_article_discovered_during_the_previous_run_is_not_re_admitted(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """`R` is the previous run's `completed_at`, and this is why.

    A run's scan subprocess necessarily starts *after* the run does, so on the
    normal bootstrap -- a first BlogBrief run against a fresh BlogWatcher
    database -- every article is discovered mid-run. Measuring against
    `started_at` would make all of them "discovered since the last successful
    run" and re-admit on run 2 the entire backlog the backfill window had just
    rejected. Discovery reads BlogWatcher only after the scan exits, so those
    articles were offered to that run's own pass; `completed_at` says so.
    """
    config = _config(tmp_path)
    articles = [
        _article(
            1,
            published=_iso(NOW - timedelta(days=900)),
            # Between the previous run's start and its completion: exactly the
            # window the `started_at` boundary got wrong.
            discovered=_iso(LAST_SUCCESS_COMPLETED_AT - timedelta(minutes=3)),
        ),
        _article(2, discovered=_iso(LAST_SUCCESS_COMPLETED_AT - timedelta(minutes=3))),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        _store_article(session, run, canonical_url="https://alpha.example/already-ingested")
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert outcome.candidate_count == 0
    assert outcome.skipped == {SKIP_NOT_RECENT: 2}


def test_an_article_discovered_between_runs_is_admitted(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """The other side of the same boundary: a `blogwatcher scan` run by hand
    *between* BlogBrief runs lands articles after the previous `completed_at`,
    no successful run has ever seen them, and they are admitted however old
    they are.
    """
    config = _config(tmp_path)
    discovered = _iso(LAST_SUCCESS_COMPLETED_AT + timedelta(minutes=1))
    articles = [
        _article(1, published=_iso(NOW - timedelta(days=900)), discovered=discovered),
        _article(2, discovered=discovered),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        _store_article(session, run, canonical_url="https://alpha.example/already-ingested")
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert sorted(_canonical_urls(outcome)) == [
        "https://alpha.example/post-1",
        "https://alpha.example/post-2",
    ]
    assert outcome.skipped == {}


def test_the_incremental_boundary_is_the_latest_succeeded_run(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """`R` comes from the most recent *succeeded* run that started before this
    one -- not the oldest, not a failed one, and never the current row.
    """
    config = _config(tmp_path)
    articles = [_article(1, discovered=_iso(NOW - timedelta(hours=3)))]

    with session_factory() as session:
        upsert_sources(session, config)
        for completed_at in (NOW - timedelta(days=10), NOW - timedelta(hours=6)):
            earlier = start_run(
                session, config_hash="earlier", now=completed_at - timedelta(minutes=5)
            )
            finalize_run(session, earlier, status=constants.RUN_STATUS_SUCCEEDED, now=completed_at)
        # A *failed* run that finished more recently than the article was
        # discovered must not move the boundary -- it processed nothing.
        failed = start_run(session, config_hash="failed", now=NOW - timedelta(hours=1))
        finalize_run(
            session, failed, status=constants.RUN_STATUS_FAILED, now=NOW - timedelta(minutes=55)
        )

        run = start_run(session, config_hash="current", now=NOW)
        # Finalized before discovery is asked, which is the case the
        # `exclude_run_id` argument exists for: without it the boundary would
        # jump to `NOW` and reject everything.
        finalize_run(session, run, status=constants.RUN_STATUS_SUCCEEDED)
        _store_article(session, run, canonical_url="https://alpha.example/already-ingested")
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    # R is 6 hours ago (the newest success), so a 3-hour-old discovery is new.
    assert outcome.first_successful_run is False
    assert _canonical_urls(outcome) == ["https://alpha.example/post-1"]


def test_later_run_skips_disabled_sources(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    config = _config(tmp_path)
    articles = [
        _article(1, blog="alpha", published=_iso(NOW - timedelta(days=1))),
        _article(2, blog="gamma", published=_iso(NOW - timedelta(days=1))),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert _canonical_urls(outcome) == ["https://alpha.example/post-1"]
    assert outcome.skipped[SKIP_SOURCE_DISABLED] == 1


# ---------------------------------------------------------------------------
# Later runs, newly-seen sources: the bounded backfill applies to them too
#
# Deliberate deviation from spec 11.4, which scopes the backfill window to the
# first successful run. A source added later would otherwise drag its whole
# feed history in on the next run.
# ---------------------------------------------------------------------------


def test_later_run_backfills_a_source_with_no_history(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """Alpha has history, beta has none, and the two rules are distinguishable
    by the reason they report: beta's old post is outside the *window*, while
    alpha's -- discovered only now -- is admitted by the established source's
    `discovered_at >= R` arm.
    """
    config = _config(tmp_path)
    articles = [
        _article(1, blog="alpha", published=_iso(NOW - timedelta(days=900))),
        _article(2, blog="beta", published=_iso(NOW - timedelta(days=900))),
        _article(3, blog="beta", published=_iso(NOW - timedelta(days=1))),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        _store_article(session, run, canonical_url="https://alpha.example/already-ingested")
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert outcome.first_successful_run is False
    assert outcome.new_source_ids == frozenset({"beta", "gamma"})
    assert sorted(_canonical_urls(outcome)) == [
        "https://alpha.example/post-1",
        "https://beta.example/posts/post-3",
    ]
    assert outcome.skipped[SKIP_OUTSIDE_BACKFILL_WINDOW] == 1


def test_later_run_applies_the_undated_rules_to_a_new_source(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """A new source also gets the null-date rules: "discovered during this
    run", then the per-source cap.
    """
    config = _config(tmp_path, unknown_date_limit_per_source=2)
    articles = [
        # Established source: undated but discovered since the last successful
        # run, so it is taken and the cap never applies to it.
        _article(1, blog="alpha", discovered=_iso(NOW - timedelta(minutes=2))),
        # New source: discovered before this scan started, so not "this run".
        _article(2, blog="beta", discovered=_iso(NOW - timedelta(days=900))),
        _article(3, blog="beta", discovered=_iso(NOW - timedelta(minutes=3))),
        _article(4, blog="beta", discovered=_iso(NOW - timedelta(minutes=2))),
        _article(5, blog="beta", discovered=_iso(NOW - timedelta(minutes=1))),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        _store_article(session, run, canonical_url="https://alpha.example/already-ingested")
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert sorted(_canonical_urls(outcome)) == [
        "https://alpha.example/post-1",
        "https://beta.example/posts/post-4",
        "https://beta.example/posts/post-5",
    ]
    assert outcome.skipped[SKIP_UNKNOWN_DATE_NOT_THIS_RUN] == 1
    assert outcome.skipped[SKIP_UNKNOWN_DATE_LIMIT] == 1


def test_later_run_still_skips_a_disabled_new_source(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """Gamma is both disabled and history-free; "later run" wins, so the
    `enabled` check applies and reports before the window.
    """
    config = _config(tmp_path)
    articles = [
        _article(1, blog="gamma", published=_iso(NOW - timedelta(days=1))),
        _article(2, blog="gamma", published=_iso(NOW - timedelta(days=900))),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        _store_article(session, run, canonical_url="https://alpha.example/already-ingested")
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert outcome.candidate_count == 0
    assert outcome.skipped == {SKIP_SOURCE_DISABLED: 2}


def test_a_first_run_reports_no_new_sources(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """On a first run every source is new by definition, so the set carries
    no information and the first-run path is untouched.
    """
    config = _config(tmp_path)

    with session_factory() as session:
        run = _prepare(session, config, previous_success=False)
        outcome = discover_candidates(
            session,
            [_article(1, published=_iso(NOW - timedelta(days=1)))],
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert outcome.first_successful_run is True
    assert outcome.new_source_ids == frozenset()
    assert outcome.candidate_count == 1


def test_a_source_stops_being_new_once_one_article_is_stored(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """A source is new when it has no row in `articles`, so a single stored
    article -- whatever its state -- switches it to the incremental rule.

    The article below is outside the backfill window but was discovered a
    minute ago, so the switch is visible: rejected while beta is new, admitted
    by the established rule's `discovered_at >= R` arm afterwards.
    """
    config = _config(tmp_path)
    articles = [_article(1, blog="beta", published=_iso(NOW - timedelta(days=900)))]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        before = discover_candidates(
            session, articles, config=config, run=run, now=NOW, scan_started_at=SCAN_STARTED_AT
        )
        _store_article(
            session,
            run,
            source_id="beta",
            canonical_url="https://beta.example/posts/already-ingested",
        )
        after = discover_candidates(
            session, articles, config=config, run=run, now=NOW, scan_started_at=SCAN_STARTED_AT
        )

    assert before.candidate_count == 0
    assert before.skipped[SKIP_OUTSIDE_BACKFILL_WINDOW] == 1
    assert _canonical_urls(after) == ["https://beta.example/posts/post-1"]


# ---------------------------------------------------------------------------
# Cross-cutting: already known, --force, --since, bad data
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("previous_success", [False, True])
def test_articles_already_in_blogbrief_are_skipped_unless_forced(
    session_factory: Callable[[], Session], tmp_path: Path, previous_success: bool
) -> None:
    """Spec 11.4/8.4: BlogBrief's own `articles.canonical_url` is the
    authority on what has already been seen.
    """
    config = _config(tmp_path)
    # Tracking parameters must not defeat the check (spec 10).
    articles = [_article(1, url="https://alpha.example/post-1?utm_source=rss")]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=previous_success)
        session.add(
            ArticleRow(
                source_id="alpha",
                title="Existing",
                original_url="https://alpha.example/post-1",
                canonical_url="https://alpha.example/post-1",
                discovered_at=datetime(2026, 7, 1),
                first_seen_run_id=run.id,
                status=constants.ARTICLE_STATE_SUMMARIZED,
                created_at=datetime(2026, 7, 1),
                updated_at=datetime(2026, 7, 1),
            )
        )
        session.flush()

        skipped = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )
        forced = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
            force=True,
        )

    assert skipped.candidate_count == 0
    assert skipped.skipped[SKIP_ALREADY_KNOWN] == 1
    assert _canonical_urls(forced) == ["https://alpha.example/post-1"]


@pytest.mark.parametrize(
    ("blogwatcher_url", "stored_canonical_url"),
    [
        # Spec 10 keeps non-root trailing slashes, so a 301 that drops one
        # moves the canonical URL away from what BlogWatcher reports. This is
        # the exact shape observed in production (steipete.me).
        ("https://alpha.example/posts/foo/", "https://alpha.example/posts/foo"),
        # ...and the reverse, a redirect that adds one.
        ("https://alpha.example/posts/foo", "https://alpha.example/posts/foo/"),
        # A redirect that drops a query parameter canonicalization retains.
        ("https://alpha.example/posts/foo?page=2", "https://alpha.example/posts/foo"),
    ],
)
def test_an_article_known_under_a_rewritten_canonical_url_is_not_re_ingested(
    session_factory: Callable[[], Session],
    tmp_path: Path,
    blogwatcher_url: str,
    stored_canonical_url: str,
) -> None:
    """Spec 10 lets a permanent redirect replace `articles.canonical_url`
    after ingestion. The stored `original_url` still matches what BlogWatcher
    reports, and discovery must recognize the article by it -- otherwise every
    redirecting source is re-ingested wholesale on the next run.
    """
    config = _config(tmp_path)
    articles = [_article(1, url=blogwatcher_url, published=_iso(NOW - timedelta(days=1)))]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        _store_article(
            session,
            run,
            canonical_url=stored_canonical_url,
            original_url=blogwatcher_url,
        )

        outcome = discover_candidates(
            session, articles, config=config, run=run, now=NOW, scan_started_at=SCAN_STARTED_AT
        )
        forced = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
            force=True,
        )

    assert outcome.candidate_count == 0
    assert outcome.skipped[SKIP_ALREADY_KNOWN] == 1
    # `--force` keeps its one documented meaning: re-admit known articles.
    assert forced.candidate_count == 1


def test_original_url_matching_ignores_tracking_parameters(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """The stored `original_url` is matched through the shared canonicalizer,
    not compared as a raw string.
    """
    config = _config(tmp_path)
    articles = [_article(1, url="https://ALPHA.example/posts/foo/?utm_source=rss#top")]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        _store_article(
            session,
            run,
            canonical_url="https://alpha.example/posts/foo",
            original_url="https://alpha.example/posts/foo/?gclid=abc",
        )
        outcome = discover_candidates(
            session, articles, config=config, run=run, now=NOW, scan_started_at=SCAN_STARTED_AT
        )

    assert outcome.candidate_count == 0
    assert outcome.skipped[SKIP_ALREADY_KNOWN] == 1


def test_an_uncanonicalizable_stored_original_url_is_ignored(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """A stored `original_url` that no longer canonicalizes -- a scheme
    dropped from `network.allowed_schemes`, a legacy row -- must not break
    loading the known-URL set. It could never have matched anyway.
    """
    config = _config(tmp_path)
    articles = [_article(1, url="https://alpha.example/posts/foo")]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        _store_article(
            session,
            run,
            canonical_url="https://alpha.example/legacy",
            original_url="ftp://alpha.example/legacy",
        )
        outcome = discover_candidates(
            session, articles, config=config, run=run, now=NOW, scan_started_at=SCAN_STARTED_AT
        )

    # The bad row was skipped, the good canonical URL still registered, and
    # the genuinely new article came through.
    assert _canonical_urls(outcome) == ["https://alpha.example/posts/foo"]


def test_since_restricts_by_publication_date_then_discovery_date(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """Spec 11.4: `--since` uses publication date when available and
    discovery date otherwise.
    """
    config = _config(tmp_path, unknown_date_limit_per_source=10)
    articles = [
        _article(1, published=_iso(NOW - timedelta(days=1))),
        _article(2, published=_iso(NOW - timedelta(days=5))),
        # Undated but discovered today.
        _article(3, discovered=_iso(NOW - timedelta(minutes=1))),
        # Undated, discovered long ago.
        _article(4, discovered=_iso(NOW - timedelta(days=5))),
    ]

    with session_factory() as session:
        # Established source, and a boundary old enough that the later-run
        # recency rule admits everything: `--since` is the only filter under
        # test here, and it is applied after the age rules.
        run = _prepare(
            session,
            config,
            previous_success=True,
            previous_success_completed_at=NOW - timedelta(days=10),
        )
        _store_article(session, run, canonical_url="https://alpha.example/already-ingested")
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
            since=date(2026, 7, 24),
        )

    assert sorted(_canonical_urls(outcome)) == [
        "https://alpha.example/post-1",
        "https://alpha.example/post-3",
    ]
    assert outcome.skipped[SKIP_BEFORE_SINCE] == 2


def test_uncanonicalizable_urls_are_skipped_not_fatal(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """Spec 15.2: a bad article URL is an item-level failure."""
    config = _config(tmp_path)
    articles = [
        _article(1, url="ftp://alpha.example/post-1"),
        _article(2, url="not-a-url"),
        _article(3, published=_iso(NOW - timedelta(days=1))),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert _canonical_urls(outcome) == ["https://alpha.example/post-3"]
    assert outcome.skipped[SKIP_UNCANONICALIZABLE_URL] == 2


def test_articles_from_an_unknown_blog_are_skipped(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """`articles.source_id` is a foreign key; a BlogWatcher blog BlogBrief
    has never configured cannot be attributed to one.
    """
    config = _config(tmp_path)
    articles = [_article(1, blog="delta", published=_iso(NOW - timedelta(days=1)))]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert outcome.candidate_count == 0
    assert outcome.skipped[SKIP_UNKNOWN_SOURCE] == 1


def test_duplicate_canonical_urls_within_one_batch_collapse(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    config = _config(tmp_path)
    published = _iso(NOW - timedelta(days=1))
    articles = [
        _article(1, url="https://alpha.example/post-1", published=published),
        _article(2, url="https://alpha.example/post-1?utm_medium=email", published=published),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert outcome.candidate_count == 1
    assert outcome.skipped[SKIP_DUPLICATE_IN_BATCH] == 1


def test_the_same_article_reported_by_two_sources_collapses_to_one_candidate(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """`articles.canonical_url` is unique, so a syndicated post -- one URL
    carried by two configured sources' feeds, a guest post, a company blog
    mirroring its engineering blog -- must yield a single candidate.

    The duplicate check is deliberately batch-wide rather than per-source: the
    key it protects is global. Attribution follows BlogWatcher's id order, which
    is stable across runs over the same data.
    """
    config = _config(tmp_path)
    published = _iso(NOW - timedelta(days=1))
    shared_url = "https://alpha.example/syndicated"
    articles = [
        _article(1, blog="alpha", url=shared_url, published=published),
        _article(2, blog="beta", url=f"{shared_url}?utm_source=beta", published=published),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        outcome = discover_candidates(
            session, articles, config=config, run=run, now=NOW, scan_started_at=SCAN_STARTED_AT
        )

    assert _canonical_urls(outcome) == [shared_url]
    assert outcome.candidates[0].source_id == "alpha"
    assert outcome.skipped[SKIP_DUPLICATE_IN_BATCH] == 1


def test_a_known_article_stays_known_when_a_different_source_reports_it(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """The already-known check is keyed on the URL, not on the pair of URL and
    source, so a second source picking up an article BlogBrief already holds
    does not re-ingest it under its own `source_id`.
    """
    config = _config(tmp_path)
    shared_url = "https://alpha.example/syndicated"

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        _store_article(session, run, canonical_url=shared_url, source_id="alpha")
        outcome = discover_candidates(
            session,
            [_article(2, blog="beta", url=shared_url, published=_iso(NOW - timedelta(days=1)))],
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert outcome.candidate_count == 0
    assert outcome.skipped[SKIP_ALREADY_KNOWN] == 1


def test_unparseable_timestamps_degrade_to_unknown(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """A garbage `published_date` makes the article undated, not invalid;
    a garbage `discovered_date` falls back to "now".
    """
    config = _config(tmp_path, unknown_date_limit_per_source=5)
    articles = [_article(1, published="whenever", discovered="also whenever")]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=False)
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert outcome.candidate_count == 1
    candidate = outcome.candidates[0]
    assert candidate.published_at is None
    assert candidate.discovered_at == NOW


def test_candidates_come_out_newest_first(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """Deterministic ordering: two runs over identical data must agree.

    The same-date group is the part that matters. Real feeds date several posts
    to the same day constantly, and a scraped source shares one timestamp across
    its whole batch, so a tie is the common case rather than the exotic one.
    The tie-break is the BlogWatcher id **ascending**, because BlogWatcher
    inserts a scan's articles in page/feed order and both feeds and index pages
    list newest-first -- the same rule `_apply_unknown_date_limit` uses, and the
    two must agree or the capped set comes out ordered differently from an
    uncapped one.
    """
    config = _config(tmp_path)
    same_day = _iso(NOW - timedelta(days=1))
    # Deliberately shuffled on input, and the tied ids are not contiguous.
    articles = [
        _article(5, published=same_day),
        _article(1, published=_iso(NOW - timedelta(days=3))),
        _article(6, published=same_day),
        _article(3, published=_iso(NOW - timedelta(days=2))),
        _article(2, published=same_day),
    ]

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        outcome = discover_candidates(
            session,
            articles,
            config=config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert _canonical_urls(outcome) == [
        # The day-old group, newest-first within itself: lowest id first.
        "https://alpha.example/post-2",
        "https://alpha.example/post-5",
        "https://alpha.example/post-6",
        "https://alpha.example/post-3",
        "https://alpha.example/post-1",
    ]


def test_the_ordering_tie_break_matches_the_undated_cap(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    """The final ordering and the per-source cap must rank a tied batch the same
    way, or capping would keep one set of articles and order it by another rule.

    Exercised on the shape that produced the original bug: a scraped source,
    every article undated, one shared `discovered_at` for the whole scan.
    """
    batch_discovered_at = _iso(NOW - timedelta(minutes=1))
    articles = [_article(index, discovered=batch_discovered_at) for index in (7, 3, 9, 1, 5)]

    with session_factory() as session:
        uncapped_config = _config(tmp_path, unknown_date_limit_per_source=10)
        run = _prepare(session, uncapped_config, previous_success=False)
        uncapped = discover_candidates(
            session,
            articles,
            config=uncapped_config,
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )
        capped = discover_candidates(
            session,
            articles,
            config=_config(tmp_path, unknown_date_limit_per_source=3),
            run=run,
            now=NOW,
            scan_started_at=SCAN_STARTED_AT,
        )

    assert _canonical_urls(uncapped) == [
        f"https://alpha.example/post-{index}" for index in (1, 3, 5, 7, 9)
    ]
    # The cap keeps a prefix of that same ordering -- the newest three.
    assert _canonical_urls(capped) == _canonical_urls(uncapped)[:3]


def test_no_articles_is_not_an_error(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    config = _config(tmp_path)

    with session_factory() as session:
        run = _prepare(session, config, previous_success=True)
        outcome = discover_candidates(
            session, [], config=config, run=run, now=NOW, scan_started_at=SCAN_STARTED_AT
        )

    assert outcome.candidate_count == 0
    assert outcome.considered == 0
    assert outcome.skipped == {}
