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


def _prepare(session: Session, config: Config, *, previous_success: bool) -> Run:
    """Seed `sources`, optionally a succeeded run, and start the current one."""
    upsert_sources(session, config)
    if previous_success:
        earlier = start_run(session, config_hash="earlier")
        finalize_run(session, earlier, status=constants.RUN_STATUS_SUCCEEDED)
    return start_run(session, config_hash="current")


def _canonical_urls(outcome: DiscoveryOutcome) -> list[str]:
    return [candidate.canonical_url for candidate in outcome.candidates]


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


def test_later_run_takes_everything_unknown_regardless_of_age(
    session_factory: Callable[[], Session], tmp_path: Path
) -> None:
    config = _config(tmp_path)
    articles = [
        _article(1, published=_iso(NOW - timedelta(days=900))),
        _article(2, discovered=_iso(NOW - timedelta(days=900))),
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

    assert outcome.first_successful_run is False
    assert sorted(_canonical_urls(outcome)) == [
        "https://alpha.example/post-1",
        "https://alpha.example/post-2",
    ]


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
        run = _prepare(session, config, previous_success=True)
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
    """Deterministic ordering: two runs over identical data must agree."""
    config = _config(tmp_path)
    articles = [
        _article(1, published=_iso(NOW - timedelta(days=3))),
        _article(2, published=_iso(NOW - timedelta(days=1))),
        _article(3, published=_iso(NOW - timedelta(days=2))),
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
        "https://alpha.example/post-2",
        "https://alpha.example/post-3",
        "https://alpha.example/post-1",
    ]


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
