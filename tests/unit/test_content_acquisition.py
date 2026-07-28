"""Content acquisition: selection, state transitions, and persistence
(spec 9.2's article states, 11.6-11.10, 15.2-15.4).

Runs against a real migrated BlogBrief database under `tmp_path`, with HTTP
served by an `httpx.MockTransport` and every hostname resolved by an injected
fake. No network, no DNS.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.blogwatcher.repository import BlogWatcherArticle
from blogbrief.config import Config
from blogbrief.content.acquisition import (
    CLASSIFIED_ELIGIBLE_STATES,
    INTERIM_ELIGIBLE_STATES,
    AcquisitionResult,
    ArticleOutcome,
    acquire_content,
    map_discovered_feed_urls,
    select_articles,
)
from blogbrief.content.feeds import FeedLookup
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.repositories import upsert_sources
from blogbrief.ingestion.runs import effective_config_hash, start_run
from tests.conftest import content_fixture, make_config, make_fetcher

NOW = datetime(2026, 7, 26, 9, 0, tzinfo=UTC)

FEED_URL = "https://blog.example.test/feed.xml"
FULL_URL = "https://blog.example.test/chunking"
TEASER_URL = "https://blog.example.test/teaser"
OTHER_URL = "https://blog.example.test/no-feed-entry"

ARTICLE_HTML = content_fixture("article.html")
FEED_XML = content_fixture("feed_full.xml")


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


def default_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("feed.xml"):
        return httpx.Response(
            200, headers={"content-type": "application/rss+xml"}, content=FEED_XML
        )
    return httpx.Response(
        200, headers={"content-type": "text/html; charset=utf-8"}, content=ARTICLE_HTML
    )


@pytest.fixture
def config(tmp_path) -> Config:
    return make_config(
        tmp_path,
        sources=[
            {
                "id": "example",
                "name": "Example Engineering",
                "url": "https://blog.example.test/",
                "feed_url": FEED_URL,
            }
        ],
        processing={"fetch_concurrency": 2, "retry_count": 0, "retry_backoff_seconds": 0},
    )


@pytest.fixture
def seed(session_factory: Callable[[], Session], config: Config) -> Callable[..., dict[str, str]]:
    """Create the sources row, a run, and a set of articles; return their IDs."""

    def make(*articles: dict) -> dict[str, str]:
        ids: dict[str, str] = {}
        with session_factory() as session:
            upsert_sources(session, config)
            run = start_run(session, config_hash=effective_config_hash(config))
            for index, spec in enumerate(articles):
                url = spec["url"]
                row = ArticleRow(
                    source_id="example",
                    title=spec.get("title", f"Article {index}"),
                    original_url=url,
                    canonical_url=spec.get("canonical_url", url),
                    discovered_at=NOW.replace(tzinfo=None) - timedelta(minutes=index),
                    first_seen_run_id=run.id,
                    status=spec.get("status", constants.ARTICLE_STATE_DISCOVERED),
                    fetch_attempts=spec.get("fetch_attempts", 0),
                    last_error_code=spec.get("last_error_code"),
                    created_at=NOW.replace(tzinfo=None),
                    updated_at=NOW.replace(tzinfo=None),
                )
                session.add(row)
                session.flush()
                ids[url] = row.id
            session.commit()
        return ids

    return make


def run_acquisition(
    session_factory: Callable[[], Session],
    config: Config,
    *,
    handler: Callable[[httpx.Request], httpx.Response] = default_handler,
    article_ids: list[str] | None = None,
    eligible_states: tuple[str, ...] = INTERIM_ELIGIBLE_STATES,
    resolver: Callable[[str], list[str]] | None = None,
):
    with session_factory() as session, make_fetcher(handler, resolver=resolver) as fetcher:
        result = acquire_content(
            session,
            config=config,
            fetcher=fetcher,
            article_ids=article_ids,
            eligible_states=eligible_states,
            now=NOW,
        )
        session.commit()
        return result


def load(session_factory: Callable[[], Session], article_id: str) -> ArticleRow:
    with session_factory() as session:
        row = session.get(ArticleRow, article_id)
        assert row is not None
        return row


# ---------------------------------------------------------------------------
# Spec 11.6-11.7: feed match and the completeness short circuit
# ---------------------------------------------------------------------------


def test_a_feed_complete_article_reaches_fetched_without_a_webpage_fetch(
    session_factory, config, seed
) -> None:
    ids = seed({"url": FULL_URL, "title": "Chunking is the whole game"})
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return default_handler(request)

    result = run_acquisition(session_factory, config, handler=handler)

    assert requested == [FEED_URL]  # the feed, and nothing else
    assert result.fetched_ids == (ids[FULL_URL],)
    assert result.feed_complete_count == 1
    assert result.webpage_fetch_count == 0

    row = load(session_factory, ids[FULL_URL])
    assert row.status == constants.ARTICLE_STATE_FETCHED
    assert row.feed_content_complete is True
    assert row.feed_excerpt == "Why chunking dominates retrieval quality."
    assert row.feed_content is not None
    assert row.extracted_content is not None
    assert row.content_hash is not None and len(row.content_hash) == 64
    assert row.fetch_attempts == 0
    assert row.last_error_code is None


def test_an_incomplete_feed_entry_falls_through_to_a_webpage_fetch(
    session_factory, config, seed
) -> None:
    ids = seed({"url": TEASER_URL, "title": "A teaser only"})

    result = run_acquisition(session_factory, config)

    assert result.fetched_ids == (ids[TEASER_URL],)
    assert result.feed_complete_count == 0
    assert result.webpage_fetch_count == 1

    row = load(session_factory, ids[TEASER_URL])
    assert row.status == constants.ARTICLE_STATE_FETCHED
    assert row.feed_content_complete is False
    assert row.feed_excerpt is not None
    assert row.fetch_attempts == 1
    assert "Retrieval-augmented generation" in (row.extracted_content or "")


def test_an_article_the_feed_does_not_list_is_still_fetched(session_factory, config, seed) -> None:
    """Spec 15.2 lists "feed item not found" as item-level; it is not fatal."""
    ids = seed({"url": OTHER_URL})

    result = run_acquisition(session_factory, config)

    assert result.fetched_ids == (ids[OTHER_URL],)
    row = load(session_factory, ids[OTHER_URL])
    assert row.feed_content_complete is False
    assert row.feed_excerpt is None
    assert row.status == constants.ARTICLE_STATE_FETCHED


def test_a_failing_feed_fetch_does_not_stop_webpage_fetching(session_factory, config, seed) -> None:
    """Spec 11.6: "continue with webpage fetching for the source's candidates"."""
    ids = seed({"url": FULL_URL})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("feed.xml"):
            return httpx.Response(500)
        return default_handler(request)

    result = run_acquisition(session_factory, config, handler=handler)

    assert result.feed_failure_count == 1
    assert result.fetched_ids == (ids[FULL_URL],)
    assert result.webpage_fetch_count == 1

    row = load(session_factory, ids[FULL_URL])
    assert row.status == constants.ARTICLE_STATE_FETCHED
    # The feed could not be consulted, so completeness is unknown, not false.
    assert row.feed_content_complete is None


def test_the_feed_is_fetched_once_per_source_not_once_per_article(
    session_factory, config, seed
) -> None:
    """Spec 11.6 step 1."""
    seed({"url": FULL_URL}, {"url": TEASER_URL}, {"url": OTHER_URL})
    feed_requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal feed_requests
        if request.url.path.endswith("feed.xml"):
            feed_requests += 1
        return default_handler(request)

    run_acquisition(session_factory, config, handler=handler)
    assert feed_requests == 1


def test_blogwatcher_supplies_the_feed_url_when_yaml_does_not(session_factory, tmp_path) -> None:
    """Spec 11.6: "When the feed URL is absent from YAML, use the feed URL
    discovered and stored by BlogWatcher"."""
    config = make_config(
        tmp_path,
        sources=[{"id": "example", "name": "Example", "url": "https://blog.example.test/"}],
    )
    with session_factory() as session:
        upsert_sources(session, config)
        session.commit()

        discovered = map_discovered_feed_urls(
            session,
            [
                BlogWatcherArticle(
                    id=1,
                    blog_id=1,
                    blog_name="Example",
                    blog_url="https://blog.example.test/",
                    feed_url=FEED_URL,
                    scrape_selector=None,
                    user_agent=None,
                    title="t",
                    url=FULL_URL,
                    published_date=None,
                    discovered_date=None,
                    is_read=False,
                )
            ],
            allowed_schemes=config.network.allowed_schemes,
        )

    assert discovered == {"example": FEED_URL}


# ---------------------------------------------------------------------------
# Spec 9.2/15.2: state transitions and failure isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "expected_code"),
    [
        (404, constants.ERROR_FETCH_HTTP_STATUS),
        (403, constants.ERROR_FETCH_HTTP_STATUS),
        (503, constants.ERROR_FETCH_HTTP_TRANSIENT),
    ],
)
def test_a_failed_fetch_marks_only_that_article(
    session_factory, config, seed, status: int, expected_code: str
) -> None:
    ids = seed({"url": OTHER_URL}, {"url": TEASER_URL})

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == OTHER_URL:
            return httpx.Response(status)
        return default_handler(request)

    result = run_acquisition(session_factory, config, handler=handler)

    assert result.fetched_ids == (ids[TEASER_URL],)
    assert result.failed_ids == (ids[OTHER_URL],)
    assert result.error_counts == {expected_code: 1}

    failed = load(session_factory, ids[OTHER_URL])
    assert failed.status == constants.ARTICLE_STATE_FAILED
    assert failed.last_error_code == expected_code
    assert failed.last_error_message
    assert failed.fetch_attempts == 1
    assert failed.extracted_content is None

    assert load(session_factory, ids[TEASER_URL]).status == constants.ARTICLE_STATE_FETCHED


def test_a_thin_page_fails_with_content_extraction_empty(session_factory, config, seed) -> None:
    """Spec 11.10's named error code reaches `articles.last_error_code`."""
    ids = seed({"url": OTHER_URL})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("feed.xml"):
            return default_handler(request)
        return httpx.Response(
            200, headers={"content-type": "text/html"}, content=content_fixture("thin.html")
        )

    run_acquisition(session_factory, config, handler=handler)

    row = load(session_factory, ids[OTHER_URL])
    assert row.status == constants.ARTICLE_STATE_FAILED
    assert row.last_error_code == constants.ERROR_CONTENT_EXTRACTION_EMPTY


def test_a_private_network_target_fails_the_article_not_the_run(
    session_factory, config, seed
) -> None:
    ids = seed({"url": OTHER_URL}, {"url": TEASER_URL})

    def resolver(host: str) -> list[str]:
        return ["127.0.0.1"] if host == "blog.example.test" else ["93.184.216.34"]

    # Every URL in this test shares that host, so the feed is refused too.
    result = run_acquisition(session_factory, config, resolver=resolver)

    assert result.feed_failure_count == 1
    assert set(result.failed_ids) == {ids[OTHER_URL], ids[TEASER_URL]}
    assert result.error_counts == {constants.ERROR_FETCH_PRIVATE_NETWORK: 2}
    assert result.all_unprocessable is True
    assert result.looks_systemic is True  # nothing on the network worked


def test_total_failure_with_a_working_network_is_not_systemic() -> None:
    """The 2026-07-27 incident: a fetched feed and a fetched-but-unextractable
    page are both proof the network works, so the failures belong to the
    articles, not the run."""
    fetched_but_empty = ArticleOutcome(
        article_id="a1",
        source_id="s1",
        canonical_url="https://blog.example.test/comments",
        status=constants.ARTICLE_STATE_FETCH_PENDING,
        fetched_webpage=True,
        error_code=constants.ERROR_CONTENT_EXTRACTION_EMPTY,
    )
    connection_failed = ArticleOutcome(
        article_id="a2",
        source_id="s2",
        canonical_url="https://blog.example.test/tls-trouble",
        status=constants.ARTICLE_STATE_FETCH_PENDING,
        error_code=constants.ERROR_FETCH_CONNECTION_FAILED,
    )
    healthy_feed = FeedLookup(source_id="s1", feed_url="https://blog.example.test/feed.xml")

    with_feed = AcquisitionResult(
        outcomes=(fetched_but_empty, connection_failed), feeds=(healthy_feed,)
    )
    assert with_feed.all_unprocessable is True
    assert with_feed.looks_systemic is False

    # Even without a feed, the fetched-then-unextractable page alone is enough.
    without_feed = AcquisitionResult(outcomes=(fetched_but_empty, connection_failed))
    assert without_feed.all_unprocessable is True
    assert without_feed.looks_systemic is False

    # And with neither signal, the same failures are systemic.
    dark = AcquisitionResult(outcomes=(connection_failed,))
    assert dark.all_unprocessable is True
    assert dark.looks_systemic is True


def test_a_successful_refetch_clears_a_previous_error(session_factory, config, seed) -> None:
    ids = seed(
        {
            "url": TEASER_URL,
            "status": constants.ARTICLE_STATE_FAILED,
            "last_error_code": constants.ERROR_FETCH_TIMEOUT,
            "fetch_attempts": 2,
        }
    )

    run_acquisition(session_factory, config)

    row = load(session_factory, ids[TEASER_URL])
    assert row.status == constants.ARTICLE_STATE_FETCHED
    assert row.last_error_code is None
    assert row.last_error_message is None
    assert row.fetch_attempts == 3


def test_error_messages_are_redacted_before_storage(session_factory, config, seed) -> None:
    """Spec 16.3: token-like query values never reach the database or the logs."""
    secret_url = "https://blog.example.test/post?api_key=supersecrettoken"
    ids = seed({"url": secret_url})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("feed.xml"):
            return default_handler(request)
        return httpx.Response(404)

    run_acquisition(session_factory, config, handler=handler)

    row = load(session_factory, ids[secret_url])
    assert row.last_error_message is not None
    assert "supersecrettoken" not in row.last_error_message
    assert "REDACTED" in row.last_error_message


# ---------------------------------------------------------------------------
# Spec 10: permanent redirects replace the canonical URL
# ---------------------------------------------------------------------------


def test_a_permanent_redirect_replaces_the_canonical_url_only(
    session_factory, config, seed
) -> None:
    """Spec 10 moves `canonical_url`; `original_url` is immutable provenance.

    Candidate discovery matches an already-ingested article by its
    canonicalized `original_url` as well as by `canonical_url`, so rewriting
    it here would throw away the only key that still matches the URL
    BlogWatcher keeps reporting -- and the article would be re-ingested as a
    duplicate on the next run.
    """
    ids = seed({"url": OTHER_URL})
    moved_to = "https://blog.example.test/moved-here"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("feed.xml"):
            return default_handler(request)
        if str(request.url) == OTHER_URL:
            return httpx.Response(301, headers={"location": moved_to})
        return default_handler(request)

    run_acquisition(session_factory, config, handler=handler)

    row = load(session_factory, ids[OTHER_URL])
    assert row.canonical_url == moved_to
    assert row.original_url == OTHER_URL


def test_a_temporary_redirect_leaves_the_canonical_url_alone(session_factory, config, seed) -> None:
    ids = seed({"url": OTHER_URL})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("feed.xml"):
            return default_handler(request)
        if str(request.url) == OTHER_URL:
            return httpx.Response(302, headers={"location": "/elsewhere"})
        return default_handler(request)

    run_acquisition(session_factory, config, handler=handler)
    assert load(session_factory, ids[OTHER_URL]).canonical_url == OTHER_URL


def test_a_redirect_onto_another_articles_url_is_not_adopted(session_factory, config, seed) -> None:
    """`articles.canonical_url` is unique; a collapse must not abort the run."""
    ids = seed({"url": OTHER_URL}, {"url": TEASER_URL})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("feed.xml"):
            return default_handler(request)
        if str(request.url) == OTHER_URL:
            return httpx.Response(301, headers={"location": TEASER_URL})
        return default_handler(request)

    result = run_acquisition(session_factory, config, handler=handler)

    assert len(result.fetched_ids) == 2
    assert load(session_factory, ids[OTHER_URL]).canonical_url == OTHER_URL


# ---------------------------------------------------------------------------
# Spec 15.4: which articles are selected
# ---------------------------------------------------------------------------


def _statuses(rows: list[ArticleRow]) -> set[str]:
    return {row.canonical_url for row in rows}


def test_only_eligible_states_are_selected(session_factory, config, seed) -> None:
    seed(
        {"url": "https://blog.example.test/a", "status": constants.ARTICLE_STATE_DISCOVERED},
        {"url": "https://blog.example.test/b", "status": constants.ARTICLE_STATE_PREFILTERED},
        {"url": "https://blog.example.test/c", "status": constants.ARTICLE_STATE_FETCH_PENDING},
        {"url": "https://blog.example.test/d", "status": constants.ARTICLE_STATE_IRRELEVANT},
        {"url": "https://blog.example.test/e", "status": constants.ARTICLE_STATE_FETCHED},
        {"url": "https://blog.example.test/f", "status": constants.ARTICLE_STATE_SUMMARIZED},
        {"url": "https://blog.example.test/g", "status": constants.ARTICLE_STATE_REPORTED},
    )

    with session_factory() as session:
        rows, exhausted = select_articles(session, article_ids=None)

    assert _statuses(rows) == {
        "https://blog.example.test/a",
        "https://blog.example.test/b",
        "https://blog.example.test/c",
    }
    assert exhausted == 0


def test_the_post_classification_state_set_excludes_discovered(
    session_factory, config, seed
) -> None:
    """The seam M5 flips: `discovered` waits for the classify stage."""
    seed(
        {"url": "https://blog.example.test/a", "status": constants.ARTICLE_STATE_DISCOVERED},
        {"url": "https://blog.example.test/b", "status": constants.ARTICLE_STATE_FETCH_PENDING},
    )

    with session_factory() as session:
        rows, _ = select_articles(
            session, article_ids=None, eligible_states=CLASSIFIED_ELIGIBLE_STATES
        )

    assert _statuses(rows) == {"https://blog.example.test/b"}


@pytest.mark.parametrize(
    ("error_code", "selected"),
    [
        (constants.ERROR_FETCH_TIMEOUT, True),
        (constants.ERROR_FETCH_CONNECTION_FAILED, True),
        (constants.ERROR_FETCH_HTTP_TRANSIENT, True),
        (constants.ERROR_FETCH_HTTP_STATUS, False),
        (constants.ERROR_FETCH_PRIVATE_NETWORK, False),
        (constants.ERROR_FETCH_URL_REJECTED, False),
        (constants.ERROR_FETCH_DNS_FAILED, False),
        (constants.ERROR_CONTENT_EXTRACTION_EMPTY, False),
        (constants.ERROR_FETCH_UNSUPPORTED_CONTENT_TYPE, False),
        (None, False),
    ],
)
def test_only_retryable_failures_resume(
    session_factory, config, seed, error_code: str | None, selected: bool
) -> None:
    """Spec 15.4 x 15.3: the stored error code decides."""
    seed(
        {
            "url": OTHER_URL,
            "status": constants.ARTICLE_STATE_FAILED,
            "last_error_code": error_code,
        }
    )

    with session_factory() as session:
        rows, _ = select_articles(session, article_ids=None)

    assert bool(rows) is selected


def test_a_retryable_failure_stops_resuming_after_too_many_attempts(
    session_factory, config, seed
) -> None:
    """Spec 15.4 does not bound resumption; a ceiling keeps a dead URL from
    being retried on every daily run forever."""
    seed(
        {
            "url": OTHER_URL,
            "status": constants.ARTICLE_STATE_FAILED,
            "last_error_code": constants.ERROR_FETCH_TIMEOUT,
            "fetch_attempts": constants.MAX_FETCH_ATTEMPTS,
        }
    )

    with session_factory() as session:
        rows, exhausted = select_articles(session, article_ids=None)

    assert rows == []
    assert exhausted == 1


def test_naming_ids_still_picks_up_carry_over_work(session_factory, config, seed) -> None:
    """The ID list is a union with spec 15.4's carry-overs, not a filter on them."""
    ids = seed(
        {"url": "https://blog.example.test/new", "status": constants.ARTICLE_STATE_DISCOVERED},
        {
            "url": "https://blog.example.test/interrupted",
            "status": constants.ARTICLE_STATE_FETCH_PENDING,
        },
        {
            "url": "https://blog.example.test/timed-out",
            "status": constants.ARTICLE_STATE_FAILED,
            "last_error_code": constants.ERROR_FETCH_TIMEOUT,
        },
        {
            "url": "https://blog.example.test/not-selected",
            "status": constants.ARTICLE_STATE_DISCOVERED,
        },
    )

    with session_factory() as session:
        rows, _ = select_articles(session, article_ids=[ids["https://blog.example.test/new"]])

    assert _statuses(rows) == {
        "https://blog.example.test/new",
        "https://blog.example.test/interrupted",
        "https://blog.example.test/timed-out",
    }


def test_naming_an_ineligible_id_does_not_resurrect_it(session_factory, config, seed) -> None:
    ids = seed(
        {"url": OTHER_URL, "status": constants.ARTICLE_STATE_IRRELEVANT},
        {"url": TEASER_URL, "status": constants.ARTICLE_STATE_REPORTED},
    )

    with session_factory() as session:
        rows, _ = select_articles(session, article_ids=list(ids.values()))

    assert rows == []


def test_no_eligible_articles_is_a_no_op(session_factory, config, seed) -> None:
    seed({"url": OTHER_URL, "status": constants.ARTICLE_STATE_REPORTED})

    result = run_acquisition(session_factory, config)

    assert result.outcomes == ()
    assert result.all_unprocessable is False  # nothing was attempted


# ---------------------------------------------------------------------------
# Per-source overrides
# ---------------------------------------------------------------------------


def test_the_per_source_user_agent_is_used_for_article_requests(
    session_factory, tmp_path, seed
) -> None:
    """Spec 7.3's `user_agent` overrides `network.user_agent` (spec 7.2)."""
    config = make_config(
        tmp_path,
        sources=[
            {
                "id": "example",
                "name": "Example",
                "url": "https://blog.example.test/",
                "user_agent": "SourceUA/2",
            }
        ],
        network={"user_agent": "BlogBrief/global"},
    )
    with session_factory() as session:
        upsert_sources(session, config)
        session.commit()
    seed({"url": OTHER_URL})

    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["user-agent"])
        return default_handler(request)

    run_acquisition(session_factory, config, handler=handler)
    # Both the feed request and the article request carry the override.
    assert seen and set(seen) == {"SourceUA/2"}
