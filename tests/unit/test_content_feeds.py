"""Feed item lookup (spec 11.6).

Feeds come from `tests/fixtures/content/*.xml`; the one test that fetches uses
an `httpx.MockTransport`, so nothing here reaches the network.
"""

from __future__ import annotations

import httpx
import pytest

from blogbrief import constants
from blogbrief.content.feeds import (
    FeedEntry,
    fetch_feed,
    html_to_text,
    index_entries,
    parse_feed,
)
from blogbrief.errors import FeedParseError
from tests.conftest import content_fixture, make_fetcher

FULL = "https://blog.example.test/chunking"
TEASER = "https://blog.example.test/teaser"
FEED_URL = "https://blog.example.test/feed.xml"


@pytest.fixture
def full_feed() -> tuple[FeedEntry, ...]:
    return parse_feed(content_fixture("feed_full.xml"))


# ---------------------------------------------------------------------------
# Spec 11.6 step 2: parsing
# ---------------------------------------------------------------------------


def test_rss_entries_are_parsed_with_title_content_and_categories(
    full_feed: tuple[FeedEntry, ...],
) -> None:
    entry = index_entries(full_feed)[FULL]

    assert entry.title == "Chunking is the whole game"
    assert entry.categories == ("ai", "retrieval")
    assert entry.excerpt == "Why chunking dominates retrieval quality."
    assert entry.content_html is not None and "<p>" in entry.content_html
    assert entry.content_text is not None and "<p>" not in entry.content_text
    assert entry.body_text == entry.content_text


def test_an_entry_with_only_a_summary_falls_back_to_it(
    full_feed: tuple[FeedEntry, ...],
) -> None:
    entry = index_entries(full_feed)[TEASER]
    assert entry.content_text is None
    assert entry.body_text == entry.excerpt
    assert "opening two sentences" in (entry.body_text or "")


def test_atom_link_rel_alternate_is_used_when_there_is_no_plain_link() -> None:
    entries = parse_feed(content_fixture("feed_partial.xml"))
    assert [entry.canonical_url for entry in entries] == ["https://other.example.test/teaser"]


def test_entry_urls_go_through_the_shared_canonicalizer(
    full_feed: tuple[FeedEntry, ...],
) -> None:
    """Spec 10's tracking parameters are stripped, so the index key matches
    `articles.canonical_url` exactly."""
    keys = set(index_entries(full_feed))
    assert FULL in keys
    assert not any("utm_source" in key for key in keys)


def test_content_encoded_mirrored_into_summary_is_not_reported_as_an_excerpt() -> None:
    """A feedparser quirk: `content:encoded` also lands in `entry.summary`."""
    feed = b"""<?xml version="1.0"?>
    <rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
      <channel><item>
        <title>Mirrored</title><link>https://blog.example.test/m</link>
        <content:encoded><![CDATA[<p>The whole body.</p>]]></content:encoded>
      </item></channel></rss>"""
    entry = parse_feed(feed)[0]

    assert entry.content_text == "The whole body."
    assert entry.excerpt is None


def test_entries_without_a_usable_url_are_skipped() -> None:
    feed = b"""<?xml version="1.0"?><rss version="2.0"><channel>
      <item><title>No link</title></item>
      <item><title>Bad scheme</title><link>javascript:alert(1)</link></item>
      <item><title>Good</title><link>https://blog.example.test/good</link></item>
    </channel></rss>"""
    entries = parse_feed(feed)
    assert [entry.canonical_url for entry in entries] == ["https://blog.example.test/good"]


def test_a_payload_that_is_not_a_feed_raises() -> None:
    with pytest.raises(FeedParseError) as caught:
        parse_feed(content_fixture("feed_broken.xml"))
    assert caught.value.error_code == constants.ERROR_FEED_PARSE_FAILED


def test_a_repairable_feed_that_still_yields_entries_is_accepted() -> None:
    """feedparser sets `bozo` for markup it had to fix; entries still count."""
    # A raw `&` is invalid XML; feedparser repairs it, sets `bozo`, and still
    # produces the item.
    feed = (
        b'<rss version="2.0"><channel><item><title>Bad entity</title>'
        b"<link>https://blog.example.test/x</link>"
        b"<description>AT&T rocks</description></item></channel></rss>"
    )
    entries = parse_feed(feed)
    assert [entry.canonical_url for entry in entries] == ["https://blog.example.test/x"]


# ---------------------------------------------------------------------------
# Spec 11.6 step 3-4: the index
# ---------------------------------------------------------------------------


def test_the_index_is_keyed_by_canonical_url_and_matches(
    full_feed: tuple[FeedEntry, ...],
) -> None:
    from blogbrief.content.feeds import FeedLookup

    lookup = FeedLookup(source_id="example", feed_url=FEED_URL, entries=index_entries(full_feed))

    assert lookup.ok is True
    assert lookup.match(FULL) is not None
    assert lookup.match("https://blog.example.test/never-published") is None


def test_the_first_entry_wins_when_a_url_repeats() -> None:
    entries = (
        FeedEntry(canonical_url="https://a.test/x", original_url="https://a.test/x", title="new"),
        FeedEntry(canonical_url="https://a.test/x", original_url="https://a.test/x", title="old"),
    )
    assert index_entries(entries)["https://a.test/x"].title == "new"


# ---------------------------------------------------------------------------
# Spec 11.6 step 1: fetching, and its failure mode
# ---------------------------------------------------------------------------


def test_a_successful_feed_fetch_returns_an_index() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/rss+xml"},
            content=content_fixture("feed_full.xml"),
        )

    with make_fetcher(handler) as fetcher:
        lookup = fetch_feed(fetcher, FEED_URL, source_id="example")

    assert lookup.ok is True
    assert lookup.feed_url == FEED_URL
    assert set(lookup.entries) == {FULL, TEASER}


def test_a_failing_feed_fetch_is_a_source_level_warning_not_an_exception() -> None:
    """Spec 11.6: "log a source-level warning; continue with webpage fetching"."""
    with make_fetcher(lambda request: httpx.Response(503)) as fetcher:
        lookup = fetch_feed(fetcher, FEED_URL, source_id="example")

    assert lookup.ok is False
    assert lookup.error_code == constants.ERROR_FETCH_HTTP_TRANSIENT
    assert lookup.entries == {}
    assert lookup.match(FULL) is None


def test_an_unparseable_feed_is_also_a_source_level_warning() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/xml"}, content=content_fixture("feed_broken.xml")
        )

    with make_fetcher(handler) as fetcher:
        lookup = fetch_feed(fetcher, FEED_URL, source_id="example")

    assert lookup.ok is False
    assert lookup.error_code == constants.ERROR_FEED_PARSE_FAILED


def test_a_source_without_a_feed_url_yields_an_empty_lookup() -> None:
    def explode(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("no request should be made without a feed URL")

    with make_fetcher(explode) as fetcher:
        lookup = fetch_feed(fetcher, None, source_id="example")

    assert lookup.ok is True
    assert lookup.feed_url is None
    assert lookup.entries == {}


def test_the_per_source_user_agent_is_used_for_the_feed_request() -> None:
    """Spec 7.3's `user_agent` override applies to feed requests too."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["user-agent"])
        return httpx.Response(
            200,
            headers={"content-type": "application/rss+xml"},
            content=content_fixture("feed_full.xml"),
        )

    with make_fetcher(handler) as fetcher:
        fetch_feed(fetcher, FEED_URL, source_id="example", user_agent="SourceUA/1")

    assert seen == ["SourceUA/1"]


# ---------------------------------------------------------------------------
# Markup stripping
# ---------------------------------------------------------------------------


def test_feed_markup_is_stripped_before_storage() -> None:
    """Spec 17: fetched text is untrusted, and everything downstream is a prompt."""
    text = html_to_text("<p>First.</p><script>alert(1)</script><p>Second.</p>")
    assert text == "First.\nSecond."


def test_html_to_text_handles_absent_and_empty_input() -> None:
    assert html_to_text(None) is None
    assert html_to_text("") is None
    assert html_to_text("<p></p>") is None
