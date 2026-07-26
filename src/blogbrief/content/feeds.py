"""Feed item lookup (spec 11.6).

Spec 11.6's five steps, in order:

1. fetch the feed once per run -- `fetch_feed`, called once per source;
2. parse entries -- `parse_feed`, via feedparser;
3. build an index by canonical entry URL -- `FeedLookup.entries`, keyed with
   the *shared* canonicalizer (spec 10) so the key space is identical to
   `articles.canonical_url`;
4. match candidate articles to feed entries -- `FeedLookup.match`;
5. store available excerpt and content -- the caller
   (`content.acquisition`) writes them to the article row.

A feed fetch failure is a **source-level warning**, never a run failure: the
returned `FeedLookup` carries the error and an empty index, and the source's
candidates fall through to webpage fetching.

Two feedparser behaviours worth knowing, both handled here:

- `content:encoded` is mirrored into `entry.summary` when the item has no
  `<description>`, so a naive read makes excerpt and content identical. The
  excerpt is dropped when it duplicates the body.
- `bozo` is set for any XML the parser had to repair, including feeds that
  still yield perfectly good entries. It is treated as an error only when no
  entries came out.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import feedparser
from bs4 import BeautifulSoup

from blogbrief import constants
from blogbrief.content.canonical_url import try_canonicalize_url
from blogbrief.content.fetcher import ArticleFetcher
from blogbrief.errors import ContentError, FeedParseError
from blogbrief.logging_config import get_logger, redact_secrets

_logger = get_logger("content.feeds")


@dataclass(frozen=True)
class FeedEntry:
    """One parsed feed item, reduced to what spec 11.6 step 5 stores."""

    canonical_url: str
    original_url: str
    title: str | None = None
    excerpt: str | None = None
    content_html: str | None = None
    content_text: str | None = None
    categories: tuple[str, ...] = ()

    @property
    def body_text(self) -> str | None:
        """The richest plain-text body the entry offers, if any."""
        return self.content_text or self.excerpt


@dataclass(frozen=True)
class FeedLookup:
    """One source's feed index, or the reason there isn't one."""

    source_id: str
    feed_url: str | None = None
    entries: Mapping[str, FeedEntry] = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None

    @property
    def ok(self) -> bool:
        return self.error_code is None

    def match(self, canonical_url: str) -> FeedEntry | None:
        """Spec 11.6 step 4: look a candidate up by canonical URL."""
        return self.entries.get(canonical_url)


def fetch_feed(
    fetcher: ArticleFetcher,
    feed_url: str | None,
    *,
    source_id: str,
    user_agent: str | None = None,
    allowed_schemes: Sequence[str] = constants.DEFAULT_ALLOWED_SCHEMES,
) -> FeedLookup:
    """Fetch and index one source's feed. Never raises (spec 11.6).

    A source with no known feed URL is not an error -- it simply has no index,
    and every one of its candidates goes to webpage fetching.
    """
    if not feed_url:
        _logger.info("source %s has no feed URL; candidates will be fetched directly", source_id)
        return FeedLookup(source_id=source_id)

    try:
        response = fetcher.fetch_feed(feed_url, user_agent=user_agent)
        entries = parse_feed(response.content, allowed_schemes=allowed_schemes)
    except ContentError as exc:
        _logger.warning(
            "feed fetch failed for source %s (%s): %s [%s]",
            source_id,
            redact_secrets(feed_url),
            exc.message,
            exc.error_code,
        )
        return FeedLookup(
            source_id=source_id,
            feed_url=feed_url,
            error_code=exc.error_code,
            error_message=exc.message,
        )

    index = index_entries(entries)
    _logger.info(
        "feed fetch succeeded for source %s (%s): %d entr%s indexed",
        source_id,
        redact_secrets(feed_url),
        len(index),
        "y" if len(index) == 1 else "ies",
    )
    return FeedLookup(source_id=source_id, feed_url=feed_url, entries=index)


def parse_feed(
    payload: bytes | str,
    *,
    allowed_schemes: Sequence[str] = constants.DEFAULT_ALLOWED_SCHEMES,
) -> tuple[FeedEntry, ...]:
    """Parse a feed body into entries (spec 11.6 step 2).

    Raises:
        FeedParseError: the payload yielded no entries at all.
    """
    parsed = feedparser.parse(payload)
    raw_entries = list(getattr(parsed, "entries", []) or [])

    if not raw_entries:
        reason = getattr(parsed, "bozo_exception", None)
        raise FeedParseError(f"feed produced no entries{f': {reason}' if reason else ''}")

    if getattr(parsed, "bozo", 0):
        # Entries came out anyway -- feedparser repaired the markup. Worth a
        # line, not worth losing the source over.
        _logger.debug(
            "feed was not well-formed but yielded %d entries: %s",
            len(raw_entries),
            getattr(parsed, "bozo_exception", "unknown"),
        )

    entries: list[FeedEntry] = []
    for raw in raw_entries:
        entry = _build_entry(raw, allowed_schemes=allowed_schemes)
        if entry is not None:
            entries.append(entry)
    return tuple(entries)


def index_entries(entries: Iterable[FeedEntry]) -> dict[str, FeedEntry]:
    """Spec 11.6 step 3. The first entry wins when a URL repeats, matching the
    convention that a feed lists newest first."""
    index: dict[str, FeedEntry] = {}
    for entry in entries:
        index.setdefault(entry.canonical_url, entry)
    return index


def html_to_text(html: str | None) -> str | None:
    """Strip markup from a feed body, preserving block boundaries.

    Feed bodies are attacker-controlled input (spec 17: "Treat all fetched
    article text as untrusted data"), and everything downstream of here is an
    LLM prompt, so the markup is discarded rather than passed along.
    """
    if not html:
        return None
    soup = BeautifulSoup(html, "html.parser")
    for element in soup.find_all(["script", "style", "noscript"]):
        element.decompose()
    text = soup.get_text("\n", strip=True)
    return text or None


def _build_entry(raw: object, *, allowed_schemes: Sequence[str]) -> FeedEntry | None:
    """Reduce one feedparser entry, or `None` when it has no usable URL."""
    link = _entry_link(raw)
    if not link:
        return None
    canonical = try_canonicalize_url(link, allowed_schemes=allowed_schemes)
    if canonical is None:
        _logger.debug("skipping feed entry with uncanonicalizable URL %r", link)
        return None

    content_html = _entry_content_html(raw)
    content_text = html_to_text(content_html)

    excerpt = html_to_text(_get_str(raw, "summary"))
    # feedparser mirrors `content:encoded` into `summary` when the item has no
    # `<description>`; an "excerpt" identical to the body is noise.
    if excerpt is not None and excerpt == content_text:
        excerpt = None

    return FeedEntry(
        canonical_url=canonical,
        original_url=link,
        title=_get_str(raw, "title"),
        excerpt=excerpt,
        content_html=content_html,
        content_text=content_text,
        categories=_entry_categories(raw),
    )


def _entry_link(raw: object) -> str | None:
    link = _get_str(raw, "link")
    if link:
        return link
    for candidate in _get_list(raw, "links"):
        if not isinstance(candidate, dict):
            continue
        if candidate.get("rel") in (None, "alternate"):
            href = _clean(candidate.get("href"))
            if href:
                return href
    return None


def _entry_content_html(raw: object) -> str | None:
    """The longest `content` value, which is the full body when there is one."""
    values = [
        str(item.get("value") or "") for item in _get_list(raw, "content") if isinstance(item, dict)
    ]
    values = [value for value in values if value.strip()]
    if not values:
        return None
    return max(values, key=len)


def _entry_categories(raw: object) -> tuple[str, ...]:
    """Feed categories, which spec 11.8 feeds to the preview classifier."""
    terms: list[str] = []
    for tag in _get_list(raw, "tags"):
        term = _clean(tag.get("term")) if isinstance(tag, dict) else None
        if term and term not in terms:
            terms.append(term)
    return tuple(terms)


def _get(raw: object, key: str) -> object:
    """Read a key from a feedparser entry, which behaves as dict and object."""
    getter = getattr(raw, "get", None)
    if callable(getter):
        return getter(key)
    return getattr(raw, key, None)


def _get_str(raw: object, key: str) -> str | None:
    return _clean(_get(raw, key))


def _get_list(raw: object, key: str) -> list[object]:
    value = _get(raw, key)
    return list(value) if isinstance(value, list | tuple) else []


def _clean(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


__all__ = [
    "FeedEntry",
    "FeedLookup",
    "fetch_feed",
    "html_to_text",
    "index_entries",
    "parse_feed",
]
