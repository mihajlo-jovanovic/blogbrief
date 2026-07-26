"""Article content extraction (spec 11.10).

Trafilatura is the primary mechanism, as spec 11.10 requires. It is asked for
Markdown (`output_format="markdown"`, `include_formatting=True`), which is what
"lightweight Markdown suitable for LLM input" means here: headings and
paragraph order survive, comments are excluded, and site chrome is dropped by
Trafilatura's own boilerplate model.

Spec 11.10 permits "one simple fallback using Beautiful Soup to collect
`<article>` text or main-body paragraphs" when Trafilatura fails. That fallback
is implemented, runs exactly once, and never runs when Trafilatura succeeded.

Two rules the spec states explicitly and this module enforces:

- `llm.maximum_article_characters` is applied **after** extraction;
- the SHA-256 is of *normalized* content -- and, here, of the content actually
  stored, i.e. after truncation. Hashing the pre-truncation text would produce
  a `content_hash` that no stored value ever reproduces, which defeats the
  point of storing it.

Nothing in this module touches the network, the database, or the clock.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

import trafilatura
from bs4 import BeautifulSoup, Tag

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.errors import ExtractionEmptyError, ExtractionFailedError
from blogbrief.logging_config import get_logger

_logger = get_logger("content.extractor")

STRATEGY_TRAFILATURA = "trafilatura"
STRATEGY_BEAUTIFULSOUP = "beautifulsoup"
STRATEGY_FEED = "feed"

# Elements whose subtrees the fallback discards wholesale: chrome, scripts, and
# comment threads (spec 11.10: "remove navigation, cookie banners, and repeated
# site chrome"; "exclude comments when possible").
_FALLBACK_DROP_TAGS: tuple[str, ...] = (
    "script",
    "style",
    "noscript",
    "template",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "iframe",
    "svg",
)
_FALLBACK_DROP_HINTS = ("comment", "cookie", "consent", "sidebar", "share", "related")

# Blocks the fallback keeps, in document order.
_FALLBACK_KEEP_TAGS: tuple[str, ...] = (
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "p",
    "li",
    "blockquote",
    "pre",
)
_FALLBACK_HEADING_LEVEL = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

_WORD = re.compile(r"[^\W_]", re.UNICODE)
_TRAILING_SPACE = re.compile(r"[ \t]+$", re.MULTILINE)
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class ExtractionPolicy:
    """Extraction limits, resolved from spec 7.2's `llm` block."""

    maximum_characters: int = 50_000
    minimum_words: int = constants.MINIMUM_EXTRACTED_WORDS

    @classmethod
    def from_config(cls, config: Config) -> ExtractionPolicy:
        return cls(maximum_characters=config.llm.maximum_article_characters)


DEFAULT_POLICY = ExtractionPolicy()


@dataclass(frozen=True)
class ExtractedContent:
    """What gets written to `articles.extracted_content` / `content_hash`."""

    text: str
    word_count: int
    content_hash: str
    strategy: str
    truncated: bool = False


def extract_article(
    payload: bytes | str,
    *,
    url: str | None = None,
    policy: ExtractionPolicy = DEFAULT_POLICY,
    feed_fallback: str | None = None,
) -> ExtractedContent:
    """Extract one article body from fetched markup (spec 11.10).

    Args:
        payload: The raw response body. Bytes are preferred -- Trafilatura does
            its own charset detection and does it better than a header guess.
        url: The article URL, passed to Trafilatura for link resolution and
            used only in log messages otherwise.
        policy: Character cap and the meaningful-word floor.
        feed_fallback: Complete feed content for this article, when there is
            any. Spec 11.10 exempts such articles from the "fewer than 100
            meaningful words" failure, so this is used in place of a thin
            extraction rather than failing the item.

    Raises:
        ExtractionFailedError: neither Trafilatura nor the fallback produced
            anything at all.
        ExtractionEmptyError: extraction produced fewer than
            `policy.minimum_words` meaningful words and no complete feed
            content was available.
    """
    text = _extract_with_trafilatura(payload, url=url)
    strategy = STRATEGY_TRAFILATURA

    if not text:
        text = _extract_with_soup(payload)
        strategy = STRATEGY_BEAUTIFULSOUP

    if not text:
        if feed_fallback:
            _logger.info("extraction produced nothing for %s; using feed content", url or "?")
            return from_feed_content(feed_fallback, policy=policy)
        raise ExtractionFailedError(
            f"neither Trafilatura nor the Beautiful Soup fallback extracted content from "
            f"{url or 'the response'}"
        )

    # The floor is applied to what extraction *yielded*, before the character
    # cap. `llm.maximum_article_characters` is a prompt-budget knob, and
    # lowering it must not start failing articles that extracted perfectly well.
    normalized = normalize_content(text)
    yielded_words = count_meaningful_words(normalized)
    if yielded_words >= policy.minimum_words:
        return _finalize(normalized, strategy=strategy, policy=policy)

    # Spec 11.10's escape hatch: an article whose page extracts thin but whose
    # feed carried the whole thing is not a failure.
    if feed_fallback:
        feed_result = from_feed_content(feed_fallback, policy=policy)
        if feed_result.word_count >= yielded_words:
            _logger.info(
                "extraction yielded %d meaningful words for %s; using complete feed content "
                "instead (%d words)",
                yielded_words,
                url or "?",
                feed_result.word_count,
            )
            return feed_result

    raise ExtractionEmptyError(
        f"extraction yielded {yielded_words} meaningful words from {url or 'the response'}, "
        f"below the {policy.minimum_words}-word floor"
    )


def from_feed_content(text: str, *, policy: ExtractionPolicy = DEFAULT_POLICY) -> ExtractedContent:
    """Package already-complete feed content as an extraction result.

    Feed-complete articles skip the webpage fetch entirely (spec 11.8), so this
    is what fills `extracted_content` for them -- one column downstream stages
    can read regardless of where the body came from.
    """
    return _finalize(text, strategy=STRATEGY_FEED, policy=policy)


def normalize_content(text: str) -> str:
    """Canonical form of an extracted body, and the input to the hash.

    Normalization is what makes `content_hash` stable across runs: NFC so
    equivalent Unicode compares equal, `\\n` line endings, no trailing spaces,
    at most one blank line between blocks.
    """
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _TRAILING_SPACE.sub("", normalized)
    normalized = _EXCESS_BLANK_LINES.sub("\n\n", normalized)
    return normalized.strip()


def content_hash(text: str) -> str:
    """SHA-256 of normalized content (spec 11.10)."""
    return hashlib.sha256(normalize_content(text).encode("utf-8")).hexdigest()


def count_meaningful_words(text: str) -> int:
    """Words that carry meaning: tokens with at least one alphanumeric char.

    Bare Markdown punctuation (`#`, `>`, `*`, `---`, `|`) is therefore not
    counted, so a table of separators cannot pass spec 11.10's 100-word floor.
    """
    return sum(1 for token in text.split() if _WORD.search(token))


def truncate_to(text: str, limit: int) -> tuple[str, bool]:
    """Cut `text` to `limit` characters at a whitespace boundary when possible."""
    if limit <= 0 or len(text) <= limit:
        return text, False
    window = text[:limit]
    boundary = window.rfind("\n")
    if boundary < limit // 2:
        boundary = window.rfind(" ")
    if boundary > 0:
        window = window[:boundary]
    return window.rstrip(), True


def _finalize(text: str, *, strategy: str, policy: ExtractionPolicy) -> ExtractedContent:
    """Normalize, apply the character cap, then hash what will be stored."""
    normalized = normalize_content(text)
    capped, truncated = truncate_to(normalized, policy.maximum_characters)
    # Truncation can leave a dangling blank line; re-normalize so the hash is a
    # hash of exactly the stored string.
    capped = normalize_content(capped)
    return ExtractedContent(
        text=capped,
        word_count=count_meaningful_words(capped),
        content_hash=content_hash(capped),
        strategy=strategy,
        truncated=truncated,
    )


def _extract_with_trafilatura(payload: bytes | str, *, url: str | None) -> str | None:
    """Primary extraction. Returns `None` when Trafilatura declines the page.

    Trafilatura raises on some malformed input rather than returning `None`,
    and a single bad page must not fail the run (spec 15.2), so everything is
    caught and reported as "no content".
    """
    try:
        extracted = trafilatura.extract(
            payload,
            url=url,
            output_format="markdown",
            include_formatting=True,
            include_comments=False,
            include_tables=True,
            include_images=False,
            include_links=False,
        )
    except Exception as exc:  # noqa: BLE001 - third-party parser, item-level failure
        _logger.warning("Trafilatura failed on %s: %s: %s", url or "?", type(exc).__name__, exc)
        return None

    if not extracted or not extracted.strip():
        return None
    return extracted


def _extract_with_soup(payload: bytes | str) -> str | None:
    """Spec 11.10's single permitted fallback.

    Collects `<article>` (or `<main>`, or the densest container) text as
    Markdown-ish blocks, having first dropped chrome and comment threads.
    """
    try:
        soup = BeautifulSoup(payload, "html.parser")
    except Exception as exc:  # noqa: BLE001 - item-level failure, never fatal
        _logger.warning("Beautiful Soup fallback failed to parse: %s", exc)
        return None

    for tag_name in _FALLBACK_DROP_TAGS:
        for element in soup.find_all(tag_name):
            element.decompose()
    for element in soup.find_all(_has_chrome_hint):
        element.decompose()

    root = soup.find("article") or soup.find("main") or _densest_container(soup) or soup
    blocks: list[str] = []
    for element in root.find_all(_FALLBACK_KEEP_TAGS):
        block = element.get_text(" ", strip=True)
        if not block:
            continue
        level = _FALLBACK_HEADING_LEVEL.get(element.name)
        blocks.append(f"{'#' * level} {block}" if level else block)

    text = "\n\n".join(blocks).strip()
    return text or None


def _has_chrome_hint(element: Tag) -> bool:
    """True for elements whose id/class marks them as chrome or comments."""
    if not isinstance(element, Tag):
        return False
    tokens = [str(element.get("id") or "")]
    classes: object = element.get("class") or []
    if isinstance(classes, list | tuple):
        tokens.extend(str(value) for value in classes)
    else:
        tokens.append(str(classes))
    haystack = " ".join(tokens).lower()
    return any(hint in haystack for hint in _FALLBACK_DROP_HINTS)


def _densest_container(soup: BeautifulSoup) -> Tag | None:
    """The `<div>`/`<section>` holding the most paragraph text.

    A last resort for pages with neither `<article>` nor `<main>`: pick the
    container with the most `<p>` characters rather than taking the whole body
    (which would drag in whatever chrome the tag filters missed).
    """
    best: Tag | None = None
    best_length = 0
    for element in soup.find_all(["div", "section"]):
        length = sum(len(p.get_text(" ", strip=True)) for p in element.find_all("p"))
        if length > best_length:
            best, best_length = element, length
    return best


__all__ = [
    "DEFAULT_POLICY",
    "STRATEGY_BEAUTIFULSOUP",
    "STRATEGY_FEED",
    "STRATEGY_TRAFILATURA",
    "ExtractedContent",
    "ExtractionPolicy",
    "content_hash",
    "count_meaningful_words",
    "extract_article",
    "from_feed_content",
    "normalize_content",
    "truncate_to",
]
