"""The feed-content completeness heuristic (spec 11.7).

Spec 11.7 gives four clauses and requires them to be "deterministic code with
unit tests". Each clause is implemented as its own predicate below, returns its
own reason code, and is unit-tested in isolation:

1. cleaned body contains at least 250 words -> `REASON_TOO_SHORT`
2. body does not end with a truncation marker -> `REASON_TRUNCATED`
3. body contains more than a title and short teaser -> `REASON_TITLE_ONLY`
4. body is not primarily navigation or link lists -> `REASON_NAVIGATION`

The answer decides whether an article can skip the webpage fetch entirely
(spec 11.8: "Articles with complete feed content MAY skip directly to
full-content scoring and summarization"), so it is deliberately conservative:
a false "complete" ships a truncated teaser to the summarizer, whereas a false
"incomplete" only costs one HTTP request.

`CompletenessPolicy` is the seam spec 11.7 asks for ("Configuration SHOULD
permit the minimum word threshold to be changed later, but it may be a constant
in the first implementation") -- a future `processing.minimum_feed_words` field
would build one of these instead of using the default.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from blogbrief import constants

REASON_TOO_SHORT = "too_short"
REASON_TRUNCATED = "truncated"
REASON_TITLE_ONLY = "title_only"
REASON_NAVIGATION = "navigation"

# Spec 11.7 names the first two and says "such as", so the list is open. The
# rest are the markers real partial-content feeds actually use.
#
# WordPress's "The post <title> appeared first on <blog>." footer is
# deliberately absent: it is appended to *full*-content feeds just as often as
# to truncated ones, so matching on it would misclassify complete articles.
TRUNCATION_MARKERS: tuple[str, ...] = (
    "…",  # a literal ellipsis character
    "...",
    "read more",
    "continue reading",
    "read the rest",
    "read the full",
    "keep reading",
    "full story",
    "view post",
)

# A word is any whitespace-delimited token containing at least one alphanumeric
# character. That drops bare Markdown punctuation (`#`, `*`, `>`, `|`, `---`)
# without needing to parse Markdown.
_WORD = re.compile(r"[^\W_]", re.UNICODE)

# Anchor text inside a rendered feed body, for clause 4's link-density check.
_ANCHOR = re.compile(r"<a\b[^>]*>(.*?)</a>", re.IGNORECASE | re.DOTALL)
_TAG = re.compile(r"<[^>]+>")

# Leading Markdown/list decoration stripped before a line is measured.
_LINE_DECORATION = re.compile(r"^\s*(?:[-*+•]|\d+[.)]|#{1,6}|>)\s*")

# Trailing decoration removed before clause 2 matches a marker. Deliberately
# excludes "." and "…": those *are* markers, so stripping them here would
# erase the first two cases spec 11.7 names.
_TRAILING_DECORATION = " \t\r\n*_)]}>\"'”›»,;:!?→"

# How much of the body's end is cleaned up before the (smaller) tail window is
# taken. Sized to hold a Markdown link target plus its label.
_PRE_WINDOW_CHARACTERS = 400


@dataclass(frozen=True)
class CompletenessPolicy:
    """Thresholds for the four clauses."""

    minimum_words: int = constants.MINIMUM_FEED_CONTENT_WORDS

    # Clause 2: only the tail of the body is inspected for a truncation
    # marker, so an "..." in the middle of a sentence is not a truncation.
    truncation_tail_characters: int = 40

    # Clause 4a: a body more than half of whose visible text sits inside <a>
    # tags is a link list, not an article.
    maximum_link_text_ratio: float = 0.5

    # Clause 4b (plain-text bodies, where 4a cannot be measured): a body whose
    # lines are overwhelmingly short is a menu or an index.
    maximum_short_line_ratio: float = 0.6
    short_line_words: int = 6
    minimum_lines_for_line_check: int = 5


DEFAULT_POLICY = CompletenessPolicy()


@dataclass(frozen=True)
class CompletenessVerdict:
    """Whether a feed body may stand in for the full article, and why not."""

    complete: bool
    word_count: int
    reason: str | None = None


def assess_completeness(
    text: str | None,
    *,
    html: str | None = None,
    title: str | None = None,
    policy: CompletenessPolicy = DEFAULT_POLICY,
) -> CompletenessVerdict:
    """Apply spec 11.7's four clauses to one feed body.

    Args:
        text: The cleaned (tag-free) body.
        html: The original markup, when the feed supplied HTML. Only clause 4's
            link-density check uses it; without it clause 4 falls back to line
            shape.
        title: The entry title, for clause 3.
        policy: Thresholds.
    """
    cleaned = (text or "").strip()
    words = count_words(cleaned)

    if words < policy.minimum_words:
        return CompletenessVerdict(complete=False, word_count=words, reason=REASON_TOO_SHORT)

    if ends_with_truncation_marker(cleaned, policy=policy):
        return CompletenessVerdict(complete=False, word_count=words, reason=REASON_TRUNCATED)

    if is_title_and_teaser(cleaned, title=title, policy=policy):
        return CompletenessVerdict(complete=False, word_count=words, reason=REASON_TITLE_ONLY)

    if is_navigation_like(cleaned, html=html, policy=policy):
        return CompletenessVerdict(complete=False, word_count=words, reason=REASON_NAVIGATION)

    return CompletenessVerdict(complete=True, word_count=words)


def count_words(text: str) -> int:
    """Clause 1's measure: tokens containing at least one alphanumeric char."""
    return sum(1 for token in text.split() if _WORD.search(token))


def ends_with_truncation_marker(text: str, *, policy: CompletenessPolicy = DEFAULT_POLICY) -> bool:
    """Clause 2: does the body trail off into "read more"?

    Markup and a trailing Markdown link target are removed *before* the tail
    window is taken, so `[Continue reading](https://example.test/very/long/url)`
    is judged on its label rather than on the URL that happens to follow it.
    Only the last `truncation_tail_characters` of what remains are inspected, so
    an ellipsis mid-sentence does not condemn an otherwise complete article.
    """
    # A generous pre-window: long enough to contain a link target and its
    # label, short enough that the regex work stays trivial on a 50k body.
    window = _TAG.sub(" ", text[-_PRE_WINDOW_CHARACTERS:].lower())
    # Drop a trailing Markdown link target so the label itself ends the tail.
    window = re.sub(r"\]\([^)]*\)\s*$", "]", window)
    tail = window[-policy.truncation_tail_characters :].rstrip(_TRAILING_DECORATION)
    if not tail:
        return False

    # Word markers may themselves be trailed by an ellipsis or a full stop
    # ("Read more…"), so they match against a further-stripped tail; the
    # ellipsis markers match against the tail that still carries them.
    word_tail = tail.rstrip(_TRAILING_DECORATION + ".…")

    for marker in TRUNCATION_MARKERS:
        haystack = tail if marker in ("…", "...") else word_tail
        if haystack.endswith(marker):
            return True
    return False


def is_title_and_teaser(
    text: str, *, title: str | None, policy: CompletenessPolicy = DEFAULT_POLICY
) -> bool:
    """Clause 3: is the body just the title plus a short teaser?

    Implemented as "the body still meets the word floor once the title is
    removed". Because clause 1 already enforced that floor on the whole body,
    this only fires when the title (or a repeated title/subtitle block) is
    itself carrying the word count -- which is exactly the shape it is meant to
    catch: a feed whose `content` is a long headline stack plus one sentence.
    """
    if not title:
        return False
    remainder = _remove_title(text, title)
    return count_words(remainder) < policy.minimum_words


def is_navigation_like(
    text: str, *, html: str | None = None, policy: CompletenessPolicy = DEFAULT_POLICY
) -> bool:
    """Clause 4: is the body primarily navigation or a list of links?"""
    if html:
        ratio = link_text_ratio(html)
        if ratio > policy.maximum_link_text_ratio:
            return True

    lines = [line for line in (raw.strip() for raw in text.splitlines()) if line]
    if len(lines) < policy.minimum_lines_for_line_check:
        return False

    short = sum(
        1
        for line in lines
        if count_words(_LINE_DECORATION.sub("", line)) <= policy.short_line_words
    )
    return short / len(lines) > policy.maximum_short_line_ratio


def link_text_ratio(html: str) -> float:
    """Fraction of visible text that sits inside `<a>` elements.

    Returns 0.0 for markup with no visible text at all, which cannot be
    "primarily" links.
    """
    anchor_text = "".join(_TAG.sub(" ", match) for match in _ANCHOR.findall(html))
    total_text = _TAG.sub(" ", html)

    anchor_words = count_words(anchor_text)
    total_words = count_words(total_text)
    if total_words == 0:
        return 0.0
    return anchor_words / total_words


def _remove_title(text: str, title: str) -> str:
    """Drop the first occurrence of `title` from `text`, ignoring case and
    Markdown heading decoration."""
    needle = title.strip()
    if not needle:
        return text
    lowered = text.lower()
    index = lowered.find(needle.lower())
    if index == -1:
        return text
    return text[:index] + text[index + len(needle) :]


__all__ = [
    "DEFAULT_POLICY",
    "REASON_NAVIGATION",
    "REASON_TITLE_ONLY",
    "REASON_TOO_SHORT",
    "REASON_TRUNCATED",
    "TRUNCATION_MARKERS",
    "CompletenessPolicy",
    "CompletenessVerdict",
    "assess_completeness",
    "count_words",
    "ends_with_truncation_marker",
    "is_navigation_like",
    "is_title_and_teaser",
    "link_text_ratio",
]
