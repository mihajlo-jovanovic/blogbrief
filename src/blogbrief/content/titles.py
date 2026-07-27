"""The single shared article-title sanitizer.

Article titles are externally sourced strings that end up inside Markdown
constructs (a `###` heading, a `[link label]`) and inside LLM prompts, so they
must be one line and bounded. BlogWatcher supplies them, and what it supplies
depends on how it discovered the article:

- a feed source yields the entry's `<title>`, which is a title;
- a *scraped* source yields the visible text of the matched anchor, which on a
  modern listing page is a whole card -- badge, headline, and teaser
  concatenated with no delimiter.

The 2026-07-27 report showed the second case for real. The Anthropic
Engineering source is scraped (`scrape_selector: a[href^="/engineering/"]`) and
its card produced a 241-character "title":

    FeaturedHow we contain Claude across productsAs agents grow more capable,
    so does their potential blast radius. ...

BlogWatcher is a pinned external binary, so the repair belongs here. This
module deliberately does *not* try to recover the real headline from a card:
splitting on the invisible `productsAs` boundary means guessing at casing runs,
which fails differently on every site and would corrupt legitimate titles such
as "eBPF for iOS". What it does instead is make a bad title *harmless* --
single-line, control-character-free, and short enough to read as a heading --
and leave it visibly truncated so the pollution stays diagnosable.

Applied in two places, which is why it lives in its own pure module:

- `ingestion.persistence`, so new and refreshed `articles.title` rows are
  clean at rest;
- `report.render`, so the rows already stored before this existed still render
  acceptably without a data migration.
"""

from __future__ import annotations

import unicodedata

from blogbrief import constants

ELLIPSIS = "…"
"""Appended when a title is truncated, so the cut is visible in the report."""

# Trailing characters that read as debris once the tail is gone. Stripped
# before the ellipsis so a cut never renders as "cap it.…" or "the -…".
_TRAILING_DEBRIS = " \t .,;:!?-–—/|(["


def sanitize_title(title: str | None) -> str:
    """Return `title` as a bounded single line, safe to render and to prompt.

    Three steps, in order:

    1. Control and format characters (Unicode `Cc`/`Cf` -- newlines, tabs,
       zero-width joiners, a stray BOM) become spaces. Spaces rather than
       nothing: `"Part one\\nPart two"` must not fuse into `"onePart"`.
    2. Whitespace runs collapse to single spaces and the ends are trimmed.
    3. Anything longer than `constants.MAX_ARTICLE_TITLE_CHARS` is truncated on
       a word boundary and given a trailing ellipsis.

    A clean title is returned unchanged, which is what lets the golden report
    fixtures stay byte-for-byte identical. The result is never longer than the
    cap and never contains a newline.
    """
    collapsed = " ".join(_strip_control_characters(title or "").split())
    if len(collapsed) <= constants.MAX_ARTICLE_TITLE_CHARS:
        return collapsed
    return _truncate(collapsed, constants.MAX_ARTICLE_TITLE_CHARS)


def _strip_control_characters(text: str) -> str:
    return "".join(" " if unicodedata.category(char) in {"Cc", "Cf"} else char for char in text)


def _truncate(text: str, limit: int) -> str:
    """Cut `text` to at most `limit` characters, ellipsis included."""
    budget = limit - len(ELLIPSIS)
    head = text[:budget]

    # Prefer the last word boundary, but only when it leaves most of the
    # budget: a single 400-character token has no boundary worth honouring,
    # and cutting at an early one would throw away readable text.
    boundary = head.rfind(" ")
    if boundary > budget // 2:
        head = head[:boundary]

    return head.rstrip(_TRAILING_DEBRIS) + ELLIPSIS


__all__ = ["ELLIPSIS", "sanitize_title"]
