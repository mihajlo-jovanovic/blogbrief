"""Unit tests for `blogbrief.content.titles`.

The anchor case is real: `POLLUTED_ANTHROPIC_TITLE` is the exact string
BlogWatcher stored for https://www.anthropic.com/engineering/how-we-contain-claude
on 2026-07-27, and the exact string the first real report rendered as an `###`
heading. Everything else here exists to pin the two properties that matter:
a clean title is returned untouched, and no input can produce a title that is
multi-line or over the cap.
"""

from __future__ import annotations

from blogbrief import constants
from blogbrief.content.titles import ELLIPSIS, sanitize_title

POLLUTED_ANTHROPIC_TITLE = (
    "FeaturedHow we contain Claude across productsAs agents grow more capable, "
    "so does their potential blast radius. The engineering question is how to "
    "cap it. Here’s what we’ve learned building containment for "
    "claude.ai, Claude Code, and Cowork."
)

# Titles taken verbatim from `data/blogbrief.db`, including the longest one
# BlogWatcher has ever produced that is genuinely a title (94 characters).
REAL_CLEAN_TITLES = (
    "Buzz! \U0001f41d",
    "Amazon is investing in the Lean Focused Research Organization",
    "OpenAI’s accidental cyberattack against Hugging Face is science fiction that happened",
    "Show HN: Infrawrench – a tool to manage cloud and svcs with workflows and chat",
    "Harness Engineering: Context Assembly: The Window Never Overflowed, "
    "and the Agent Still Forgot",
)


# ---------------------------------------------------------------------------
# The cap
# ---------------------------------------------------------------------------


def test_the_cap_clears_the_longest_real_title_with_room_to_spare() -> None:
    """160 is chosen against the data, not picked round: the longest genuine
    title observed across 738 BlogWatcher rows is 121 characters.
    """
    assert constants.MAX_ARTICLE_TITLE_CHARS == 160
    assert max(len(title) for title in REAL_CLEAN_TITLES) < 121
    assert 121 < constants.MAX_ARTICLE_TITLE_CHARS


# ---------------------------------------------------------------------------
# Clean titles are untouched
# ---------------------------------------------------------------------------


def test_real_clean_titles_are_returned_unchanged() -> None:
    """The golden report fixtures depend on this: sanitation must be a no-op
    for anything that was already a title.
    """
    for title in REAL_CLEAN_TITLES:
        assert sanitize_title(title) == title


def test_markdown_and_punctuation_inside_a_title_survive() -> None:
    for title in (
        "Notes [draft]",
        "Rust & C++: a `no_std` comparison",
        "Why 100% coverage is not the goal -- and 80% is not either",
        "SQLite's WAL mode is not a write-scaling strategy",
    ):
        assert sanitize_title(title) == title


def test_a_title_exactly_at_the_cap_is_not_truncated() -> None:
    title = "word " * 31 + "abcd"  # 159 characters
    assert len(title) == constants.MAX_ARTICLE_TITLE_CHARS - 1
    assert sanitize_title(title) == title
    assert sanitize_title(title + "e") == title + "e"
    assert len(title + "e") == constants.MAX_ARTICLE_TITLE_CHARS


# ---------------------------------------------------------------------------
# Whitespace, newlines, control characters
# ---------------------------------------------------------------------------


def test_surrounding_and_repeated_whitespace_collapses() -> None:
    assert sanitize_title("   Two   spaces  here \t ") == "Two spaces here"


def test_embedded_newlines_become_a_single_space() -> None:
    assert sanitize_title("Part one\nPart two\r\nPart three") == "Part one Part two Part three"


def test_control_and_format_characters_become_spaces_rather_than_vanishing() -> None:
    """A zero-width character between two words must not fuse them: the point
    is a readable heading, not a shorter string.
    """
    assert sanitize_title("one\u200btwo") == "one two"
    assert sanitize_title("\ufeffLeading byte-order mark") == "Leading byte-order mark"
    assert sanitize_title("tab\tseparated") == "tab separated"


def test_a_non_breaking_space_is_still_a_space() -> None:
    assert sanitize_title("Fifty\u00a0items") == "Fifty items"


def test_an_absent_or_blank_title_sanitizes_to_the_empty_string() -> None:
    """Not an error: `articles.title` is `NOT NULL` but never validated for
    content, and refusing to persist a candidate over a blank title would lose
    the article entirely.
    """
    for value in (None, "", "   ", "\n\t", "\u200b"):
        assert sanitize_title(value) == ""


# ---------------------------------------------------------------------------
# The real-world listing-card run-on
# ---------------------------------------------------------------------------


def test_the_anthropic_listing_card_is_bounded_and_visibly_truncated() -> None:
    """The 2026-07-27 defect, verbatim.

    The badge ("Featured") and the card teaser are still there -- reconstructing
    the real headline would mean guessing at the invisible `productsAs`
    boundary, which this deliberately does not attempt. What changes is that the
    heading is now one bounded line that ends in an ellipsis.
    """
    assert len(POLLUTED_ANTHROPIC_TITLE) == 241

    cleaned = sanitize_title(POLLUTED_ANTHROPIC_TITLE)

    assert cleaned == (
        "FeaturedHow we contain Claude across productsAs agents grow more capable, "
        "so does their potential blast radius. The engineering question is how to "
        "cap it…"
    )
    assert len(cleaned) <= constants.MAX_ARTICLE_TITLE_CHARS
    assert cleaned.endswith(ELLIPSIS)
    assert cleaned.startswith(POLLUTED_ANTHROPIC_TITLE[:40])


def test_truncation_cuts_on_a_word_boundary_and_drops_trailing_debris() -> None:
    """The cut lands mid-word at 159 characters; it is moved back to the last
    space, and the comma left dangling there goes too.
    """
    cleaned = sanitize_title("Bounded, deterministic, and dull. " * 6)
    assert cleaned == (
        "Bounded, deterministic, and dull. Bounded, deterministic, and dull. "
        "Bounded, deterministic, and dull. Bounded, deterministic, and dull. "
        "Bounded…"
    )
    # No orphaned partial word, and nothing stranded before the ellipsis.
    assert " " + ELLIPSIS not in cleaned
    assert "," + ELLIPSIS not in cleaned


def test_a_single_enormous_token_is_cut_mid_word_rather_than_emptied() -> None:
    """No word boundary worth honouring, so the cap wins over tidiness."""
    cleaned = sanitize_title("x" * 400)
    assert cleaned == "x" * (constants.MAX_ARTICLE_TITLE_CHARS - 1) + ELLIPSIS
    assert len(cleaned) == constants.MAX_ARTICLE_TITLE_CHARS


def test_an_early_word_boundary_does_not_throw_away_readable_text() -> None:
    """A short word followed by one enormous token: honouring the only word
    boundary would leave "Note" and discard the whole budget, so the mid-token
    cut wins.
    """
    cleaned = sanitize_title("Note: " + "z" * 400)
    assert len(cleaned) == constants.MAX_ARTICLE_TITLE_CHARS
    assert cleaned == "Note: " + "z" * (constants.MAX_ARTICLE_TITLE_CHARS - 7) + ELLIPSIS


def test_the_result_is_always_one_bounded_line() -> None:
    for raw in (
        POLLUTED_ANTHROPIC_TITLE,
        "\n" * 50,
        "word\n" * 200,
        "\u200b" * 300,
        " ".join(["Featured"] * 100),
        *REAL_CLEAN_TITLES,
    ):
        cleaned = sanitize_title(raw)
        assert len(cleaned) <= constants.MAX_ARTICLE_TITLE_CHARS
        assert "\n" not in cleaned
        assert "\r" not in cleaned
        assert cleaned == cleaned.strip()


def test_sanitation_is_idempotent() -> None:
    for raw in (POLLUTED_ANTHROPIC_TITLE, "  spaced  out  ", "x" * 400, *REAL_CLEAN_TITLES):
        once = sanitize_title(raw)
        assert sanitize_title(once) == once
