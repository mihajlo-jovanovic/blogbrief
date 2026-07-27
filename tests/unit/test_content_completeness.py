"""The feed-content completeness heuristic (spec 11.7).

Spec 11.7 requires the four clauses to be "deterministic code with unit tests",
so each clause is exercised both through its own predicate and through
`assess_completeness`, which must name the clause that rejected the body.
"""

from __future__ import annotations

import pytest

from blogbrief import constants
from blogbrief.content.completeness import (
    REASON_NAVIGATION,
    REASON_TITLE_ONLY,
    REASON_TOO_SHORT,
    REASON_TRUNCATED,
    CompletenessPolicy,
    assess_completeness,
    count_words,
    ends_with_truncation_marker,
    is_navigation_like,
    is_title_and_teaser,
    link_text_ratio,
)

SENTENCE = "Retrieval quality depends far more on chunk boundaries than on the embedding model. "


def prose(words: int) -> str:
    """A body of roughly `words` words, in paragraphs, ending in a full stop."""
    per = len(SENTENCE.split())
    text = SENTENCE * (words // per + 1)
    tokens = text.split()[:words]
    lines = [" ".join(tokens[i : i + 25]) for i in range(0, len(tokens), 25)]
    return "\n\n".join(lines).rstrip() + "."


# ---------------------------------------------------------------------------
# Clause 1: at least 250 words
# ---------------------------------------------------------------------------


def test_the_threshold_is_the_specified_250_words() -> None:
    assert CompletenessPolicy().minimum_words == 250
    assert constants.MINIMUM_FEED_CONTENT_WORDS == 250


def test_a_body_below_the_threshold_is_incomplete() -> None:
    verdict = assess_completeness(prose(249))
    assert verdict.complete is False
    assert verdict.reason == REASON_TOO_SHORT
    assert verdict.word_count == 249


def test_a_body_at_the_threshold_is_complete() -> None:
    verdict = assess_completeness(prose(250))
    assert verdict.complete is True
    assert verdict.reason is None


def test_an_absent_body_is_incomplete_rather_than_an_error() -> None:
    for body in (None, "", "   "):
        assert assess_completeness(body).complete is False


def test_the_threshold_is_configurable_through_the_policy() -> None:
    """Spec 11.7: the threshold "SHOULD" be changeable later; this is the seam."""
    lenient = CompletenessPolicy(minimum_words=50)
    assert assess_completeness(prose(60), policy=lenient).complete is True
    assert assess_completeness(prose(60)).complete is False


def test_word_counting_ignores_bare_punctuation() -> None:
    assert count_words("# ## --- | > * hello world") == 2


# ---------------------------------------------------------------------------
# Clause 2: no trailing truncation marker
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tail",
    [
        "…",
        "...",
        " Read more",
        " read more...",
        " Continue reading",
        " [Continue reading](https://blog.example.test/post)",
        " (Read the rest →)",
        " Keep reading",
        " Full story",
    ],
)
def test_a_trailing_truncation_marker_makes_a_long_body_incomplete(tail: str) -> None:
    verdict = assess_completeness(prose(400) + tail)
    assert verdict.complete is False
    assert verdict.reason == REASON_TRUNCATED


def test_an_ellipsis_in_the_middle_is_not_a_truncation() -> None:
    body = prose(200) + " ... and then the argument resumes. " + prose(200)
    assert ends_with_truncation_marker(body) is False
    assert assess_completeness(body).complete is True


def test_the_tail_window_is_bounded() -> None:
    """Only the last few characters are inspected, per the policy."""
    body = prose(400) + " read more " + ("x" * 200)
    assert ends_with_truncation_marker(body) is False


def test_an_ordinary_ending_is_not_a_truncation() -> None:
    assert ends_with_truncation_marker(prose(300)) is False
    assert ends_with_truncation_marker("...and that is the whole argument.") is False


# ---------------------------------------------------------------------------
# Clause 3: more than a title and a short teaser
# ---------------------------------------------------------------------------


def test_a_body_carried_by_its_own_title_is_incomplete() -> None:
    """A headline stack plus one sentence passes the word count but is a teaser."""
    title = prose(300)
    body = title + "\n\nOne short teaser sentence follows and then nothing."

    assert is_title_and_teaser(body, title=title) is True
    verdict = assess_completeness(body, title=title)
    assert verdict.complete is False
    assert verdict.reason == REASON_TITLE_ONLY


def test_a_real_body_survives_having_its_title_removed() -> None:
    title = "Chunking is the whole game"
    body = f"{title}\n\n{prose(400)}"
    assert is_title_and_teaser(body, title=title) is False
    assert assess_completeness(body, title=title).complete is True


def test_the_clause_is_skipped_when_no_title_is_known() -> None:
    assert is_title_and_teaser(prose(20), title=None) is False
    assert is_title_and_teaser(prose(20), title="") is False


# ---------------------------------------------------------------------------
# Clause 4: not primarily navigation or link lists
# ---------------------------------------------------------------------------


def test_a_link_heavy_html_body_is_navigation() -> None:
    links = "".join(
        f'<li><a href="/post/{i}">Post number {i} about distributed systems</a></li>'
        for i in range(1, 60)
    )
    html = f"<ul>{links}</ul><p>An index of recent writing.</p>"
    text = " ".join(f"Post number {i} about distributed systems" for i in range(1, 60))

    assert link_text_ratio(html) > 0.5
    verdict = assess_completeness(text, html=html, title=None)
    assert verdict.complete is False
    assert verdict.reason == REASON_NAVIGATION


def test_ordinary_prose_with_a_few_links_is_not_navigation() -> None:
    html = f"<p>{prose(400)}</p><p>See <a href='/x'>this post</a> for background.</p>"
    text = prose(400) + "\n\nSee this post for background."
    assert link_text_ratio(html) < 0.5
    assert assess_completeness(text, html=html).complete is True


def test_a_plain_text_body_of_short_lines_is_navigation() -> None:
    """Without markup, clause 4 falls back to line shape.

    The body has to clear the 250-word floor for clause 4 to be reached at all:
    a shorter index page is rejected by clause 1 first, so a body of a few dozen
    tiny lines would exercise nothing here. This is the realistic shape -- a long
    archive listing, which is exactly what a feedless index page looks like.
    """
    text = "\n".join(f"- Item {i} about distributed systems consistency" for i in range(1, 70))

    assert count_words(text) > CompletenessPolicy().minimum_words
    assert is_navigation_like(text) is True

    verdict = assess_completeness(text)
    assert verdict.complete is False
    assert verdict.reason == REASON_NAVIGATION


def test_a_short_body_of_few_lines_is_not_judged_by_line_shape() -> None:
    """Two paragraphs are not a menu, however short."""
    assert is_navigation_like("First line.\n\nSecond line.") is False


def test_link_text_ratio_of_markup_with_no_text_is_zero() -> None:
    assert link_text_ratio("<div><img src='x'></div>") == 0.0


# ---------------------------------------------------------------------------
# Clause ordering
# ---------------------------------------------------------------------------


def test_clauses_are_reported_in_specification_order() -> None:
    """A body failing several clauses names the first one spec 11.7 lists."""
    short_and_truncated = "Only a few words here. Read more"
    assert assess_completeness(short_and_truncated).reason == REASON_TOO_SHORT

    long_and_truncated = prose(400) + " Read more"
    assert assess_completeness(long_and_truncated).reason == REASON_TRUNCATED
