"""Content extraction (spec 11.10).

Extraction runs against `tests/fixtures/content/*.html`; nothing here touches
the network.
"""

from __future__ import annotations

import pytest

from blogbrief import constants
from blogbrief.content import extractor
from blogbrief.content.extractor import (
    STRATEGY_BEAUTIFULSOUP,
    STRATEGY_FEED,
    STRATEGY_TRAFILATURA,
    ExtractionPolicy,
    content_hash,
    count_meaningful_words,
    extract_article,
    from_feed_content,
    normalize_content,
    truncate_to,
)
from blogbrief.errors import ExtractionEmptyError, ExtractionFailedError
from tests.conftest import content_fixture, make_config

ARTICLE_URL = "https://blog.example.test/chunking"


@pytest.fixture
def article_html() -> bytes:
    return content_fixture("article.html")


# ---------------------------------------------------------------------------
# Trafilatura, the primary mechanism
# ---------------------------------------------------------------------------


def test_trafilatura_extracts_the_body_as_markdown(article_html: bytes) -> None:
    result = extract_article(article_html, url=ARTICLE_URL)

    assert result.strategy == STRATEGY_TRAFILATURA
    assert result.word_count > 200
    assert result.text.startswith("# Chunking is the whole game")
    assert "Retrieval-augmented generation" in result.text


def test_extraction_drops_chrome_cookie_banners_and_comments(article_html: bytes) -> None:
    """Spec 11.10's first and third bullets."""
    text = extract_article(article_html, url=ARTICLE_URL).text

    assert "We use cookies" not in text
    assert "All rights reserved" not in text
    assert "Have you tried a graph index" not in text
    assert "Archive" not in text


def test_extraction_preserves_heading_and_paragraph_order(article_html: bytes) -> None:
    """Spec 11.10's second bullet."""
    text = extract_article(article_html, url=ARTICLE_URL).text

    assert text.index("Chunking is the whole game") < text.index("Evaluation is where")
    assert text.index("Evaluation is where") < text.index("What to measure")


# ---------------------------------------------------------------------------
# The Beautiful Soup fallback (spec 11.10: "one simple fallback")
# ---------------------------------------------------------------------------


def test_the_fallback_runs_when_trafilatura_declines(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extractor.trafilatura, "extract", lambda *a, **k: None)

    result = extract_article(content_fixture("fallback.html"), url=ARTICLE_URL)

    assert result.strategy == STRATEGY_BEAUTIFULSOUP
    assert "Fallback paragraph 1" in result.text
    assert "hidden comment" not in result.text  # class="comments" is dropped
    assert "Home" not in result.text  # <nav> is dropped


def test_the_fallback_also_runs_when_trafilatura_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A third-party parser blowing up is an item-level event, not a run failure."""

    def boom(*args: object, **kwargs: object) -> str:
        raise RuntimeError("lxml exploded")

    monkeypatch.setattr(extractor.trafilatura, "extract", boom)

    result = extract_article(content_fixture("fallback.html"), url=ARTICLE_URL)
    assert result.strategy == STRATEGY_BEAUTIFULSOUP


def test_the_fallback_does_not_run_when_trafilatura_succeeded(
    monkeypatch: pytest.MonkeyPatch, article_html: bytes
) -> None:
    def explode(*args: object, **kwargs: object) -> None:  # pragma: no cover
        raise AssertionError("the fallback must not run after a successful extraction")

    monkeypatch.setattr(extractor, "_extract_with_soup", explode)
    assert extract_article(article_html, url=ARTICLE_URL).strategy == STRATEGY_TRAFILATURA


def test_a_page_neither_mechanism_can_read_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extractor.trafilatura, "extract", lambda *a, **k: None)

    with pytest.raises(ExtractionFailedError) as caught:
        extract_article(b"<html><body></body></html>", url=ARTICLE_URL)
    assert caught.value.error_code == constants.ERROR_CONTENT_EXTRACTION_FAILED
    assert caught.value.retryable is False


# ---------------------------------------------------------------------------
# Spec 11.10: the 100-meaningful-word floor and its exemption
# ---------------------------------------------------------------------------


def test_a_thin_page_fails_with_content_extraction_empty() -> None:
    with pytest.raises(ExtractionEmptyError) as caught:
        extract_article(content_fixture("thin.html"), url=ARTICLE_URL)

    assert caught.value.error_code == "CONTENT_EXTRACTION_EMPTY"
    assert caught.value.retryable is False


def test_complete_feed_content_exempts_a_thin_page() -> None:
    """Spec 11.10: "...unless complete feed content is available"."""
    feed_body = "Complete feed body. " * 200

    result = extract_article(content_fixture("thin.html"), url=ARTICLE_URL, feed_fallback=feed_body)

    assert result.strategy == STRATEGY_FEED
    assert result.word_count > constants.MINIMUM_EXTRACTED_WORDS


def test_feed_content_also_rescues_a_page_that_extracts_to_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(extractor.trafilatura, "extract", lambda *a, **k: None)
    feed_body = "Complete feed body. " * 200

    result = extract_article(b"<html><body></body></html>", feed_fallback=feed_body)
    assert result.strategy == STRATEGY_FEED


def test_a_thin_feed_fallback_does_not_rescue_a_thin_page() -> None:
    with pytest.raises(ExtractionEmptyError):
        extract_article(content_fixture("thin.html"), feed_fallback="two words")


def test_the_floor_is_the_specified_100_words() -> None:
    assert ExtractionPolicy().minimum_words == 100
    assert constants.MINIMUM_EXTRACTED_WORDS == 100


def test_meaningful_words_exclude_bare_markdown_punctuation() -> None:
    assert count_meaningful_words("# ## | --- > * hello world 42") == 3
    assert count_meaningful_words("") == 0


# ---------------------------------------------------------------------------
# Spec 11.10: the character cap, applied after extraction
# ---------------------------------------------------------------------------


def test_the_character_cap_comes_from_configuration(tmp_path) -> None:
    config = make_config(tmp_path, llm={"maximum_article_characters": 1234})
    assert ExtractionPolicy.from_config(config).maximum_characters == 1234


def test_extraction_is_capped_at_maximum_article_characters(article_html: bytes) -> None:
    result = extract_article(
        article_html, url=ARTICLE_URL, policy=ExtractionPolicy(maximum_characters=500)
    )

    assert result.truncated is True
    assert len(result.text) <= 500


def test_a_body_under_the_cap_is_not_marked_truncated(article_html: bytes) -> None:
    result = extract_article(article_html, url=ARTICLE_URL)
    assert result.truncated is False


def test_truncation_prefers_a_whitespace_boundary() -> None:
    text = "alpha beta gamma delta epsilon zeta"
    cut, truncated = truncate_to(text, 20)
    assert truncated is True
    assert not cut.endswith("del")
    assert text.startswith(cut)


def test_truncation_is_a_no_op_below_the_limit() -> None:
    assert truncate_to("short", 100) == ("short", False)
    assert truncate_to("short", 0) == ("short", False)


# ---------------------------------------------------------------------------
# Spec 11.10: SHA-256 of normalized content
# ---------------------------------------------------------------------------


def test_the_hash_is_stable_across_extractions(article_html: bytes) -> None:
    first = extract_article(article_html, url=ARTICLE_URL)
    second = extract_article(article_html, url=ARTICLE_URL)
    assert first.content_hash == second.content_hash
    assert len(first.content_hash) == 64


def test_the_hash_is_of_the_content_actually_stored(article_html: bytes) -> None:
    """Truncation changes the hash, so a stored hash always reproduces."""
    full = extract_article(article_html, url=ARTICLE_URL)
    capped = extract_article(
        article_html, url=ARTICLE_URL, policy=ExtractionPolicy(maximum_characters=400)
    )

    assert capped.content_hash != full.content_hash
    assert capped.content_hash == content_hash(capped.text)


def test_normalization_makes_cosmetically_different_bodies_hash_alike() -> None:
    assert content_hash("a\r\nb  \n\n\n\nc") == content_hash("a\nb\n\nc")
    assert content_hash("  padded  ") == content_hash("padded")


def test_normalization_collapses_line_endings_and_blank_runs() -> None:
    assert normalize_content("a\r\n\r\n\r\n\r\nb") == "a\n\nb"
    assert normalize_content("trailing   \nspaces  ") == "trailing\nspaces"


def test_unicode_equivalent_bodies_hash_alike() -> None:
    """NFC normalization: composed and decomposed forms are the same text."""
    assert content_hash("café") == content_hash("café")


# ---------------------------------------------------------------------------
# Feed content packaged as an extraction result
# ---------------------------------------------------------------------------


def test_feed_content_is_normalized_capped_and_hashed() -> None:
    result = from_feed_content(
        "  Feed body.  \r\n\r\n\r\n More feed body.  ",
        policy=ExtractionPolicy(maximum_characters=1000),
    )

    assert result.strategy == STRATEGY_FEED
    # Leading indentation survives (it is meaningful in Markdown code blocks
    # and nested lists); trailing space, CRLF, and blank runs do not.
    assert result.text == "Feed body.\n\n More feed body."
    assert result.content_hash == content_hash(result.text)
    assert result.truncated is False
