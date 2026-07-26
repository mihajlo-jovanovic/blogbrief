"""Unit tests for `blogbrief.content.canonical_url` (spec section 10).

There is one test per bullet of spec 10's requirement list, plus tests for
the properties the spec states negatively ("preserve", "avoid aggressive
normalization") -- those are the easy ones to regress, because an
over-eager normalizer still passes every positive assertion.
"""

from __future__ import annotations

import pytest

from blogbrief.content.canonical_url import canonicalize_url, try_canonicalize_url
from blogbrief.errors import UrlCanonicalizationError


# Bullet 1: accept only configured schemes.
@pytest.mark.parametrize("url", ["https://example.com/a", "http://example.com/a"])
def test_accepts_configured_schemes(url: str) -> None:
    assert canonicalize_url(url, allowed_schemes=["https", "http"]) == url


@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/a",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "data:text/html,hi",
    ],
)
def test_rejects_schemes_outside_allowed_list(url: str) -> None:
    with pytest.raises(UrlCanonicalizationError):
        canonicalize_url(url, allowed_schemes=["https", "http"])


def test_rejects_scheme_removed_from_configured_list() -> None:
    """`allowed_schemes` really is consulted, not just assumed http/https."""
    with pytest.raises(UrlCanonicalizationError) as excinfo:
        canonicalize_url("http://example.com/a", allowed_schemes=["https"])

    assert "not in the configured allowed schemes" in str(excinfo.value)


def test_rejects_relative_url() -> None:
    with pytest.raises(UrlCanonicalizationError):
        canonicalize_url("/just/a/path")


# Bullet 2: lowercase scheme and hostname.
def test_lowercases_scheme_and_hostname() -> None:
    assert canonicalize_url("HTTPS://EXAMPLE.COM/Path") == "https://example.com/Path"


# Bullet 3: remove URL fragments.
def test_removes_fragment() -> None:
    assert canonicalize_url("https://example.com/a#section-2") == "https://example.com/a"


def test_removes_empty_fragment_marker() -> None:
    assert canonicalize_url("https://example.com/a#") == "https://example.com/a"


# Bullet 4: remove default ports.
@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://example.com:80/a", "http://example.com/a"),
        ("https://example.com:443/a", "https://example.com/a"),
    ],
)
def test_removes_default_ports(url: str, expected: str) -> None:
    assert canonicalize_url(url) == expected


def test_preserves_non_default_port() -> None:
    assert canonicalize_url("https://example.com:8443/a") == "https://example.com:8443/a"


# Bullet 5: normalize an empty path to "/".
def test_normalizes_empty_path_to_root() -> None:
    assert canonicalize_url("https://example.com") == "https://example.com/"


def test_normalizes_empty_path_to_root_with_query() -> None:
    assert canonicalize_url("https://example.com?a=1") == "https://example.com/?a=1"


# Bullet 6: remove known tracking parameters.
@pytest.mark.parametrize(
    "parameter",
    [
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "gclid",
        "fbclid",
    ],
)
def test_removes_each_known_tracking_parameter(parameter: str) -> None:
    url = f"https://example.com/post?{parameter}=whatever"

    assert canonicalize_url(url) == "https://example.com/post"


def test_removes_tracking_parameters_case_insensitively() -> None:
    assert canonicalize_url("https://example.com/post?UTM_Source=x") == "https://example.com/post"


# Bullet 7: sort remaining query parameters.
def test_sorts_remaining_query_parameters() -> None:
    assert (
        canonicalize_url("https://example.com/p?z=1&a=2&m=3") == "https://example.com/p?a=2&m=3&z=1"
    )


def test_sorts_repeated_keys_deterministically() -> None:
    assert (
        canonicalize_url("https://example.com/p?tag=z&tag=a") == "https://example.com/p?tag=a&tag=z"
    )


# Bullet 8: preserve query parameters not explicitly identified as tracking.
def test_preserves_non_tracking_query_parameters() -> None:
    url = "https://example.com/search?q=agents&page=2&utm_source=newsletter"

    assert canonicalize_url(url) == "https://example.com/search?page=2&q=agents"


def test_preserves_lookalike_parameter_not_on_the_tracking_list() -> None:
    """`utm_id` and `ref` are not in spec 10's closed list, so they stay."""
    url = "https://example.com/p?ref=hn&utm_id=99"

    assert canonicalize_url(url) == "https://example.com/p?ref=hn&utm_id=99"


def test_preserves_blank_valued_parameter() -> None:
    assert canonicalize_url("https://example.com/p?draft=") == "https://example.com/p?draft="


# Bullet 9: preserve path case.
def test_preserves_path_case() -> None:
    url = "https://example.com/Blog/My-Post-Title"

    assert canonicalize_url(url) == "https://example.com/Blog/My-Post-Title"


def test_preserves_query_value_case() -> None:
    assert canonicalize_url("https://example.com/p?q=AgEnTs") == "https://example.com/p?q=AgEnTs"


# Bullet 10: avoid aggressive trailing-slash normalization for non-root paths.
def test_keeps_trailing_slash_on_non_root_path() -> None:
    assert canonicalize_url("https://example.com/posts/") == "https://example.com/posts/"


def test_keeps_absent_trailing_slash_on_non_root_path() -> None:
    assert canonicalize_url("https://example.com/posts") == "https://example.com/posts"


def test_trailing_slash_variants_are_not_collapsed_together() -> None:
    """The two forms address different resources on plenty of servers, so
    spec 10 explicitly refuses to unify them.
    """
    assert canonicalize_url("https://example.com/posts/") != canonicalize_url(
        "https://example.com/posts"
    )


def test_root_with_and_without_slash_are_unified() -> None:
    """The root is the one case the spec *does* normalize (bullet 5)."""
    assert canonicalize_url("https://example.com") == canonicalize_url("https://example.com/")


# Cross-cutting behavior relied on by source reconciliation (spec 8.4).
def test_idempotent() -> None:
    once = canonicalize_url("HTTPS://Example.com:443/Posts/?utm_source=x&b=2&a=1#frag")

    assert canonicalize_url(once) == once
    assert once == "https://example.com/Posts/?a=1&b=2"


def test_surrounding_whitespace_is_ignored() -> None:
    assert canonicalize_url("  https://example.com/a  ") == "https://example.com/a"


def test_try_canonicalize_url_returns_none_instead_of_raising() -> None:
    assert try_canonicalize_url("not a url") is None
    assert try_canonicalize_url("https://example.com") == "https://example.com/"
