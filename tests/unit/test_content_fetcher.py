"""Guarded HTTP fetching (spec 11.9, 15.3).

Every request goes through an `httpx.MockTransport` and every hostname through
an injected resolver, so this module performs no network I/O and no DNS.
"""

from __future__ import annotations

import gzip

import httpx
import pytest

from blogbrief.content.fetcher import ArticleFetcher, FetchPolicy
from blogbrief.content.urlguard import UrlPolicy
from blogbrief.errors import (
    FetchConnectionError,
    FetchTimeoutError,
    HttpStatusError,
    PrivateNetworkRejectedError,
    ResponseTooLargeError,
    TooManyRedirectsError,
    TransientHttpStatusError,
    UnsupportedContentTypeError,
    UrlRejectedError,
)
from tests.conftest import PUBLIC_TEST_ADDRESS, fake_resolver, make_config, make_fetcher

HTML = b"<html><body><article><p>Body text.</p></article></body></html>"
ARTICLE = "https://blog.example.test/post"


def html_response(content: bytes = HTML, **kwargs: object) -> httpx.Response:
    headers = {"content-type": "text/html; charset=utf-8"}
    headers.update(kwargs.pop("headers", {}))  # type: ignore[arg-type]
    return httpx.Response(200, headers=headers, content=content, **kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Happy path and configuration plumbing
# ---------------------------------------------------------------------------


def test_a_successful_fetch_returns_the_body_and_media_type() -> None:
    with make_fetcher(lambda request: html_response()) as fetcher:
        result = fetcher.fetch(ARTICLE)

    assert result.status_code == 200
    assert result.content == HTML
    assert result.content_type == "text/html"
    assert result.final_url == ARTICLE
    assert result.redirects == ()
    assert result.permanently_redirected is False
    assert "Body text." in result.text


def test_the_configured_user_agent_is_sent_and_a_source_may_override_it() -> None:
    """Spec 11.9 wants the configured UA; spec 7.3 lets a source override it."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["user-agent"])
        return html_response()

    policy = FetchPolicy(user_agent="BlogBrief/test")
    with make_fetcher(handler, policy=policy) as fetcher:
        fetcher.fetch(ARTICLE)
        fetcher.fetch(ARTICLE, user_agent="SourceSpecific/9")

    assert seen == ["BlogBrief/test", "SourceSpecific/9"]


def test_the_policy_is_built_from_configuration(tmp_path) -> None:
    """Spec 7.2's `processing` and `network` blocks drive every limit."""
    config = make_config(
        tmp_path,
        processing={
            "request_timeout_seconds": 12,
            "maximum_response_bytes": 4096,
            "retry_count": 3,
            "retry_backoff_seconds": 5,
        },
        network={"user_agent": "BlogBrief/from-config", "allowed_schemes": ["https"]},
    )
    policy = FetchPolicy.from_config(config)

    assert policy.user_agent == "BlogBrief/from-config"
    assert policy.timeout_seconds == 12.0
    assert policy.maximum_response_bytes == 4096
    assert policy.retry_count == 3
    assert policy.attempts == 4
    assert policy.retry_backoff_seconds == 5.0
    assert policy.url_policy.allowed_schemes == ("https",)


def test_gzipped_responses_are_decompressed() -> None:
    """Spec 11.9: "decompression support"."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html", "content-encoding": "gzip"},
            content=gzip.compress(HTML),
        )

    with make_fetcher(handler) as fetcher:
        assert fetcher.fetch(ARTICLE).content == HTML


# ---------------------------------------------------------------------------
# Spec 11.9: the guard runs on every redirect hop
# ---------------------------------------------------------------------------


def test_redirects_are_followed_and_recorded() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "blog.example.test" and request.url.path == "/post":
            return httpx.Response(301, headers={"location": "/posts/2026/post"})
        if request.url.path == "/posts/2026/post":
            return httpx.Response(308, headers={"location": "https://new.example.test/post"})
        return html_response()

    with make_fetcher(handler) as fetcher:
        result = fetcher.fetch(ARTICLE)

    assert result.final_url == "https://new.example.test/post"
    assert len(result.redirects) == 2
    assert result.permanently_redirected is True


def test_a_temporary_redirect_is_followed_but_not_marked_permanent() -> None:
    """Spec 10 only replaces the canonical URL on a *permanent* resolution."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/post":
            return httpx.Response(302, headers={"location": "/temporary"})
        return html_response()

    with make_fetcher(handler) as fetcher:
        result = fetcher.fetch(ARTICLE)

    assert result.final_url == "https://blog.example.test/temporary"
    assert result.permanently_redirected is False


def test_a_redirect_into_a_private_address_is_rejected_mid_chain() -> None:
    """The SSRF check runs per hop, which is why redirects are followed by hand."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "blog.example.test":
            return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta"})
        return html_response()  # pragma: no cover - must never be reached

    with make_fetcher(handler) as fetcher, pytest.raises(PrivateNetworkRejectedError):
        fetcher.fetch(ARTICLE)


def test_a_redirect_into_a_disallowed_scheme_is_rejected_mid_chain() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(301, headers={"location": "file:///etc/passwd"})

    with make_fetcher(handler) as fetcher, pytest.raises(UrlRejectedError):
        fetcher.fetch(ARTICLE)


def test_a_redirect_loop_is_bounded() -> None:
    """Spec 11.9: "limited redirects"."""
    hops = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal hops
        hops += 1
        return httpx.Response(302, headers={"location": f"/hop/{hops}"})

    policy = FetchPolicy(max_redirects=3)
    with make_fetcher(handler, policy=policy) as fetcher, pytest.raises(TooManyRedirectsError):
        fetcher.fetch(ARTICLE)

    assert hops == 4  # the initial request plus three permitted hops


def test_a_redirect_status_without_a_location_is_a_plain_failure() -> None:
    with make_fetcher(lambda request: httpx.Response(302)) as fetcher:
        with pytest.raises(HttpStatusError) as caught:
            fetcher.fetch(ARTICLE)
    assert caught.value.status_code == 302
    assert caught.value.retryable is False


# ---------------------------------------------------------------------------
# Spec 11.9: bounded response size
# ---------------------------------------------------------------------------


def test_a_body_over_the_cap_is_rejected_while_streaming() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"x" * 5000)

    policy = FetchPolicy(maximum_response_bytes=1024)
    with make_fetcher(handler, policy=policy) as fetcher:
        with pytest.raises(ResponseTooLargeError, match="1024-byte"):
            fetcher.fetch(ARTICLE)


def test_an_advertised_oversized_body_is_refused_before_it_is_read() -> None:
    read = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal read
        read = True
        return httpx.Response(
            200,
            headers={"content-type": "text/html", "content-length": "999999"},
            content=b"x" * 10,
        )

    policy = FetchPolicy(maximum_response_bytes=1024)
    with make_fetcher(handler, policy=policy) as fetcher:
        with pytest.raises(ResponseTooLargeError, match="declared"):
            fetcher.fetch(ARTICLE)
    assert read is True


def test_a_body_exactly_at_the_cap_is_accepted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"x" * 1024)

    policy = FetchPolicy(maximum_response_bytes=1024)
    with make_fetcher(handler, policy=policy) as fetcher:
        assert len(fetcher.fetch(ARTICLE).content) == 1024


def test_a_compressed_bomb_is_capped_on_decoded_bytes() -> None:
    """The cap protects memory, so it applies after decompression."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html", "content-encoding": "gzip"},
            content=gzip.compress(b"x" * 200_000),
        )

    policy = FetchPolicy(maximum_response_bytes=4096)
    with make_fetcher(handler, policy=policy) as fetcher:
        with pytest.raises(ResponseTooLargeError):
            fetcher.fetch(ARTICLE)


# ---------------------------------------------------------------------------
# Spec 11.9: content-type checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "content_type",
    ["application/pdf", "image/png", "application/json", "video/mp4", "application/octet-stream"],
)
def test_clearly_non_html_responses_are_rejected(content_type: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": content_type}, content=b"...")

    with make_fetcher(handler) as fetcher:
        with pytest.raises(UnsupportedContentTypeError):
            fetcher.fetch(ARTICLE)


@pytest.mark.parametrize(
    "content_type",
    ["text/html", "text/html; charset=iso-8859-1", "TEXT/HTML", "application/xhtml+xml"],
)
def test_html_media_types_are_accepted_in_any_spelling(content_type: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": content_type}, content=HTML)

    with make_fetcher(handler) as fetcher:
        assert fetcher.fetch(ARTICLE).content == HTML


def test_a_missing_content_type_is_allowed_through() -> None:
    """ "Clearly non-HTML" cannot describe a response that declares nothing."""
    with make_fetcher(lambda request: httpx.Response(200, content=HTML)) as fetcher:
        result = fetcher.fetch(ARTICLE)
    assert result.content_type is None


def test_a_feed_fetch_accepts_xml_media_types() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "application/rss+xml"}, content=b"<rss/>"
        )

    with make_fetcher(handler) as fetcher:
        assert fetcher.fetch_feed("https://blog.example.test/feed.xml").content == b"<rss/>"

    # The same media type is not acceptable for an article.
    with make_fetcher(handler) as fetcher, pytest.raises(UnsupportedContentTypeError):
        fetcher.fetch(ARTICLE)


# ---------------------------------------------------------------------------
# Spec 15.3: the retry matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_retryable_statuses_are_retried_then_reported(status: int) -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status)

    policy = FetchPolicy(retry_count=2, retry_backoff_seconds=2.0)
    with make_fetcher(handler, policy=policy, sleeps=sleeps) as fetcher:
        with pytest.raises(TransientHttpStatusError) as caught:
            fetcher.fetch(ARTICLE)

    assert caught.value.status_code == status
    assert caught.value.retryable is True
    assert attempts == 3  # the first try plus `retry_count` retries
    assert sleeps == [2.0, 4.0]  # exponential backoff from the configured base


@pytest.mark.parametrize("status", [400, 401, 403, 404, 410, 451, 501])
def test_non_retryable_statuses_are_reported_on_the_first_attempt(status: int) -> None:
    """Spec 15.3: "Do not retry HTTP 400, 401, 403, 404, or 410 by default"."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status)

    policy = FetchPolicy(retry_count=2, retry_backoff_seconds=1.0)
    sleeps: list[float] = []
    with make_fetcher(handler, policy=policy, sleeps=sleeps) as fetcher:
        with pytest.raises(HttpStatusError) as caught:
            fetcher.fetch(ARTICLE)

    assert type(caught.value) is HttpStatusError
    assert caught.value.retryable is False
    assert attempts == 1
    assert sleeps == []


def test_a_transient_failure_that_clears_succeeds_on_a_later_attempt() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503)
        return html_response()

    policy = FetchPolicy(retry_count=2, retry_backoff_seconds=0.5)
    sleeps: list[float] = []
    with make_fetcher(handler, policy=policy, sleeps=sleeps) as fetcher:
        assert fetcher.fetch(ARTICLE).status_code == 200

    assert attempts == 3
    assert sleeps == [0.5, 1.0]


def test_timeouts_are_retried() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("too slow", request=request)

    policy = FetchPolicy(retry_count=1, retry_backoff_seconds=1.0)
    with make_fetcher(handler, policy=policy, sleeps=[]) as fetcher:
        with pytest.raises(FetchTimeoutError) as caught:
            fetcher.fetch(ARTICLE)

    assert caught.value.retryable is True
    assert attempts == 2


def test_connection_resets_are_retried() -> None:
    """Spec 15.3's "connection reset"."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadError("connection reset by peer", request=request)

    policy = FetchPolicy(retry_count=1, retry_backoff_seconds=0.0)
    with make_fetcher(handler, policy=policy, sleeps=[]) as fetcher:
        with pytest.raises(FetchConnectionError) as caught:
            fetcher.fetch(ARTICLE)

    assert caught.value.retryable is True
    assert attempts == 2


@pytest.mark.parametrize(
    "url",
    ["file:///etc/passwd", "http://127.0.0.1:8080/x", "http://10.0.0.1/x", "not a url"],
)
def test_guard_rejections_are_never_retried(url: str) -> None:
    """Spec 15.3: invalid URL and private-network rejection are terminal."""
    called = 0

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        nonlocal called
        called += 1
        return html_response()

    policy = FetchPolicy(retry_count=3, retry_backoff_seconds=1.0)
    sleeps: list[float] = []
    with make_fetcher(handler, policy=policy, sleeps=sleeps) as fetcher:
        with pytest.raises((UrlRejectedError, PrivateNetworkRejectedError)):
            fetcher.fetch(url)

    assert called == 0
    assert sleeps == []


def test_content_type_and_size_rejections_are_never_retried() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(200, headers={"content-type": "application/pdf"}, content=b"%PDF")

    policy = FetchPolicy(retry_count=3, retry_backoff_seconds=1.0)
    with make_fetcher(handler, policy=policy, sleeps=[]) as fetcher:
        with pytest.raises(UnsupportedContentTypeError):
            fetcher.fetch(ARTICLE)
    assert attempts == 1


def test_retry_count_zero_means_a_single_attempt() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503)

    with make_fetcher(handler, policy=FetchPolicy(retry_count=0)) as fetcher:
        with pytest.raises(TransientHttpStatusError):
            fetcher.fetch(ARTICLE)
    assert attempts == 1


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_an_injected_client_is_not_closed_by_the_fetcher() -> None:
    """The caller that supplied the client keeps owning its lifetime."""
    client = httpx.Client(transport=httpx.MockTransport(lambda request: html_response()))
    fetcher = ArticleFetcher(client=client, resolver=fake_resolver())
    fetcher.close()
    assert client.is_closed is False
    client.close()


def test_from_config_builds_a_usable_fetcher(tmp_path) -> None:
    config = make_config(tmp_path, network={"user_agent": "BlogBrief/cfg"})
    fetcher = ArticleFetcher.from_config(
        config,
        transport=httpx.MockTransport(lambda request: html_response()),
        resolver=fake_resolver({"blog.example.test": [PUBLIC_TEST_ADDRESS]}),
    )
    with fetcher:
        assert fetcher.fetch(ARTICLE).status_code == 200
    assert fetcher.policy.url_policy == UrlPolicy(allowed_schemes=("https", "http"))
