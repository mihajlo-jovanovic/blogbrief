"""Guarded HTTP fetching (spec 11.9, 15.3, 17).

Spec 11.9's checklist, and where each item lives:

| Requirement | Here |
|---|---|
| configured user-agent | `FetchPolicy.user_agent`, per-source override on `fetch()` |
| configurable timeout | `processing.request_timeout_seconds` |
| limited redirects | followed manually, `constants.MAX_REDIRECTS` hops |
| bounded response size | streamed and capped at `processing.maximum_response_bytes` |
| retries + exponential backoff | `processing.retry_count` / `retry_backoff_seconds` |
| decompression | httpx transparently decodes gzip/deflate/br/zstd |
| content-type checks | `accepted_content_types` argument |

**Redirects are followed by hand, not by httpx.** `follow_redirects=True` would
let a public URL bounce to `http://169.254.169.254/` inside the transport,
where the guard never sees it. Following them here means `validate_url` runs
against *every* hop (spec 17: "Validate outbound URLs before fetching").

Everything raises `ContentError` subclasses, whose `retryable` flag encodes
spec 15.3 directly -- so this module never re-judges which failures are
transient, and neither does anything downstream.

The two injection seams (`transport` for httpx, `resolver` for name lookup)
exist so the whole module is exercisable with no network and no DNS.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from types import TracebackType

import httpx

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.content.urlguard import (
    Resolver,
    UrlPolicy,
    system_resolver,
    validate_url,
)
from blogbrief.errors import (
    ContentError,
    FetchConnectionError,
    FetchTimeoutError,
    HttpStatusError,
    ResponseTooLargeError,
    TooManyRedirectsError,
    UnsupportedContentTypeError,
)
from blogbrief.logging_config import get_logger, redact_secrets

_logger = get_logger("content.fetcher")

# Statuses that carry a `Location` we are willing to follow. 300 (Multiple
# Choices) and 304 (Not Modified) are excluded: neither means "the resource
# moved here".
_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 302, 303, 307, 308})

# Only these mean the resource *permanently* lives elsewhere, which is what
# spec 10 conditions canonical-URL replacement on.
_PERMANENT_REDIRECT_STATUSES: frozenset[int] = frozenset({301, 308})

_DEFAULT_ACCEPT = "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5"
_FEED_ACCEPT = "application/atom+xml,application/rss+xml,application/xml;q=0.9,*/*;q=0.5"

# Read in this many bytes at a time while enforcing the size cap. Small enough
# that an oversized response is abandoned promptly, large enough not to make
# the loop itself the bottleneck.
_CHUNK_BYTES = 64 * 1024


@dataclass(frozen=True)
class FetchPolicy:
    """Everything spec 11.9 makes configurable, resolved from spec 7.2."""

    user_agent: str = "BlogBrief/0.1"
    timeout_seconds: float = 30.0
    maximum_response_bytes: int = 5_000_000
    max_redirects: int = constants.MAX_REDIRECTS
    retry_count: int = 2
    retry_backoff_seconds: float = 2.0
    url_policy: UrlPolicy = field(default_factory=UrlPolicy)

    @classmethod
    def from_config(cls, config: Config) -> FetchPolicy:
        return cls(
            user_agent=config.network.user_agent,
            timeout_seconds=float(config.processing.request_timeout_seconds),
            maximum_response_bytes=config.processing.maximum_response_bytes,
            max_redirects=constants.MAX_REDIRECTS,
            retry_count=config.processing.retry_count,
            retry_backoff_seconds=float(config.processing.retry_backoff_seconds),
            url_policy=UrlPolicy.from_config(config),
        )

    @property
    def attempts(self) -> int:
        """Total tries: the first one plus `processing.retry_count` retries."""
        return max(1, self.retry_count + 1)


@dataclass(frozen=True)
class FetchResult:
    """One successful fetch. `content` is bytes on purpose.

    Trafilatura and feedparser both do their own charset detection and both do
    it better than a header-driven guess, so the undecoded payload is what gets
    handed to them; `text` exists for callers that genuinely want a string.
    """

    requested_url: str
    final_url: str
    status_code: int
    content_type: str | None
    content: bytes
    declared_encoding: str | None = None
    redirects: tuple[str, ...] = ()
    permanently_redirected: bool = False

    @property
    def text(self) -> str:
        return self.content.decode(self.declared_encoding or "utf-8", errors="replace")


class ArticleFetcher:
    """A guarded, retrying HTTP client shared across one run's fetches.

    Thread-safe in the way that matters here: `httpx.Client` supports
    concurrent requests, so `content.acquisition` can fan out over a thread
    pool bounded by `processing.fetch_concurrency`.
    """

    def __init__(
        self,
        *,
        policy: FetchPolicy | None = None,
        transport: httpx.BaseTransport | None = None,
        resolver: Resolver = system_resolver,
        sleep: Callable[[float], None] = time.sleep,
        client: httpx.Client | None = None,
    ) -> None:
        self._policy = policy or FetchPolicy()
        self._resolver = resolver
        self._sleep = sleep
        self._owns_client = client is None
        self._client = client or httpx.Client(
            transport=transport,
            timeout=httpx.Timeout(self._policy.timeout_seconds),
            follow_redirects=False,
            headers={"User-Agent": self._policy.user_agent},
        )

    @classmethod
    def from_config(
        cls,
        config: Config,
        *,
        transport: httpx.BaseTransport | None = None,
        resolver: Resolver = system_resolver,
        sleep: Callable[[float], None] = time.sleep,
    ) -> ArticleFetcher:
        return cls(
            policy=FetchPolicy.from_config(config),
            transport=transport,
            resolver=resolver,
            sleep=sleep,
        )

    @property
    def policy(self) -> FetchPolicy:
        return self._policy

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> ArticleFetcher:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    # -- public API ---------------------------------------------------------

    def fetch(
        self,
        url: str,
        *,
        user_agent: str | None = None,
        accepted_content_types: Iterable[str] = constants.HTML_CONTENT_TYPES,
        accept_header: str = _DEFAULT_ACCEPT,
    ) -> FetchResult:
        """Fetch `url`, retrying only spec 15.3's transient failures."""
        accepted = frozenset(accepted_content_types)
        attempts = self._policy.attempts
        for attempt in range(1, attempts + 1):
            try:
                return self._fetch_once(
                    url,
                    user_agent=user_agent,
                    accepted_content_types=accepted,
                    accept_header=accept_header,
                )
            except ContentError as exc:
                if not exc.retryable or attempt == attempts:
                    raise
                delay = self._backoff_delay(attempt)
                _logger.info(
                    "retrying %s after %s (attempt %d/%d, backoff %.1fs)",
                    redact_secrets(url),
                    exc.error_code,
                    attempt,
                    attempts,
                    delay,
                )
                self._sleep(delay)
        # Unreachable: the loop either returns or raises on its last attempt.
        raise AssertionError("fetch loop exited without a result")  # pragma: no cover

    def fetch_feed(self, url: str, *, user_agent: str | None = None) -> FetchResult:
        """Fetch a syndication feed (spec 11.6), with a feed content-type set."""
        return self.fetch(
            url,
            user_agent=user_agent,
            accepted_content_types=constants.FEED_CONTENT_TYPES,
            accept_header=_FEED_ACCEPT,
        )

    # -- internals ----------------------------------------------------------

    def _backoff_delay(self, attempt: int) -> float:
        """Exponential backoff from `processing.retry_backoff_seconds`."""
        return self._policy.retry_backoff_seconds * (2 ** (attempt - 1))

    def _fetch_once(
        self,
        url: str,
        *,
        user_agent: str | None,
        accepted_content_types: frozenset[str],
        accept_header: str,
    ) -> FetchResult:
        headers = {
            "User-Agent": user_agent or self._policy.user_agent,
            "Accept": accept_header,
            "Accept-Encoding": "gzip, deflate",
        }

        current = url
        redirects: list[str] = []
        permanent = True

        for _hop in range(self._policy.max_redirects + 1):
            # Every hop is validated, including the ones a server invented.
            validate_url(current, policy=self._policy.url_policy, resolver=self._resolver)

            try:
                with self._client.stream("GET", current, headers=headers) as response:
                    location = _redirect_target(response)
                    if location is not None:
                        redirects.append(current)
                        permanent = (
                            permanent and response.status_code in _PERMANENT_REDIRECT_STATUSES
                        )
                        current = location
                        continue

                    # Anything that is not a 2xx (and not a redirect we chose to
                    # follow) fails the article; `for_status` decides whether
                    # spec 15.3 lets us try again.
                    if not response.is_success:
                        raise HttpStatusError.for_status(response.status_code, current)

                    content_type = _media_type(response.headers.get("content-type"))
                    _check_content_type(content_type, accepted_content_types, current)
                    _check_declared_length(
                        response.headers.get("content-length"),
                        self._policy.maximum_response_bytes,
                        current,
                    )
                    body = self._read_bounded(response, current)

                    return FetchResult(
                        requested_url=url,
                        final_url=current,
                        status_code=response.status_code,
                        content_type=content_type,
                        content=body,
                        declared_encoding=response.charset_encoding,
                        redirects=tuple(redirects),
                        permanently_redirected=bool(redirects) and permanent,
                    )
            except httpx.TimeoutException as exc:
                raise FetchTimeoutError(
                    f"{redact_secrets(current)} timed out after "
                    f"{self._policy.timeout_seconds:g}s: {exc}"
                ) from exc
            except httpx.TransportError as exc:
                # Covers connection resets, protocol errors, and connect
                # failures -- spec 15.3's "connection reset" category.
                raise FetchConnectionError(
                    f"{redact_secrets(current)} could not be fetched: {type(exc).__name__}: {exc}"
                ) from exc

        raise TooManyRedirectsError(
            f"{redact_secrets(url)} exceeded {self._policy.max_redirects} redirects "
            f"(last hop {redact_secrets(current)})"
        )

    def _read_bounded(self, response: httpx.Response, url: str) -> bytes:
        """Stream the body, abandoning it the moment it exceeds the cap.

        The cap is applied to *decoded* bytes, which is what actually reaches
        memory and the extractor. A compressed bomb is therefore stopped at the
        same limit rather than at its wire size.
        """
        limit = self._policy.maximum_response_bytes
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_bytes(chunk_size=_CHUNK_BYTES):
            total += len(chunk)
            if total > limit:
                raise ResponseTooLargeError(
                    f"{redact_secrets(url)} exceeded the {limit}-byte response limit"
                )
            chunks.append(chunk)
        return b"".join(chunks)


def _redirect_target(response: httpx.Response) -> str | None:
    """Return the absolute URL a redirect points at, or `None`.

    A redirect status with no usable `Location` is not a redirect; it falls
    through to the status check and fails the article.
    """
    if response.status_code not in _REDIRECT_STATUSES:
        return None
    location = response.headers.get("location")
    if not location:
        return None
    try:
        return str(response.request.url.join(location))
    except (ValueError, httpx.InvalidURL):
        return None


def _media_type(header: str | None) -> str | None:
    """`text/html; charset=utf-8` -> `text/html`."""
    if not header:
        return None
    return header.split(";", 1)[0].strip().lower() or None


def _check_content_type(content_type: str | None, accepted: frozenset[str], url: str) -> None:
    """Spec 11.9: reject "clearly non-HTML content".

    A *missing* `Content-Type` is not "clearly" anything, so it is allowed
    through and left for the extractor to judge -- servers that omit the header
    are common and their pages are usually HTML.
    """
    if content_type is None or content_type in accepted:
        return
    raise UnsupportedContentTypeError(
        f"{redact_secrets(url)} returned content type {content_type!r}, which is not "
        f"one of {', '.join(sorted(accepted))}"
    )


def _check_declared_length(header: str | None, limit: int, url: str) -> None:
    """Refuse an oversized body before reading a byte of it, when advertised."""
    if not header:
        return
    try:
        declared = int(header)
    except ValueError:
        return
    if declared > limit:
        raise ResponseTooLargeError(
            f"{redact_secrets(url)} declared a {declared}-byte body, over the "
            f"{limit}-byte response limit"
        )
