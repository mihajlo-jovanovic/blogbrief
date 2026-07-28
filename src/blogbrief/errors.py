"""Typed exception hierarchy for BlogBrief.

Every exception carries an `exit_code` attribute that maps to the CLI exit
codes defined in spec section 14.5, so the CLI entry point can translate
any caught `BlogBriefError` into the correct process exit code without
re-deriving the mapping in multiple places.

Provider error categories (spec section 13.3) are modeled now, even though
the LLM provider implementations land in a later milestone, so that
downstream code can rely on a stable set of typed errors from day one.
"""

from __future__ import annotations

from blogbrief import constants


class BlogBriefError(Exception):
    """Base class for all application-raised errors.

    Attributes:
        exit_code: The process exit code this error should map to (spec 14.5).
        error_code: A short machine-readable identifier for logs/DB storage.
    """

    exit_code: int = constants.EXIT_OTHER_FAILURE
    error_code: str = "UNCLASSIFIED_FAILURE"

    def __init__(self, message: str, *, error_code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if error_code is not None:
            self.error_code = error_code


class ConfigurationError(BlogBriefError):
    """Configuration or usage error (spec 14.5 exit code 2)."""

    exit_code = constants.EXIT_CONFIG_OR_USAGE_ERROR
    error_code = "CONFIGURATION_ERROR"


class ConfigValidationError(ConfigurationError):
    """Raised when configuration fails validation.

    Carries the full list of validation error messages so callers (e.g. the
    `validate` CLI command) can print every problem at once rather than
    failing on the first one, per spec section 7.4.
    """

    error_code = "CONFIG_VALIDATION_FAILED"

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        message = "; ".join(errors) if errors else "configuration is invalid"
        super().__init__(message, error_code=self.error_code)


class UrlCanonicalizationError(ConfigurationError):
    """A URL could not be canonicalized (spec section 10).

    Classified as a configuration error because the overwhelmingly common
    cause is a bad or disallowed-scheme URL in the YAML source list, which
    must fail before any external interaction (spec 7.4). Callers dealing
    with untrusted article URLs -- an item-level failure per spec 15.2 --
    catch this explicitly rather than letting it abort a run; see
    `content.canonical_url.try_canonicalize_url`.
    """

    error_code = "URL_CANONICALIZATION_FAILED"


class LockHeldError(BlogBriefError):
    """Another run already holds the exclusive process lock (exit code 3)."""

    exit_code = constants.EXIT_LOCK_HELD
    error_code = "LOCK_HELD"


class BlogWatcherError(BlogBriefError):
    """BlogWatcher integration failure (exit code 4)."""

    exit_code = constants.EXIT_BLOGWATCHER_FAILURE
    error_code = "BLOGWATCHER_ERROR"


class BlogWatcherSchemaError(BlogWatcherError):
    """The BlogWatcher SQLite database schema is incompatible."""

    error_code = "BLOGWATCHER_SCHEMA_INCOMPATIBLE"


class BlogWatcherProcessError(BlogWatcherError):
    """The BlogWatcher subprocess exited nonzero or timed out."""

    error_code = "BLOGWATCHER_PROCESS_FAILED"


class BlogWatcherSyncError(BlogWatcherError):
    """Source reconciliation failed part-way through (spec 8.5).

    `absent_sources` names the sources removed from BlogWatcher whose
    re-add did not succeed, which spec 8.5 requires `sync` to identify
    clearly. They are recoverable: the next `sync` sees them missing from
    BlogWatcher and plans them as plain additions.
    """

    error_code = "BLOGWATCHER_SYNC_FAILED"

    def __init__(self, message: str, *, absent_sources: list[str] | None = None) -> None:
        super().__init__(message)
        self.absent_sources = absent_sources or []


class DatabaseError(BlogBriefError):
    """Application database failure (exit code 5)."""

    exit_code = constants.EXIT_DATABASE_FAILURE
    error_code = "DATABASE_ERROR"


class MigrationError(DatabaseError):
    """Alembic migration failure."""

    error_code = "MIGRATION_FAILED"


# ---------------------------------------------------------------------------
# Content acquisition (spec 11.6-11.10). Every error below is an *item-level*
# failure (spec 15.2): it fails one article, never the run. They therefore all
# carry the generic exit code -- if one ever does reach the CLI it is because
# the caller chose to escalate it, not because a fetch went wrong.
#
# `retryable` encodes spec 15.3's list directly, so the fetch retry loop, the
# stored `articles.last_error_code`, and spec 15.4's resumption rule all read
# the same fact from one place.
# ---------------------------------------------------------------------------


class ContentError(BlogBriefError):
    """Base class for feed/fetch/extraction failures (spec 15.2)."""

    error_code = "CONTENT_ERROR"
    retryable: bool = False


class UrlRejectedError(ContentError):
    """The URL failed validation before any connection was attempted."""

    error_code = constants.ERROR_FETCH_URL_REJECTED


class PrivateNetworkRejectedError(ContentError):
    """The URL resolves to a loopback, link-local, or private address."""

    error_code = constants.ERROR_FETCH_PRIVATE_NETWORK


class DnsResolutionError(ContentError):
    """The hostname could not be resolved, so it could not be validated."""

    error_code = constants.ERROR_FETCH_DNS_FAILED


class FetchTimeoutError(ContentError):
    """The request exceeded `processing.request_timeout_seconds`."""

    error_code = constants.ERROR_FETCH_TIMEOUT
    retryable = True


class FetchConnectionError(ContentError):
    """A transport-level failure: reset connection, protocol error, DNS-free
    connect failure."""

    error_code = constants.ERROR_FETCH_CONNECTION_FAILED
    retryable = True


class HttpStatusError(ContentError):
    """A non-success HTTP status.

    Which subclass you get is decided by `for_status`, so retryability is
    derived from spec 15.3's list rather than re-judged at each call site.
    """

    error_code = constants.ERROR_FETCH_HTTP_STATUS

    def __init__(self, message: str, *, status_code: int, error_code: str | None = None) -> None:
        super().__init__(message, error_code=error_code)
        self.status_code = status_code

    @staticmethod
    def for_status(status_code: int, url: str) -> HttpStatusError:
        if status_code in constants.RETRYABLE_HTTP_STATUSES:
            return TransientHttpStatusError(
                f"{url} returned HTTP {status_code}", status_code=status_code
            )
        return HttpStatusError(f"{url} returned HTTP {status_code}", status_code=status_code)


class TransientHttpStatusError(HttpStatusError):
    """HTTP 429 or 500/502/503/504 -- spec 15.3's retryable statuses."""

    error_code = constants.ERROR_FETCH_HTTP_TRANSIENT
    retryable = True


class TooManyRedirectsError(ContentError):
    """The redirect chain exceeded `constants.MAX_REDIRECTS`."""

    error_code = constants.ERROR_FETCH_TOO_MANY_REDIRECTS


class ResponseTooLargeError(ContentError):
    """The response exceeded `processing.maximum_response_bytes`."""

    error_code = constants.ERROR_FETCH_RESPONSE_TOO_LARGE


class UnsupportedContentTypeError(ContentError):
    """The response media type is not one the extractor handles (spec 11.9)."""

    error_code = constants.ERROR_FETCH_UNSUPPORTED_CONTENT_TYPE


class FeedParseError(ContentError):
    """A fetched feed could not be parsed into entries (spec 11.6)."""

    error_code = constants.ERROR_FEED_PARSE_FAILED


class ExtractionFailedError(ContentError):
    """Neither Trafilatura nor the fallback produced any content (spec 11.10)."""

    error_code = constants.ERROR_CONTENT_EXTRACTION_FAILED


class ExtractionEmptyError(ContentError):
    """Extraction produced fewer than 100 meaningful words (spec 11.10)."""

    error_code = constants.ERROR_CONTENT_EXTRACTION_EMPTY


class ProviderError(BlogBriefError):
    """LLM provider configuration/authentication failure (exit code 6)."""

    exit_code = constants.EXIT_PROVIDER_FAILURE
    error_code = "PROVIDER_ERROR"


class ReportGenerationError(BlogBriefError):
    """Report generation failure (exit code 7)."""

    exit_code = constants.EXIT_REPORT_GENERATION_FAILURE
    error_code = "REPORT_GENERATION_FAILED"


class StateSyncError(BlogBriefError):
    """A deployed run could not exchange its state with GCS (plan §4.2).

    Only ever raised by the two M7 sync stages, which do not exist at all in
    local mode. A *missing* state object is not this error -- that is the
    normal first-deploy condition, logged and continued past.
    """

    error_code = "STATE_SYNC_FAILED"


# ---------------------------------------------------------------------------
# LLM provider error categories (spec section 13.3).
#
# These are distinct from ProviderError above: ProviderError/exit code 6 is
# reserved for configuration/authentication failures that should abort a run
# outright. The categories below are the full typed vocabulary a provider
# implementation raises internally; most of them are item-level failures
# (spec 15.2) that the pipeline catches and handles per-article rather than
# aborting the run. They are defined now so the `llm/` package (Milestone 5)
# has a stable contract to implement against.
# ---------------------------------------------------------------------------


class LLMError(BlogBriefError):
    """Base class for all LLM provider error categories."""

    exit_code = constants.EXIT_PROVIDER_FAILURE
    error_code = "LLM_ERROR"


class LLMAuthenticationFailed(LLMError):
    error_code = "LLM_AUTHENTICATION_FAILED"


class LLMRateLimited(LLMError):
    error_code = "LLM_RATE_LIMITED"


class LLMTimeout(LLMError):
    error_code = "LLM_TIMEOUT"


class LLMTransientProviderError(LLMError):
    error_code = "LLM_TRANSIENT_PROVIDER_ERROR"


class LLMInvalidStructuredOutput(LLMError):
    error_code = "LLM_INVALID_STRUCTURED_OUTPUT"


class LLMContentRejected(LLMError):
    error_code = "LLM_CONTENT_REJECTED"


class LLMConfigurationError(LLMError):
    error_code = "LLM_CONFIGURATION_ERROR"
