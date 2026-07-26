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


class ProviderError(BlogBriefError):
    """LLM provider configuration/authentication failure (exit code 6)."""

    exit_code = constants.EXIT_PROVIDER_FAILURE
    error_code = "PROVIDER_ERROR"


class ReportGenerationError(BlogBriefError):
    """Report generation failure (exit code 7)."""

    exit_code = constants.EXIT_REPORT_GENERATION_FAILURE
    error_code = "REPORT_GENERATION_FAILED"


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
