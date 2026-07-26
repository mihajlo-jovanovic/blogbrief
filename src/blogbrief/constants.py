"""Shared constants for BlogBrief.

Keeping these values centralized avoids magic numbers/strings scattered
across the codebase and gives config validation and defaults a single
source of truth.
"""

from __future__ import annotations

# Configuration
SUPPORTED_CONFIG_VERSIONS: tuple[int, ...] = (1,)
DEFAULT_CONFIG_PATH = "./config/sources.yaml"
CONFIG_PATH_ENV_VAR = "BLOGBRIEF_CONFIG"

# Alembic (alembic/env.py): overrides paths.application_database with a raw
# filesystem path, e.g. for running migrations against a scratch database in
# tests/CI without a full YAML config. Never used for blogwatcher.db (spec 3.4).
DATABASE_PATH_ENV_VAR = "BLOGBRIEF_DATABASE_PATH"

# Weight/threshold tolerances
WEIGHT_SUM_TOLERANCE = 0.001

# Article states (spec section 9.2)
ARTICLE_STATE_DISCOVERED = "discovered"
ARTICLE_STATE_PREFILTERED = "prefiltered"
ARTICLE_STATE_IRRELEVANT = "irrelevant"
ARTICLE_STATE_FETCH_PENDING = "fetch_pending"
ARTICLE_STATE_FETCHED = "fetched"
ARTICLE_STATE_SUMMARIZED = "summarized"
ARTICLE_STATE_REPORTED = "reported"
ARTICLE_STATE_FAILED = "failed"

ARTICLE_STATES: tuple[str, ...] = (
    ARTICLE_STATE_DISCOVERED,
    ARTICLE_STATE_PREFILTERED,
    ARTICLE_STATE_IRRELEVANT,
    ARTICLE_STATE_FETCH_PENDING,
    ARTICLE_STATE_FETCHED,
    ARTICLE_STATE_SUMMARIZED,
    ARTICLE_STATE_REPORTED,
    ARTICLE_STATE_FAILED,
)

# Run statuses (spec section 9.2)
RUN_STATUS_RUNNING = "running"
RUN_STATUS_SUCCEEDED = "succeeded"
RUN_STATUS_FAILED = "failed"
RUN_STATUS_DRY_RUN = "dry_run"

RUN_STATUSES: tuple[str, ...] = (
    RUN_STATUS_RUNNING,
    RUN_STATUS_SUCCEEDED,
    RUN_STATUS_FAILED,
    RUN_STATUS_DRY_RUN,
)

RUN_TRIGGER_MANUAL = "manual"

# article_scores.stage values
SCORE_STAGE_PREVIEW = "preview"
SCORE_STAGE_FULL_CONTENT = "full_content"

# llm_calls.operation values
LLM_OPERATION_CLASSIFICATION = "classification"
LLM_OPERATION_SUMMARY = "summary"
LLM_OPERATION_SYNTHESIS = "synthesis"

# llm_calls.status values
LLM_CALL_STATUS_SUCCEEDED = "succeeded"
LLM_CALL_STATUS_FAILED = "failed"

# Supported LLM providers (MVP: OpenAI only, per spec section 2.2)
SUPPORTED_LLM_PROVIDERS: tuple[str, ...] = ("openai",)

# Network
DEFAULT_ALLOWED_SCHEMES: tuple[str, ...] = ("https", "http")

# URL canonicalization (spec section 10). Exactly the parameters the spec
# enumerates -- the list is deliberately closed, because spec 10 also
# requires preserving every query parameter not explicitly named here.
TRACKING_QUERY_PARAMETERS: frozenset[str] = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "gclid",
        "fbclid",
    }
)

# BlogWatcher integration (spec section 8)
BLOGWATCHER_DB_ENV_VAR = "BLOGWATCHER_DB"

# Bound on captured BlogWatcher stdout/stderr before storage or logging
# (spec 11.3: "Bound stored stdout/stderr, retaining the final portion when
# truncation is necessary").
MAX_CAPTURED_OUTPUT_CHARS = 20_000

# Reported when `blogwatcher --version` cannot be determined. The pinned
# binary is built without version ldflags and prints "dev", so error
# messages must degrade gracefully rather than assume semver (spec 8.3).
UNKNOWN_BLOGWATCHER_VERSION = "unknown"

# Source synchronization statuses reported by `blogbrief sources` (spec 14.4)
SYNC_STATUS_SYNCED = "synced"
SYNC_STATUS_MISSING = "missing"
SYNC_STATUS_CHANGED = "changed"
SYNC_STATUS_DISABLED = "disabled"
SYNC_STATUS_UNMANAGED = "unmanaged"

# CLI exit codes (spec section 14.5)
EXIT_SUCCESS = 0
EXIT_OTHER_FAILURE = 1
EXIT_CONFIG_OR_USAGE_ERROR = 2
EXIT_LOCK_HELD = 3
EXIT_BLOGWATCHER_FAILURE = 4
EXIT_DATABASE_FAILURE = 5
EXIT_PROVIDER_FAILURE = 6
EXIT_REPORT_GENERATION_FAILURE = 7
