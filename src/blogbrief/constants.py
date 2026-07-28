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
# Runtime override for paths.blogwatcher_binary, resolved by
# BlogWatcherClient at first use. Exists because the deployed agent is
# *pickled* on the packaging machine: whatever binary path the config held
# then is frozen into the bundle, and only the container knows where the
# extra_packages tarball actually landed (observed: /code). The first M7
# deploy failed on exactly this -- a laptop-absolute path shipped to the
# container (2026-07-28).
BLOGWATCHER_BINARY_ENV_VAR = "BLOGBRIEF_BW_BINARY"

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

# Supported LLM providers. Spec 2.2 names OpenAI, but IMPLEMENTATION_PLAN §2
# supersedes that: the deployed pipeline calls Gemini on Vertex AI through
# ADK's native model path (no key, ADC, validated in M0). `openai` stays
# accepted -- it is still reachable through ADK's `LiteLlm` model class, and
# retiring the value would invalidate every existing `sources.yaml`.
#
# The value is mostly a label, not a dispatch key: which implementation is
# used is decided by the model *string* (`llm.classification_model` and
# friends) via ADK's `LLMRegistry`. This field's only job is to be stored on
# `article_scores.provider`, `article_summaries.provider`, and
# `llm_calls.provider` (spec 9.2), so a stored score says which vendor produced
# it. `anthropic` is the exception: the registry's `claude-*` patterns resolve
# to the Vertex-backed `Claude` class, so `model_for` dispatches this provider
# explicitly to the direct Anthropic API implementation
# (`llm/anthropic_direct.py`), for local runs authenticated by
# `ANTHROPIC_API_KEY`.
LLM_PROVIDER_GOOGLE = "google"
LLM_PROVIDER_OPENAI = "openai"
LLM_PROVIDER_ANTHROPIC = "anthropic"

SUPPORTED_LLM_PROVIDERS: tuple[str, ...] = (
    LLM_PROVIDER_GOOGLE,
    LLM_PROVIDER_OPENAI,
    LLM_PROVIDER_ANTHROPIC,
)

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

# ---------------------------------------------------------------------------
# Content pipeline (spec 11.6-11.10, 11.9's fetch rules, 15.2-15.4)
# ---------------------------------------------------------------------------

# Spec 11.7's feed-content completeness threshold. A constant for now, which
# spec 11.7 explicitly permits ("Configuration SHOULD permit the minimum word
# threshold to be changed later, but it may be a constant in the first
# implementation"); `content.completeness.CompletenessPolicy` is the seam a
# future config field would feed.
MINIMUM_FEED_CONTENT_WORDS = 250

# Spec 11.10: "If extraction yields fewer than 100 meaningful words, mark the
# item `failed` with `CONTENT_EXTRACTION_EMPTY`".
MINIMUM_EXTRACTED_WORDS = 100

# Ceiling on a stored or rendered `articles.title` (`content.titles`). The spec
# gives `title` no length bound, so this is chosen against the data: the longest
# genuine title BlogWatcher has produced across 738 rows is 121 characters (an
# Amazon Science headline), and 160 leaves roughly 30% headroom above it while
# still fitting on one line of a Markdown heading. It exists because a *scraped*
# source yields the whole listing card, not a headline -- the 2026-07-27 report
# rendered a 241-character badge+title+teaser run-on (see `content.titles`).
MAX_ARTICLE_TITLE_CHARS = 160

# Spec 11.9 requires "limited redirects" but spec 7.2 has no field for the
# limit. Five hops covers http->https, apex->www, and a slug rename with room
# to spare; anything longer is a loop or a tracker chain.
MAX_REDIRECTS = 5

# Total `articles.fetch_attempts` an article may accumulate across runs before
# it stops being resumable. Spec 15.4 says retryable `failed` articles "MAY
# resume" without bounding how often; without a ceiling a permanently broken
# URL would be re-fetched on every daily run forever.
MAX_FETCH_ATTEMPTS = 5

# Default `llm.request_timeout_seconds`: the wall-clock ceiling on one model
# call attempt. Spec 7.2 has no such field, and its absence is what let the
# 2026-07-27 run hang: three summarization slots parked forever on connections
# a network interruption had killed without a reset. 120s is chosen against
# measurement, not intuition -- real `gemini-2.5-pro` summary calls ran 15-25s
# (largest 25s at 12.7k input tokens), so this is roughly 5x the observed worst
# case and will only fire on something genuinely stuck.
DEFAULT_LLM_REQUEST_TIMEOUT_SECONDS = 120

# Response media types the extractor understands (spec 11.9: reject "clearly
# non-HTML content unless a future extractor supports it").
HTML_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "text/html",
        "application/xhtml+xml",
    }
)

# Media types a syndication feed may legitimately be served as. Deliberately
# wide: misconfigured blogs serve Atom as text/plain or text/html surprisingly
# often, and feedparser sniffs the payload itself.
FEED_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "application/atom+xml",
        "application/rss+xml",
        "application/xml",
        "application/rdf+xml",
        "application/json",
        "application/feed+json",
        "text/xml",
        "text/html",
        "text/plain",
    }
)

# HTTP statuses spec 15.3 names as retryable.
RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({429, 500, 502, 503, 504})

# Item-level error codes stored in `articles.last_error_code` (spec 9.2, 15.2).
ERROR_FETCH_URL_REJECTED = "FETCH_URL_REJECTED"
ERROR_FETCH_PRIVATE_NETWORK = "FETCH_PRIVATE_NETWORK_REJECTED"
ERROR_FETCH_DNS_FAILED = "FETCH_DNS_FAILED"
ERROR_FETCH_TIMEOUT = "FETCH_TIMEOUT"
ERROR_FETCH_CONNECTION_FAILED = "FETCH_CONNECTION_FAILED"
ERROR_FETCH_HTTP_STATUS = "FETCH_HTTP_STATUS"
ERROR_FETCH_HTTP_TRANSIENT = "FETCH_HTTP_TRANSIENT"
ERROR_FETCH_TOO_MANY_REDIRECTS = "FETCH_TOO_MANY_REDIRECTS"
ERROR_FETCH_RESPONSE_TOO_LARGE = "FETCH_RESPONSE_TOO_LARGE"
ERROR_FETCH_UNSUPPORTED_CONTENT_TYPE = "FETCH_UNSUPPORTED_CONTENT_TYPE"
ERROR_FEED_PARSE_FAILED = "FEED_PARSE_FAILED"
ERROR_CONTENT_EXTRACTION_FAILED = "CONTENT_EXTRACTION_FAILED"
ERROR_CONTENT_EXTRACTION_EMPTY = "CONTENT_EXTRACTION_EMPTY"

# Spec 15.4: only a `failed` article whose stored error code is in this set may
# resume on a later run. Derived from spec 15.3's retryable list -- connection
# reset, timeout, HTTP 429, HTTP 500/502/503/504 -- and nothing else. In
# particular a DNS failure is *not* here: spec 15.3 does not list it, and a
# hostname that no longer resolves is usually a dead blog rather than a blip.
RETRYABLE_ERROR_CODES: frozenset[str] = frozenset(
    {
        ERROR_FETCH_TIMEOUT,
        ERROR_FETCH_CONNECTION_FAILED,
        ERROR_FETCH_HTTP_TRANSIENT,
    }
)

# ---------------------------------------------------------------------------
# Selection and report rendering (spec 11.13, 11.15, 12)
# ---------------------------------------------------------------------------

# Default `editorial.max_article_age_days`: how old an article's own date may be,
# relative to the date of the report being generated, and still be selectable.
#
# Ingestion is bounded (`processing.initial_backfill_days`, and thereafter
# discovered-since-last-run) but *selection* was not: every `summarized` article
# stays in the candidate pool until some report claims it, so a high-scoring
# post accumulates across days and can surface weeks later. The 2026-07-27
# report did exactly that with an article nearly a month old. The briefing's
# purpose is keeping the reader current, so selection gets its own cutoff, set
# to the same window ingestion backfills over.
DEFAULT_MAX_ARTICLE_AGE_DAYS = 7

# Bounds applied to the model's `estimated_report_words` before it is used as a
# word-budget cost or stored as `report_items.allocated_words`. Spec 11.11's
# schema *describes* a range but nothing enforces it, and one article claiming
# 5,000 words would consume the whole report budget by itself. Clamping keeps
# spec 11.13's budget arithmetic meaningful.
#
# The band was 40-200 through M6, when an entry was a prose paragraph plus a
# "Why it matters" paragraph plus a details list. The 2026-07-27 feedback
# ("less verbose prose and more dense information") replaced that with one
# framing sentence plus 2-4 bullets, which lands at 80-120 words; the ceiling
# comes down to match. Lowering it here is also what re-bases the summaries
# already stored under `article-summary-v1`, whose estimates were made against
# the old, roomier format -- they clamp into the new band automatically instead
# of each claiming two dense entries' worth of budget.
MINIMUM_ARTICLE_REPORT_WORDS = 30
MAXIMUM_ARTICLE_REPORT_WORDS = 120

# Divisor for the share of `editorial.report_word_budget` reserved for the
# synthesized connective prose (headline, key themes, section overviews) rather
# than per-article text, with a floor so a tiny budget still leaves room for it.
# The synthesis prompt tells the model the same number, from the same helper
# (`scoring.selector.connective_word_reserve`), so the budget the selector
# spends and the budget the model is asked to respect cannot drift apart.
#
# An eighth, not a quarter: the connective prose is now a two-sentence "Key
# themes" opener and a one-or-two-sentence overview per section. A quarter of a
# 1,600-word budget would be 400 words of editorial voice in a report whose
# whole point is density, and every one of those words is taken from an article
# that would otherwise fit.
CONNECTIVE_WORDS_DIVISOR = 8
MINIMUM_CONNECTIVE_WORDS = 80

# Bullets rendered under one article entry, and the share of them the model
# supplies as `technical_details` (`report.render.ReportArticle.bullets` appends
# `why_it_matters` as the last one, so the two numbers differ by exactly one).
# Four is the ceiling the 2026-07-27 feedback implies: past that an entry stops
# being a briefing item and starts being the article.
MAX_ARTICLE_BULLETS = 4
MAX_TECHNICAL_DETAIL_BULLETS = MAX_ARTICLE_BULLETS - 1

# Reading speed used for the report's "approximately N minutes" subtitle
# (spec 12). Two hundred words per minute is the usual figure for prose on a
# screen; the exact value only affects one rendered line.
READING_WORDS_PER_MINUTE = 200

# ---------------------------------------------------------------------------
# Deployed state durability (plan §4.2, M7)
# ---------------------------------------------------------------------------

# Object names, relative to `gcs.prefix`, that `PullStateAgent` downloads and
# `PushStateAgent` uploads. Deliberately *not* derived from `paths.*`: the
# local filenames are a developer's business, while these are the contract
# between one scheduled run and the next, and renaming a local path must not
# silently strand yesterday's state in the bucket.
GCS_APPLICATION_DATABASE_OBJECT = "state/blogbrief.db"
GCS_BLOGWATCHER_DATABASE_OBJECT = "state/blogwatcher.db"

# Where the rendered Markdown report is uploaded, as `<prefix>/reports/<name>`.
# Reports accumulate (one per date); the two databases are overwritten.
GCS_REPORTS_PREFIX = "reports"

# Suffix of the temporary object every upload lands on before being copied
# over its final name (plan §4.2: "upload to temp object, then copy over").
# A crash mid-upload therefore leaves a half-written `*.uploading` object and
# an intact previous state object, which is the whole point.
GCS_TEMP_OBJECT_SUFFIX = ".uploading"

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

# ADK session identity for a local `blogbrief run`. One session per pipeline
# run (plan §2's Sessions/Memory decision), keyed by the run id, so `app_name`
# and `user_id` are constants rather than anything meaningful: there is exactly
# one application and one (non-interactive) caller.
ADK_APP_NAME = "blogbrief"
ADK_USER_ID = "blogbrief-cli"

# CLI exit codes (spec section 14.5)
EXIT_SUCCESS = 0
EXIT_OTHER_FAILURE = 1
EXIT_CONFIG_OR_USAGE_ERROR = 2
EXIT_LOCK_HELD = 3
EXIT_BLOGWATCHER_FAILURE = 4
EXIT_DATABASE_FAILURE = 5
EXIT_PROVIDER_FAILURE = 6
EXIT_REPORT_GENERATION_FAILURE = 7
