"""Configuration loading and validation for BlogBrief.

The YAML schema is defined in spec section 7.2/7.3; validation rules are in
7.4. All validation errors are collected and reported together rather than
failing fast, per spec section 7.4 and the `validate` command's contract
(spec 14.1).
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from blogbrief import constants
from blogbrief.content.canonical_url import try_canonicalize_url
from blogbrief.errors import ConfigValidationError

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

_SOURCE_ID_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


class UnresolvedPlaceholder:
    """Sentinel marker left in place of an environment variable placeholder
    that could not be resolved, so validation can report it against the
    specific field rather than raising immediately during substitution.
    """

    def __init__(self, raw: str, var_name: str) -> None:
        self.raw = raw
        self.var_name = var_name

    def __repr__(self) -> str:  # pragma: no cover - debug aid only
        return f"UnresolvedPlaceholder({self.raw!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, UnresolvedPlaceholder) and self.raw == other.raw


def _substitute_env_vars(value: object) -> object:
    """Recursively substitute ``${VAR}`` placeholders with environment
    variable values throughout a parsed YAML structure.

    A placeholder that cannot be resolved is replaced with an
    :class:`UnresolvedPlaceholder` sentinel rather than raising immediately,
    so that whether it matters depends on whether the field turns out to be
    required (spec 7.4: "An environment-variable placeholder cannot be
    resolved for a required field").
    """
    if isinstance(value, str):
        match = _ENV_VAR_PATTERN.fullmatch(value.strip())
        if match:
            var_name = match.group(1)
            env_value = os.environ.get(var_name)
            if env_value is None:
                return UnresolvedPlaceholder(value, var_name)
            return env_value
        return value
    if isinstance(value, dict):
        return {k: _substitute_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_env_vars(v) for v in value]
    return value


class Source(BaseModel):
    """A single configured blog source (spec section 7.3)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    url: str
    enabled: bool = True
    feed_url: str | None = None
    scrape_selector: str | None = None
    user_agent: str | None = None
    tags: list[str] = Field(default_factory=list)


class Editorial(BaseModel):
    """Selection and report-shape knobs (spec 7.2).

    The capacity defaults were retuned on 2026-07-27 after the first live
    reports: "4 articles is too small of a set ... less verbose prose and more
    dense information". `report_word_budget` roughly doubled, the per-article
    allocation halved (`constants.MAXIMUM_ARTICLE_REPORT_WORDS`), and
    `maximum_articles` became the binding cap rather than a formality -- a
    12-15 article brief of one framing sentence and a few bullets each, instead
    of four essays.
    """

    model_config = ConfigDict(extra="forbid")

    technical_weight: float = 0.70
    commentary_weight: float = 0.30
    minimum_relevance: float = 0.55
    minimum_final_score: float = 0.58
    fetch_full_text_threshold: float = 0.40
    report_word_budget: int = 1600
    maximum_articles: int = 15
    maximum_articles_per_topic: int = 5
    minimum_distinct_sources: int = 3
    max_article_age_days: int = constants.DEFAULT_MAX_ARTICLE_AGE_DAYS
    """Freshness cutoff applied at selection time, in days before the report date.

    An article whose own date (its `published_at`, or its discovery timestamp
    when the feed gave no date) falls before `report_date - max_article_age_days`
    is ineligible however well it scores. See
    `constants.DEFAULT_MAX_ARTICLE_AGE_DAYS`.
    """


class Processing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    initial_backfill_days: int = 7
    unknown_date_limit_per_source: int = 3
    fetch_concurrency: int = 6
    summarization_concurrency: int = 3
    blogwatcher_workers: int = 8
    request_timeout_seconds: int = 30
    maximum_response_bytes: int = 5_000_000
    retry_count: int = 2
    retry_backoff_seconds: int = 2
    heartbeat_interval_seconds: float = 20.0
    """Seconds of stream silence before a running stage emits a keep-alive event.

    The pipeline is invoked over a streaming response and every deterministic
    stage emits exactly one event, at its boundary, so a stage that runs longer
    than the stream's idle tolerance leaves the socket silent for its whole
    duration -- which is what killed the 2026-08-22 run 60.7s after the last
    event, while the container went on working for another 91 seconds.
    `sub_agents.base.with_heartbeat` has the evidence and the caveat.

    20s gives roughly 3x margin under the observed ~60s. **0 disables
    heartbeats entirely**, which is how a caller opts out; there is no separate
    on/off flag.
    """


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    provider: str = "openai"
    classification_model: str | UnresolvedPlaceholder | None = None
    summarization_model: str | UnresolvedPlaceholder | None = None
    synthesis_model: str | UnresolvedPlaceholder | None = None
    temperature: float = 0
    classification_batch_size: int = 10
    maximum_article_characters: int = 50_000
    request_timeout_seconds: int = constants.DEFAULT_LLM_REQUEST_TIMEOUT_SECONDS
    """Wall-clock ceiling on one model call, retries counted separately.

    Distinct from `processing.request_timeout_seconds`, which bounds an HTTP
    fetch of an article: a `gemini-2.5-pro` summary call legitimately runs
    15-25s, so the two cannot share a number. Without this, a network
    interruption that kills an in-flight HTTPS connection without a reset
    leaves the await hanging forever and spec 13.2's retry policy -- which only
    sees calls that *return* -- never fires.
    """


class Paths(BaseModel):
    model_config = ConfigDict(extra="forbid")

    blogwatcher_binary: str = "blogwatcher"
    blogwatcher_database: str = "./data/blogwatcher.db"
    application_database: str = "./data/blogbrief.db"
    reports_directory: str = "./reports"
    lock_file: str = "./data/blogbrief.lock"


class Network(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_agent: str = "BlogBrief/0.1"
    allow_private_networks: bool = False
    allowed_schemes: list[str] = Field(default_factory=lambda: ["https", "http"])


class GCS(BaseModel):
    """Where a *deployed* run keeps its state between invocations (plan §4.2).

    The whole section is optional and absent by default, which is what "local
    mode" means: with no `bucket`, `agent.build_root_agent` does not even
    construct the two sync stages, so nothing about a local `blogbrief run`
    changes and `google-cloud-storage` is never imported.

    `bucket` is typed `str | None` rather than allowing an
    `UnresolvedPlaceholder` the way the three `llm.*_model` fields do, and the
    difference is deliberate. An unresolved model name fails loudly at the
    first provider call; an unresolved *bucket* would silently mean "local
    mode", and a deployed run that quietly skips its state sync loses a day of
    dedup history without failing. So `bucket: ${VAR}` with `VAR` unset is a
    configuration error here, not a disabled feature.
    """

    model_config = ConfigDict(extra="forbid")

    bucket: str | None = None
    """Bucket name, with or without a `gs://` scheme (both are accepted)."""

    prefix: str = ""
    """Optional key prefix, so one bucket can hold several deployments."""

    @property
    def enabled(self) -> bool:
        return bool(self.bucket)

    @property
    def bucket_name(self) -> str:
        """The bare bucket name, `gs://` stripped and no trailing slash."""
        if not self.bucket:
            return ""
        return self.bucket.removeprefix("gs://").strip("/")

    def object_name(self, relative_name: str) -> str:
        """Join `prefix` and an object name into a full GCS key."""
        prefix = self.prefix.strip("/")
        name = relative_name.strip("/")
        return f"{prefix}/{name}" if prefix else name


class Config(BaseModel):
    """Top-level BlogBrief configuration (spec section 7.2)."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    version: int
    sources: list[Source] = Field(default_factory=list)
    interests: list[str] = Field(default_factory=list)
    editorial: Editorial = Field(default_factory=Editorial)
    processing: Processing = Field(default_factory=Processing)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    paths: Paths = Field(default_factory=Paths)
    network: Network = Field(default_factory=Network)
    gcs: GCS = Field(default_factory=GCS)


def resolve_config_path(cli_path: str | None) -> Path:
    """Resolve the effective configuration path.

    Precedence (spec section 7.1): ``--config`` CLI flag > ``BLOGBRIEF_CONFIG``
    environment variable > default ``./config/sources.yaml``.
    """
    if cli_path:
        return Path(cli_path)
    env_path = os.environ.get(constants.CONFIG_PATH_ENV_VAR)
    if env_path:
        return Path(env_path)
    return Path(constants.DEFAULT_CONFIG_PATH)


def _validate_sources(
    sources: list[Source], allowed_schemes: Sequence[str], errors: list[str]
) -> None:
    seen_ids: dict[str, int] = {}
    seen_names: dict[str, int] = {}
    seen_urls: dict[str, int] = {}

    for idx, source in enumerate(sources):
        if not _SOURCE_ID_PATTERN.match(source.id):
            errors.append(
                f"sources[{idx}] (id={source.id!r}): id must contain only "
                "lowercase letters, digits, and hyphens"
            )

        if source.id in seen_ids:
            errors.append(
                f"sources[{idx}] (id={source.id!r}): duplicate source id "
                f"(also used by sources[{seen_ids[source.id]}])"
            )
        else:
            seen_ids[source.id] = idx

        name_key = source.name.strip().lower()
        if name_key in seen_names:
            errors.append(
                f"sources[{idx}] (name={source.name!r}): duplicate source name "
                f"(also used by sources[{seen_names[name_key]}])"
            )
        else:
            seen_names[name_key] = idx

        canonical = try_canonicalize_url(source.url, allowed_schemes=allowed_schemes)
        if canonical is None:
            errors.append(
                f"sources[{idx}] (id={source.id!r}): url {source.url!r} is not a valid "
                "absolute URL"
            )
        else:
            if canonical in seen_urls:
                errors.append(
                    f"sources[{idx}] (id={source.id!r}): duplicate source url after "
                    f"canonicalization (also used by sources[{seen_urls[canonical]}])"
                )
            else:
                seen_urls[canonical] = idx

        if source.feed_url is not None:
            feed_parsed = try_canonicalize_url(source.feed_url, allowed_schemes=allowed_schemes)
            if feed_parsed is None:
                errors.append(
                    f"sources[{idx}] (id={source.id!r}): feed_url {source.feed_url!r} "
                    "is not a valid absolute URL"
                )


def _check_unit_interval(value: float, field_name: str, errors: list[str]) -> None:
    if not (0.0 <= value <= 1.0):
        errors.append(f"editorial.{field_name} must be within [0, 1], got {value}")


def _validate_editorial(editorial: Editorial, errors: list[str]) -> None:
    for field_name in (
        "technical_weight",
        "commentary_weight",
        "minimum_relevance",
        "minimum_final_score",
        "fetch_full_text_threshold",
    ):
        _check_unit_interval(getattr(editorial, field_name), field_name, errors)

    weight_sum = editorial.technical_weight + editorial.commentary_weight
    if abs(weight_sum - 1.0) > constants.WEIGHT_SUM_TOLERANCE:
        errors.append(
            "editorial.technical_weight + editorial.commentary_weight must equal 1.0 "
            f"(within {constants.WEIGHT_SUM_TOLERANCE}), got {weight_sum}"
        )

    if editorial.report_word_budget <= 0:
        errors.append(
            f"editorial.report_word_budget must be positive, got {editorial.report_word_budget}"
        )
    if editorial.maximum_articles <= 0:
        errors.append(
            f"editorial.maximum_articles must be positive, got {editorial.maximum_articles}"
        )
    if editorial.maximum_articles_per_topic <= 0:
        errors.append(
            "editorial.maximum_articles_per_topic must be positive, got "
            f"{editorial.maximum_articles_per_topic}"
        )
    if editorial.minimum_distinct_sources < 0:
        errors.append(
            "editorial.minimum_distinct_sources must be non-negative, got "
            f"{editorial.minimum_distinct_sources}"
        )
    # Zero would make every article stale except ones dated on the report date
    # itself, and a negative value would exclude the whole pool -- both are
    # "no report today" spelled as a configuration value.
    if editorial.max_article_age_days < 1:
        errors.append(
            "editorial.max_article_age_days must be at least 1, got "
            f"{editorial.max_article_age_days}"
        )


def _validate_processing(processing: Processing, errors: list[str]) -> None:
    positive_fields = (
        "initial_backfill_days",
        "fetch_concurrency",
        "summarization_concurrency",
        "blogwatcher_workers",
        "request_timeout_seconds",
        "maximum_response_bytes",
    )
    for field_name in positive_fields:
        value = getattr(processing, field_name)
        if value <= 0:
            errors.append(f"processing.{field_name} must be positive, got {value}")

    non_negative_fields = ("unknown_date_limit_per_source", "retry_count", "retry_backoff_seconds")
    for field_name in non_negative_fields:
        value = getattr(processing, field_name)
        if value < 0:
            errors.append(f"processing.{field_name} must be non-negative, got {value}")


def _validate_llm(llm: LLMConfig, errors: list[str]) -> None:
    if llm.provider not in constants.SUPPORTED_LLM_PROVIDERS:
        errors.append(
            f"llm.provider {llm.provider!r} is not supported; supported providers: "
            f"{', '.join(constants.SUPPORTED_LLM_PROVIDERS)}"
        )

    # Design decision: the three model fields are required for `run` (they
    # are used to make live provider calls) but are NOT required for
    # `validate` to succeed. Spec 7.4 says an unresolvable env-var
    # placeholder must fail validation "for a required field" -- these
    # fields are only meaningfully "required" once a run actually needs to
    # call the provider. Treating them as required at `validate` time would
    # force every developer to export three model names before they could
    # even check whether their source list and weights are well-formed,
    # which conflicts with `validate`'s stated purpose of catching config
    # mistakes *before* any external interaction (spec 14.1). Unresolved
    # placeholders are surfaced separately as non-fatal warnings via
    # `get_unresolved_llm_placeholders`, not appended to `errors` here.

    if not (0.0 <= llm.temperature <= 2.0):
        errors.append(f"llm.temperature must be within [0, 2], got {llm.temperature}")

    if llm.classification_batch_size <= 0:
        errors.append(
            "llm.classification_batch_size must be positive, got "
            f"{llm.classification_batch_size}"
        )

    if llm.maximum_article_characters <= 0:
        errors.append(
            "llm.maximum_article_characters must be positive, got "
            f"{llm.maximum_article_characters}"
        )

    if llm.request_timeout_seconds <= 0:
        errors.append(
            "llm.request_timeout_seconds must be positive, got "
            f"{llm.request_timeout_seconds}"
        )


def _validate_paths(config: Config, errors: list[str]) -> None:
    bw_db = Path(config.paths.blogwatcher_database).resolve()
    app_db = Path(config.paths.application_database).resolve()
    if bw_db == app_db:
        errors.append(
            "paths.blogwatcher_database and paths.application_database must not be the same "
            f"file (both resolve to {bw_db})"
        )


def _validate_network(network: Network, errors: list[str]) -> None:
    if not network.allowed_schemes:
        errors.append("network.allowed_schemes must not be empty")
    for scheme in network.allowed_schemes:
        if scheme not in ("http", "https"):
            errors.append(f"network.allowed_schemes contains unsupported scheme {scheme!r}")


def _validate_gcs(gcs: GCS, errors: list[str]) -> None:
    """Validate the optional state-sync section (plan §4.2).

    Only shape, not existence: whether the bucket is real, reachable, and
    writable is a question for the deploy, and `validate` makes no network
    call (spec 14.1).
    """
    if gcs.bucket is not None and not gcs.bucket_name:
        errors.append("gcs.bucket must not be empty when the gcs section is present")
    if gcs.prefix.startswith("/"):
        errors.append(f"gcs.prefix must not start with '/', got {gcs.prefix!r}")
    if gcs.prefix and not gcs.enabled:
        errors.append("gcs.prefix is set but gcs.bucket is not; the prefix would be ignored")


def get_unresolved_llm_placeholders(config: Config) -> list[str]:
    """Return the names of LLM model fields still holding an unresolved
    environment-variable placeholder. Used by `run` (a later milestone) to
    fail fast before attempting a provider call, and surfaced as an
    informational warning by `validate`.
    """
    unresolved: list[str] = []
    for field_name in ("classification_model", "summarization_model", "synthesis_model"):
        value = getattr(config.llm, field_name)
        if isinstance(value, UnresolvedPlaceholder):
            unresolved.append(field_name)
    return unresolved


def validate_config(config: Config) -> list[str]:
    """Run all spec section 7.4 validation rules against a parsed config and
    return the list of error messages (empty if valid). Collects all errors
    rather than failing on the first one.
    """
    errors: list[str] = []

    if config.version not in constants.SUPPORTED_CONFIG_VERSIONS:
        errors.append(
            f"version {config.version} is not supported; supported versions: "
            f"{', '.join(str(v) for v in constants.SUPPORTED_CONFIG_VERSIONS)}"
        )

    # Source URLs are compared with the shared canonicalizer (spec 10), which
    # rejects schemes outside `network.allowed_schemes`. Falling back to the
    # defaults when that list is itself invalid keeps a single bad
    # `allowed_schemes` entry from masking every source URL as broken.
    allowed_schemes = config.network.allowed_schemes or list(constants.DEFAULT_ALLOWED_SCHEMES)
    _validate_sources(config.sources, allowed_schemes, errors)
    _validate_editorial(config.editorial, errors)
    _validate_processing(config.processing, errors)
    _validate_llm(config.llm, errors)
    _validate_paths(config, errors)
    _validate_network(config.network, errors)
    _validate_gcs(config.gcs, errors)

    return errors


def load_config(path: str | Path) -> Config:
    """Load, parse, substitute environment variables, and validate a
    BlogBrief YAML configuration file.

    Raises:
        ConfigValidationError: if the file cannot be read/parsed, if it does
            not match the expected schema, or if it fails any spec 7.4
            validation rule. All applicable errors are collected and raised
            together.
    """
    path = Path(path)

    if not path.exists():
        raise ConfigValidationError([f"configuration file not found: {path}"])

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigValidationError([f"could not read configuration file {path}: {exc}"]) from exc

    try:
        raw_data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigValidationError([f"invalid YAML in {path}: {exc}"]) from exc

    if raw_data is None:
        raise ConfigValidationError([f"configuration file {path} is empty"])
    if not isinstance(raw_data, dict):
        raise ConfigValidationError(
            [f"configuration file {path} must contain a YAML mapping at the top level"]
        )

    substituted = _substitute_env_vars(raw_data)

    try:
        config = Config.model_validate(substituted)
    except ValidationError as exc:
        errors = [_format_pydantic_error(e) for e in exc.errors()]
        raise ConfigValidationError(errors) from exc

    errors = validate_config(config)
    if errors:
        raise ConfigValidationError(errors)

    return config


def _format_pydantic_error(error: dict) -> str:
    location = ".".join(str(part) for part in error["loc"]) or "<root>"
    return f"{location}: {error['msg']}"
