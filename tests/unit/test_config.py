"""Unit tests for `blogbrief.config` (spec sections 7.2-7.4).

Covers the happy path plus several distinct validation-failure modes, and
asserts that multiple errors are collected and reported together rather than
failing fast (spec 7.4, `validate_config`'s contract).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from blogbrief.config import get_unresolved_llm_placeholders, load_config, validate_config
from blogbrief.errors import ConfigValidationError

_VALID_YAML = """
version: 1

sources:
  - id: harper
    name: Harper Reed
    url: https://harper.blog/
  - id: anthropic-engineering
    name: Anthropic Engineering
    url: https://www.anthropic.com/engineering

interests:
  - AI agents

editorial:
  technical_weight: 0.70
  commentary_weight: 0.30
  minimum_relevance: 0.55
  minimum_final_score: 0.58
  fetch_full_text_threshold: 0.40
  report_word_budget: 900
  maximum_articles: 10
  maximum_articles_per_topic: 4
  minimum_distinct_sources: 2

llm:
  provider: openai
  classification_model: ${BLOGBRIEF_TEST_CLASSIFICATION_MODEL}
  summarization_model: ${BLOGBRIEF_TEST_SUMMARIZATION_MODEL}
  synthesis_model: ${BLOGBRIEF_TEST_SYNTHESIS_MODEL}

paths:
  blogwatcher_database: ./data/blogwatcher.db
  application_database: ./data/blogbrief.db
"""


def _write(tmp_path: Path, text: str) -> Path:
    config_path = tmp_path / "sources.yaml"
    config_path.write_text(text, encoding="utf-8")
    return config_path


def test_load_config_happy_path(tmp_path: Path) -> None:
    config = load_config(_write(tmp_path, _VALID_YAML))

    assert config.version == 1
    assert [s.id for s in config.sources] == ["harper", "anthropic-engineering"]
    assert config.editorial.technical_weight == 0.70


def test_load_config_unresolved_placeholders_do_not_fail_validate(tmp_path: Path) -> None:
    # The env vars referenced by _VALID_YAML's llm.*_model fields are not set,
    # so they resolve to UnresolvedPlaceholder -- but validate() must still
    # succeed (spec 7.4/14.1: only required-and-live-call fields must fail).
    config = load_config(_write(tmp_path, _VALID_YAML))

    unresolved = get_unresolved_llm_placeholders(config)
    assert set(unresolved) == {
        "classification_model",
        "summarization_model",
        "synthesis_model",
    }


def test_load_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigValidationError) as excinfo:
        load_config(tmp_path / "does-not-exist.yaml")

    assert len(excinfo.value.errors) == 1
    assert "not found" in excinfo.value.errors[0]


def test_load_config_empty_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigValidationError) as excinfo:
        load_config(_write(tmp_path, ""))

    assert "empty" in excinfo.value.errors[0]


def test_load_config_invalid_yaml_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigValidationError):
        load_config(_write(tmp_path, "version: 1\nsources: [unterminated"))


def test_load_config_collects_multiple_errors_together(tmp_path: Path) -> None:
    """Several independent failure modes at once must all be reported in a
    single raise, not one-at-a-time (spec 7.4: "MUST report all validation
    errors in one run rather than stopping at the first error").
    """
    broken = """
version: 99

sources:
  - id: Bad-ID
    name: Duplicate Name
    url: https://example.com/a
  - id: bad-id-2
    name: Duplicate Name
    url: https://example.com/a

editorial:
  technical_weight: 0.9
  commentary_weight: 0.3
  minimum_relevance: 1.5

processing:
  fetch_concurrency: -1

llm:
  provider: not-a-real-provider
"""
    with pytest.raises(ConfigValidationError) as excinfo:
        load_config(_write(tmp_path, broken))

    errors = excinfo.value.errors
    # At minimum: unsupported version, bad id casing, duplicate name,
    # duplicate url, out-of-range threshold, weight-sum mismatch, negative
    # concurrency, unsupported provider -- eight distinct problems.
    assert len(errors) >= 8
    joined = "\n".join(errors)
    assert "version 99 is not supported" in joined
    assert "id must contain only lowercase letters" in joined
    assert "duplicate source name" in joined
    assert "duplicate source url" in joined
    assert "minimum_relevance must be within [0, 1]" in joined
    assert "must equal 1.0" in joined
    assert "fetch_concurrency must be positive" in joined
    assert "provider 'not-a-real-provider' is not supported" in joined


def test_load_config_duplicate_source_ids(tmp_path: Path) -> None:
    broken = """
version: 1
sources:
  - id: dup
    name: First
    url: https://example.com/first
  - id: dup
    name: Second
    url: https://example.com/second
"""
    with pytest.raises(ConfigValidationError) as excinfo:
        load_config(_write(tmp_path, broken))

    assert any("duplicate source id" in error for error in excinfo.value.errors)


def test_load_config_same_db_path_for_both_databases(tmp_path: Path) -> None:
    broken = """
version: 1
paths:
  blogwatcher_database: ./data/shared.db
  application_database: ./data/shared.db
"""
    with pytest.raises(ConfigValidationError) as excinfo:
        load_config(_write(tmp_path, broken))

    assert any("must not be the same file" in error for error in excinfo.value.errors)


def test_llm_request_timeout_defaults_to_the_measured_ceiling(tmp_path: Path) -> None:
    """Incident 2026-07-27: a run with no per-call ceiling hung forever. The
    default has to exist without anyone writing it into their YAML."""
    config = load_config(_write(tmp_path, _VALID_YAML))
    assert config.llm.request_timeout_seconds == 120


def test_load_config_rejects_a_non_positive_llm_request_timeout(tmp_path: Path) -> None:
    broken = "version: 1\nllm:\n  request_timeout_seconds: 0\n"
    with pytest.raises(ConfigValidationError) as excinfo:
        load_config(_write(tmp_path, broken))

    assert any(
        "llm.request_timeout_seconds must be positive" in error for error in excinfo.value.errors
    )


def test_the_llm_and_processing_timeouts_are_separate_knobs(tmp_path: Path) -> None:
    """`processing.request_timeout_seconds` bounds an article HTTP fetch (30s);
    a `gemini-2.5-pro` summary call legitimately runs 15-25s, so the two cannot
    share a number."""
    config = load_config(_write(tmp_path, _VALID_YAML))
    assert config.processing.request_timeout_seconds != config.llm.request_timeout_seconds


def test_the_freshness_window_defaults_to_the_backfill_window(tmp_path: Path) -> None:
    """`_VALID_YAML` predates `max_article_age_days`, which is the point: an
    existing sources.yaml must inherit the gate without being edited."""
    config = load_config(_write(tmp_path, _VALID_YAML))

    assert config.editorial.max_article_age_days == 7
    assert config.editorial.max_article_age_days == config.processing.initial_backfill_days


def test_load_config_rejects_a_freshness_window_shorter_than_a_day(tmp_path: Path) -> None:
    """Zero or less is "no report today" spelled as a configuration value."""
    for value in (0, -3):
        broken = f"version: 1\neditorial:\n  max_article_age_days: {value}\n"
        with pytest.raises(ConfigValidationError) as excinfo:
            load_config(_write(tmp_path, broken))

        assert any(
            "editorial.max_article_age_days must be at least 1" in error
            for error in excinfo.value.errors
        )


def test_the_capacity_defaults_describe_a_dozen_or_more_dense_articles(
    tmp_path: Path,
) -> None:
    """The 2026-07-27 feedback: "4 articles is too small of a set ... less
    verbose prose and more dense information"."""
    editorial = load_config(_write(tmp_path, "version: 1\n")).editorial

    assert editorial.report_word_budget == 1600
    assert editorial.maximum_articles == 15
    assert editorial.maximum_articles_per_topic == 5
    assert editorial.minimum_distinct_sources == 3


def test_load_config_extra_field_rejected(tmp_path: Path) -> None:
    broken = "version: 1\nnot_a_real_top_level_field: true\n"
    with pytest.raises(ConfigValidationError):
        load_config(_write(tmp_path, broken))


def test_validate_config_returns_empty_list_when_valid(tmp_path: Path) -> None:
    config = load_config(_write(tmp_path, _VALID_YAML))
    assert validate_config(config) == []
