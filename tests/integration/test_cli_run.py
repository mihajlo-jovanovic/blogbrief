"""CLI integration tests for `blogbrief run` (spec 11.1, 14.3, 14.5).

The command is driven through Typer's `CliRunner` against the real `cli.app`,
so the preconditions, the lock, the `runs` row, the exit-code mapping, and the
printed summary are all exercised for real. Two things are substituted, both
through seams that already exist:

- `cli._build_pipeline`, so the assembled `root_agent` gets a `FakeLlm` and an
  `httpx.MockTransport`. Nothing else about the command changes.
- The BlogWatcher database, which is a fixture built from the pinned binary's
  real schema and already contains the configured blogs -- so the sync plan is
  empty and the binary is never invoked (`execute_plan` does nothing for an
  empty plan, and `validate_blogwatcher_schema` only resolves a version when it
  is building a failure message).
"""

from __future__ import annotations

import sqlite3
import stat
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from filelock import FileLock
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker
from typer.testing import CliRunner

from blogbrief import cli, constants
from blogbrief.agent import build_root_agent
from blogbrief.content.fetcher import ArticleFetcher, FetchPolicy
from blogbrief.db.engine import create_application_engine
from blogbrief.db.models import Article as ArticleRow
from blogbrief.db.models import Run as RunRow
from blogbrief.db.models import Source as SourceRow
from blogbrief.errors import BlogBriefError
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.llm.fake import FakeLlm
from tests.conftest import create_blogwatcher_database, fake_resolver

runner = CliRunner()

BLOG_URL = "https://blog.example.test/"
POST_URL = "https://blog.example.test/vector-index"

_CONFIG = """
version: 1
interests:
  - retrieval-augmented generation
sources:
  - id: example
    name: Example Engineering
    url: {blog_url}
editorial:
  minimum_relevance: 0.0
  minimum_final_score: 0.0
  fetch_full_text_threshold: 0.0
  minimum_distinct_sources: 1
processing:
  retry_count: 0
  retry_backoff_seconds: 0
llm:
  provider: google
  classification_model: {classification_model}
  summarization_model: gemini-2.5-pro
  synthesis_model: gemini-2.5-pro
paths:
  blogwatcher_binary: {binary}
  blogwatcher_database: {blogwatcher_db}
  application_database: {application_db}
  reports_directory: {reports}
  lock_file: {lock}
"""

ARTICLE_HTML = (
    "<!DOCTYPE html><html><head><title>Vector index</title></head><body><main><article>"
    "<h1>What we learned putting a vector index behind a 40k-document corpus</h1>"
    + "".join(
        f"<p>Paragraph {index}: the team measured retrieval quality against a "
        "forty-thousand document corpus and found that the chunking strategy, not the "
        "embedding model, dominated every result they cared about. The tradeoff is "
        "index size and build time, both of which the post quantifies carefully.</p>"
        for index in range(6)
    )
    + "</article></main></body></html>"
).encode("utf-8")


def fake_binary(tmp_path: Path) -> Path:
    """A no-op stand-in for the BlogWatcher binary.

    The fixture database is pre-seeded, so a scan that exits 0 without doing
    anything is behaviourally identical to a real scan that found nothing new
    -- which is what the pinned binary does on its second run anyway. Using the
    real binary would make these tests skip on a fresh clone (`deployment/bin`
    is gitignored) and would not exercise anything `test_blogwatcher_binary.py`
    does not already cover.
    """
    script = tmp_path / "fake-blogwatcher"
    script.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(0)\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def write_config(tmp_path: Path, *, classification_model: str = "gemini-2.5-pro") -> Path:
    path = tmp_path / "sources.yaml"
    path.write_text(
        _CONFIG.format(
            blog_url=BLOG_URL,
            binary=fake_binary(tmp_path),
            blogwatcher_db=tmp_path / "blogwatcher.db",
            application_db=tmp_path / "blogbrief.db",
            reports=tmp_path / "reports",
            lock=tmp_path / "blogbrief.lock",
            classification_model=classification_model,
        ),
        encoding="utf-8",
    )
    return path


def seed_blogwatcher(tmp_path: Path, *, with_article: bool = True) -> Path:
    """A BlogWatcher database whose blog already matches the YAML source."""
    database = create_blogwatcher_database(
        tmp_path / "blogwatcher.db",
        blogs=[{"id": 1, "name": "Example Engineering", "url": BLOG_URL}],
    )
    if with_article:
        connection = sqlite3.connect(database)
        try:
            # Dated, and inside the default seven-day backfill window: an
            # article with no publication date would additionally have to have
            # been discovered *during this run's scan* (spec 11.4), which a
            # pre-seeded fixture cannot be.
            yesterday = (datetime.now(UTC) - timedelta(days=1)).isoformat()
            connection.execute(
                "INSERT INTO articles (id, blog_id, title, url, published_date, "
                "discovered_date, is_read) VALUES (1, 1, ?, ?, ?, ?, 0)",
                (
                    "What we learned putting a vector index behind a 40k-document corpus",
                    POST_URL,
                    yesterday,
                    yesterday,
                ),
            )
            connection.commit()
        finally:
            connection.close()
    return database


def transport(request: httpx.Request) -> httpx.Response:
    if str(request.url) == POST_URL:
        return httpx.Response(
            200, headers={"content-type": "text/html; charset=utf-8"}, content=ARTICLE_HTML
        )
    return httpx.Response(404)


@pytest.fixture
def offline_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Substitute `cli._build_pipeline` with an offline assembly of the same agent."""

    def build(deps: IngestionDependencies, *, force: bool, since: Any) -> Any:
        return build_root_agent(
            deps=deps,
            model=FakeLlm(),
            fetcher=ArticleFetcher(
                policy=FetchPolicy(retry_count=0, retry_backoff_seconds=0.0),
                transport=httpx.MockTransport(transport),
                resolver=fake_resolver(),
                sleep=lambda seconds: None,
            ),
            force=force,
            since=since,
        )

    monkeypatch.setattr(cli, "_build_pipeline", build)


def runs_in(tmp_path: Path) -> list[RunRow]:
    engine = create_application_engine(tmp_path / "blogbrief.db")
    try:
        with Session(engine) as session:
            return list(session.scalars(select(RunRow)).all())
    finally:
        engine.dispose()


# ---------------------------------------------------------------------------
# The happy path (spec 14.3)
# ---------------------------------------------------------------------------


def test_run_writes_a_report_and_prints_the_specs_summary(
    tmp_path: Path, offline_pipeline: None
) -> None:
    config_path = write_config(tmp_path)
    seed_blogwatcher(tmp_path)

    result = runner.invoke(cli.app, ["run", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_SUCCESS, result.output
    reports = list((tmp_path / "reports").glob("*.md"))
    assert len(reports) == 1
    assert f"Report written: {reports[0]}" in result.stdout
    assert "Sources checked: 1" in result.stdout
    assert "New articles: 1" in result.stdout
    assert "Analyzed: 1" in result.stdout
    assert "Included: 1" in result.stdout
    assert "Failed: 0" in result.stdout

    text = reports[0].read_text(encoding="utf-8")
    assert text.startswith("# Daily Blog Brief — ")
    assert POST_URL in text

    runs = runs_in(tmp_path)
    assert [run.status for run in runs] == [constants.RUN_STATUS_SUCCEEDED]
    assert runs[0].report_path == str(reports[0])
    assert runs[0].selected_count == 1


def test_the_report_filename_is_todays_date(tmp_path: Path, offline_pipeline: None) -> None:
    """Spec 11.15's default path: `reports/YYYY-MM-DD.md`."""
    config_path = write_config(tmp_path)
    seed_blogwatcher(tmp_path)

    runner.invoke(cli.app, ["run", "--config", str(config_path)])

    today = datetime.now(UTC).date().isoformat()
    assert (tmp_path / "reports" / f"{today}.md").exists()


def test_a_second_run_on_the_same_day_rebuilds_the_same_report(
    tmp_path: Path, offline_pipeline: None
) -> None:
    """Spec 15.4 and spec 11.15 through the CLI: the same command, twice.

    Nothing new was discovered, fetched, or summarized -- but the second run
    replaces today's report, so today's report has to be a complete one. The
    article the morning run used is contested again rather than being treated
    as spent, which is what keeps the replacement from demoting the day to the
    next-best set (or, here, to nothing at all).
    """
    config_path = write_config(tmp_path)
    seed_blogwatcher(tmp_path)

    runner.invoke(cli.app, ["run", "--config", str(config_path)])
    second = runner.invoke(cli.app, ["run", "--config", str(config_path)])

    assert second.exit_code == constants.EXIT_SUCCESS, second.output
    assert "Included: 1" in second.stdout
    # Nothing was re-discovered or re-analyzed: only the selection was redone.
    assert "New articles: 0" in second.stdout
    assert "Analyzed: 0" in second.stdout
    assert [run.status for run in runs_in(tmp_path)] == [
        constants.RUN_STATUS_SUCCEEDED,
        constants.RUN_STATUS_SUCCEEDED,
    ]

    reports = list((tmp_path / "reports").glob("*.md"))
    assert len(reports) == 1  # same date, so the second replaced the first
    assert POST_URL in reports[0].read_text(encoding="utf-8")


def test_an_empty_source_list_still_produces_a_report(
    tmp_path: Path, offline_pipeline: None
) -> None:
    """Spec 11.16: nothing to report is a successful run, not a failure."""
    config_path = write_config(tmp_path)
    seed_blogwatcher(tmp_path, with_article=False)

    result = runner.invoke(cli.app, ["run", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_SUCCESS, result.output
    assert "Included: 0" in result.stdout


# ---------------------------------------------------------------------------
# Spec 11.1's preconditions
# ---------------------------------------------------------------------------


def test_a_held_lock_exits_three_with_an_actionable_message(tmp_path: Path) -> None:
    """Spec 11.1: "If another run holds the lock, exit with a nonzero code and
    an actionable message. The MVP MUST NOT queue concurrent runs"."""
    config_path = write_config(tmp_path)
    seed_blogwatcher(tmp_path)

    held = FileLock(str(tmp_path / "blogbrief.lock"), timeout=0)
    held.acquire()
    try:
        result = runner.invoke(cli.app, ["run", "--config", str(config_path)])
    finally:
        held.release()

    assert result.exit_code == constants.EXIT_LOCK_HELD
    assert "another blogbrief run holds" in result.stderr
    # Nothing was started: spec 11.1 puts the lock ahead of the `runs` row.
    assert not (tmp_path / "blogbrief.db").exists()


def test_the_lock_is_released_again_so_a_second_run_can_take_it(
    tmp_path: Path, offline_pipeline: None
) -> None:
    config_path = write_config(tmp_path)
    seed_blogwatcher(tmp_path)

    runner.invoke(cli.app, ["run", "--config", str(config_path)])
    second = runner.invoke(cli.app, ["run", "--config", str(config_path)])

    assert second.exit_code == constants.EXIT_SUCCESS, second.output


def test_an_unresolved_model_placeholder_is_a_provider_failure(tmp_path: Path) -> None:
    """Spec 11.1 step 3. `validate` tolerates these (spec 14.1); `run` cannot."""
    config_path = write_config(tmp_path, classification_model="${BLOGBRIEF_NO_SUCH_VAR}")
    seed_blogwatcher(tmp_path)

    result = runner.invoke(cli.app, ["run", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_PROVIDER_FAILURE
    assert "classification_model" in result.stderr


def test_a_missing_configuration_is_a_configuration_error(tmp_path: Path) -> None:
    result = runner.invoke(cli.app, ["run", "--config", str(tmp_path / "nope.yaml")])

    assert result.exit_code == constants.EXIT_CONFIG_OR_USAGE_ERROR


def test_a_malformed_since_is_a_usage_error(tmp_path: Path) -> None:
    config_path = write_config(tmp_path)
    seed_blogwatcher(tmp_path)

    result = runner.invoke(
        cli.app, ["run", "--config", str(config_path), "--since", "last-tuesday"]
    )

    assert result.exit_code == constants.EXIT_CONFIG_OR_USAGE_ERROR
    assert "--since must be an ISO date" in result.stderr


def test_the_application_database_is_migrated_before_the_run(
    tmp_path: Path, offline_pipeline: None
) -> None:
    """Spec 11.1 step 6: no database exists at all before the command runs."""
    config_path = write_config(tmp_path)
    seed_blogwatcher(tmp_path)
    assert not (tmp_path / "blogbrief.db").exists()

    result = runner.invoke(cli.app, ["run", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_SUCCESS, result.output
    assert (tmp_path / "blogbrief.db").exists()


# ---------------------------------------------------------------------------
# Spec 14.3's `--dry-run` and `--since`
# ---------------------------------------------------------------------------


def test_dry_run_shows_the_plan_and_the_candidate_count_and_writes_no_report(
    tmp_path: Path,
) -> None:
    """Spec 14.3: "validate, show source reconciliation plan, and show candidate
    count without LLM calls, page fetching, state mutation, or report writing"."""
    config_path = write_config(tmp_path)
    seed_blogwatcher(tmp_path)

    result = runner.invoke(cli.app, ["run", "--dry-run", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_SUCCESS, result.output
    assert "Dry run" in result.stdout
    assert "Plan: no changes" in result.stdout
    assert "BlogWatcher articles available: 1" in result.stdout
    assert "Candidates: 1" in result.stdout

    assert not (tmp_path / "reports").exists()
    # Nothing at all was persisted -- not even the `runs` row and the `sources`
    # upsert discovery needed to compute the number that was printed.
    assert runs_in(tmp_path) == []
    engine = create_application_engine(tmp_path / "blogbrief.db")
    try:
        with Session(engine) as session:
            assert session.scalars(select(ArticleRow)).all() == []
            assert session.scalars(select(SourceRow)).all() == []
    finally:
        engine.dispose()


def test_dry_run_does_not_require_a_configured_model(tmp_path: Path) -> None:
    """It makes no provider call, so spec 11.1 step 3 does not apply to it."""
    config_path = write_config(tmp_path, classification_model="${BLOGBRIEF_NO_SUCH_VAR}")
    seed_blogwatcher(tmp_path)

    result = runner.invoke(cli.app, ["run", "--dry-run", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_SUCCESS, result.output


def test_since_restricts_the_candidate_count(tmp_path: Path) -> None:
    config_path = write_config(tmp_path)
    seed_blogwatcher(tmp_path)

    result = runner.invoke(
        cli.app,
        ["run", "--dry-run", "--config", str(config_path), "--since", "2099-01-01"],
    )

    assert result.exit_code == constants.EXIT_SUCCESS, result.output
    assert "Candidates: 0" in result.stdout
    assert "skipped before_since: 1" in result.stdout


# ---------------------------------------------------------------------------
# Failure handling (spec 15.1, 14.5)
# ---------------------------------------------------------------------------


def test_a_failing_pipeline_marks_the_run_failed_and_maps_the_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = write_config(tmp_path)
    seed_blogwatcher(tmp_path)

    class Boom(BlogBriefError):
        exit_code = constants.EXIT_BLOGWATCHER_FAILURE
        error_code = "TEST_PIPELINE_FAILURE"

    def explode(deps: IngestionDependencies, *, force: bool, since: Any) -> Any:
        raise Boom("the pipeline could not be assembled")

    monkeypatch.setattr(cli, "_build_pipeline", explode)

    result = runner.invoke(cli.app, ["run", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_BLOGWATCHER_FAILURE
    runs = runs_in(tmp_path)
    assert [run.status for run in runs] == [constants.RUN_STATUS_FAILED]
    assert runs[0].error_code == "TEST_PIPELINE_FAILURE"
    assert runs[0].completed_at is not None


def test_a_run_that_a_stage_already_failed_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stages record their own failures (spec 15.1); the command's safety net
    must not relabel one that is already closed."""
    config_path = write_config(tmp_path)
    seed_blogwatcher(tmp_path)

    def explode(deps: IngestionDependencies, *, force: bool, since: Any) -> Any:
        from blogbrief.ingestion import runs as run_records

        factory = sessionmaker(bind=deps.session_factory().get_bind())
        with factory() as session:
            run = session.scalars(select(RunRow)).one()
            run_records.finalize_run(
                session,
                run,
                status=constants.RUN_STATUS_FAILED,
                failure=run_records.RunFailure("STAGE_CODE", "the stage failed first"),
            )
            session.commit()
        raise BlogBriefError("something else went wrong afterwards")

    monkeypatch.setattr(cli, "_build_pipeline", explode)

    runner.invoke(cli.app, ["run", "--config", str(config_path)])

    runs = runs_in(tmp_path)
    assert runs[0].error_code == "STAGE_CODE"
