"""CLI integration tests for `sync` and `sources` (spec sections 14.2/14.4).

The dry-run and `sources` cases run everywhere -- neither needs the
BlogWatcher executable, which is itself a requirement: binary resolution is
lazy precisely so a plan can be printed on a machine without it. The cases
that mutate BlogWatcher state use the real pinned binary and skip when it is
absent.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

from blogbrief import constants
from blogbrief.cli import app as cli_app
from tests.conftest import BLOGWATCHER_BINARY, requires_blogwatcher_binary

runner = CliRunner()

_CONFIG_TEMPLATE = """
version: 1
sources:
  - id: alpha
    name: Alpha
    url: https://alpha.invalid/
    feed_url: https://alpha.invalid/feed.xml
  - id: beta
    name: Beta
    url: https://beta.invalid/posts/
  - id: gamma
    name: Gamma
    url: https://gamma.invalid/
    enabled: false
paths:
  blogwatcher_binary: {binary}
  blogwatcher_database: {blogwatcher_db}
  application_database: {application_db}
"""


def _write_config(tmp_path: Path, *, binary: str | Path = "blogwatcher") -> Path:
    path = tmp_path / "sources.yaml"
    path.write_text(
        _CONFIG_TEMPLATE.format(
            binary=binary,
            blogwatcher_db=tmp_path / "blogwatcher.db",
            application_db=tmp_path / "blogbrief.db",
        ),
        encoding="utf-8",
    )
    return path


def test_sync_dry_run_prints_the_plan_and_changes_nothing(tmp_path: Path) -> None:
    """Spec 8.4: `--dry-run` prints planned additions, removals, and
    replacements without changing BlogWatcher state -- and, here, without
    creating either database.
    """
    config_path = _write_config(tmp_path, binary="a-binary-that-does-not-exist")

    result = runner.invoke(cli_app, ["sync", "--dry-run", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_SUCCESS
    assert "Dry run" in result.stdout
    assert "2 addition(s)" in result.stdout
    assert "add    alpha" in result.stdout
    assert "add    beta" in result.stdout
    # The disabled source is neither added nor listed as a removal.
    assert "gamma" not in result.stdout
    assert not (tmp_path / "blogwatcher.db").exists()
    assert not (tmp_path / "blogbrief.db").exists()


def test_sources_works_without_a_blogwatcher_database(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, binary="a-binary-that-does-not-exist")

    result = runner.invoke(cli_app, ["sources", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_SUCCESS
    assert "ID" in result.stdout
    assert "alpha" in result.stdout
    assert constants.SYNC_STATUS_MISSING in result.stdout
    assert constants.SYNC_STATUS_DISABLED in result.stdout


def test_sync_fails_with_exit_code_four_when_pointed_at_the_application_database(
    tmp_path: Path,
) -> None:
    """A disguised copy of `blogbrief.db` must be refused by content (spec
    3.4/8.3) and mapped to exit code 4 (spec 14.5).
    """
    disguised = tmp_path / "looks-innocent.db"
    connection = sqlite3.connect(disguised)
    connection.executescript(
        "CREATE TABLE sources (id TEXT PRIMARY KEY);CREATE TABLE runs (id TEXT PRIMARY KEY);"
    )
    connection.commit()
    connection.close()

    config_path = tmp_path / "sources.yaml"
    config_path.write_text(
        _CONFIG_TEMPLATE.format(
            binary="blogwatcher",
            blogwatcher_db=disguised,
            application_db=tmp_path / "blogbrief.db",
        ),
        encoding="utf-8",
    )

    result = runner.invoke(cli_app, ["sync", "--dry-run", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_BLOGWATCHER_FAILURE


@requires_blogwatcher_binary
def test_sync_reconciles_blogwatcher_and_the_sources_table(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, binary=BLOGWATCHER_BINARY)

    result = runner.invoke(cli_app, ["sync", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_SUCCESS
    assert "BlogWatcher: 2 added, 0 removed, 0 replaced, 0 unchanged." in result.stdout
    # Spec 11.2: all configured sources are recorded, disabled ones included.
    assert "3 inserted" in result.stdout

    connection = sqlite3.connect(tmp_path / "blogbrief.db")
    try:
        rows = connection.execute(
            "SELECT id, canonical_url, enabled FROM sources ORDER BY id"
        ).fetchall()
    finally:
        connection.close()

    assert rows == [
        ("alpha", "https://alpha.invalid/", 1),
        ("beta", "https://beta.invalid/posts/", 1),
        ("gamma", "https://gamma.invalid/", 0),
    ]


@requires_blogwatcher_binary
def test_sync_is_idempotent(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, binary=BLOGWATCHER_BINARY)
    runner.invoke(cli_app, ["sync", "--config", str(config_path)])

    result = runner.invoke(cli_app, ["sync", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_SUCCESS
    assert "no changes" in result.stdout
    assert "BlogWatcher: 0 added, 0 removed, 0 replaced, 2 unchanged." in result.stdout


@requires_blogwatcher_binary
def test_sources_reports_synced_state_after_sync(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, binary=BLOGWATCHER_BINARY)
    runner.invoke(cli_app, ["sync", "--config", str(config_path)])

    result = runner.invoke(cli_app, ["sources", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_SUCCESS
    lines = {line.split()[0]: line for line in result.stdout.splitlines() if line.strip()}
    assert constants.SYNC_STATUS_SYNCED in lines["alpha"]
    assert constants.SYNC_STATUS_SYNCED in lines["beta"]
    assert constants.SYNC_STATUS_DISABLED in lines["gamma"]


@requires_blogwatcher_binary
def test_sync_applies_a_rename_as_a_replacement(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, binary=BLOGWATCHER_BINARY)
    runner.invoke(cli_app, ["sync", "--config", str(config_path)])
    config_path.write_text(
        config_path.read_text(encoding="utf-8").replace("name: Alpha", "name: Alpha Renamed"),
        encoding="utf-8",
    )

    result = runner.invoke(cli_app, ["sync", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_SUCCESS
    assert "1 replacement(s)" in result.stdout
    assert "BlogWatcher: 0 added, 0 removed, 1 replaced" in result.stdout


@requires_blogwatcher_binary
def test_dry_run_after_a_real_sync_reports_no_changes_and_writes_nothing(
    tmp_path: Path,
) -> None:
    config_path = _write_config(tmp_path, binary=BLOGWATCHER_BINARY)
    runner.invoke(cli_app, ["sync", "--config", str(config_path)])
    blogwatcher_db = tmp_path / "blogwatcher.db"
    before = blogwatcher_db.read_bytes()

    result = runner.invoke(cli_app, ["sync", "--dry-run", "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_SUCCESS
    assert "no changes" in result.stdout
    assert blogwatcher_db.read_bytes() == before


@pytest.mark.parametrize("command", ["sync", "sources"])
@requires_blogwatcher_binary
def test_commands_reject_an_invalid_configuration_before_touching_blogwatcher(
    tmp_path: Path, command: str
) -> None:
    """Spec 7.4: validation fails before any external process."""
    config_path = tmp_path / "sources.yaml"
    config_path.write_text("version: 99\n", encoding="utf-8")

    result = runner.invoke(cli_app, [command, "--config", str(config_path)])

    assert result.exit_code == constants.EXIT_CONFIG_OR_USAGE_ERROR
    assert not (tmp_path / "blogwatcher.db").exists()
