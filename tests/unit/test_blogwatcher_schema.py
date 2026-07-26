"""Unit tests for `blogbrief.blogwatcher.schema` (spec section 8.3).

Spec 8.3 requires failure messages to name the missing table or column and
the configured BlogWatcher version, so the assertions check the message
content, not just the exception type.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from blogbrief.blogwatcher.schema import validate_blogwatcher_schema
from blogbrief.errors import BlogWatcherSchemaError
from tests.conftest import create_blogwatcher_database


def _version() -> str:
    return "dev"


def test_accepts_a_well_formed_blogwatcher_database(tmp_path: Path) -> None:
    path = create_blogwatcher_database(tmp_path / "blogwatcher.db")

    result = validate_blogwatcher_schema(path, version_resolver=_version)

    assert result.initialized is True


def test_missing_database_file_is_not_an_error(tmp_path: Path) -> None:
    """Spec 11.1 step 5 only requires verification "if the database exists";
    BlogWatcher creates the file itself on its first `add`.
    """
    result = validate_blogwatcher_schema(tmp_path / "not-created-yet.db")

    assert result.initialized is False


@pytest.mark.parametrize("dropped", ["blogs", "articles"])
def test_missing_table_is_named_in_the_error(tmp_path: Path, dropped: str) -> None:
    path = create_blogwatcher_database(tmp_path / "blogwatcher.db")
    connection = sqlite3.connect(path)
    connection.execute(f"DROP TABLE {dropped}")
    connection.commit()
    connection.close()

    with pytest.raises(BlogWatcherSchemaError) as excinfo:
        validate_blogwatcher_schema(path, version_resolver=_version)

    message = excinfo.value.message
    assert "missing required table" in message
    assert dropped in message
    assert "configured BlogWatcher version: dev" in message


def test_missing_column_is_named_in_the_error(tmp_path: Path) -> None:
    path = tmp_path / "blogwatcher.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE blogs (id INTEGER PRIMARY KEY, name TEXT, url TEXT, feed_url TEXT);
        CREATE TABLE articles (
            id INTEGER PRIMARY KEY, blog_id INTEGER, title TEXT, url TEXT,
            published_date TIMESTAMP, discovered_date TIMESTAMP, is_read BOOLEAN
        );
        """
    )
    connection.commit()
    connection.close()

    with pytest.raises(BlogWatcherSchemaError) as excinfo:
        validate_blogwatcher_schema(path, version_resolver=_version)

    message = excinfo.value.message
    assert "missing required column" in message
    assert "blogs.scrape_selector" in message
    assert "blogs.user_agent" in message
    assert "configured BlogWatcher version: dev" in message


def test_unknown_version_degrades_gracefully(tmp_path: Path) -> None:
    """The pinned binary reports a non-semver `dev`, and an unavailable
    binary reports nothing at all -- neither may break error reporting.
    """
    path = create_blogwatcher_database(tmp_path / "blogwatcher.db")
    connection = sqlite3.connect(path)
    connection.execute("DROP TABLE articles")
    connection.commit()
    connection.close()

    with pytest.raises(BlogWatcherSchemaError) as excinfo:
        validate_blogwatcher_schema(path)

    assert "configured BlogWatcher version: unknown" in excinfo.value.message


def test_rejects_the_blogbrief_application_database_by_content(tmp_path: Path) -> None:
    """Detected by the tables it contains, so renaming `blogbrief.db` to
    something innocuous does not get past the check (spec 3.4/8.3).
    """
    disguised = tmp_path / "totally-not-the-app-db.db"
    connection = sqlite3.connect(disguised)
    connection.executescript(
        "CREATE TABLE sources (id TEXT PRIMARY KEY);"
        "CREATE TABLE runs (id TEXT PRIMARY KEY);"
        "CREATE TABLE blogs (id INTEGER PRIMARY KEY);"
    )
    connection.commit()
    connection.close()

    with pytest.raises(BlogWatcherSchemaError) as excinfo:
        validate_blogwatcher_schema(disguised, version_resolver=_version)

    message = excinfo.value.message
    assert "is the BlogBrief application database" in message
    assert "sources" in message


def test_rejects_identical_configured_paths(tmp_path: Path) -> None:
    path = create_blogwatcher_database(tmp_path / "shared.db")

    with pytest.raises(BlogWatcherSchemaError) as excinfo:
        validate_blogwatcher_schema(path, application_database_path=path)

    assert "resolve to the same file" in excinfo.value.message


def test_rejects_paths_that_resolve_to_the_same_file(tmp_path: Path) -> None:
    path = create_blogwatcher_database(tmp_path / "shared.db")
    indirect = tmp_path / "sub" / ".." / "shared.db"
    (tmp_path / "sub").mkdir()

    with pytest.raises(BlogWatcherSchemaError):
        validate_blogwatcher_schema(path, application_database_path=indirect)
