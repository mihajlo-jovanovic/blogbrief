"""Unit tests for `blogbrief.blogwatcher.repository` (spec sections 3.4/8.3).

The load-bearing test here is the read-only one: spec 3.4 gives BlogWatcher
exclusive ownership of its database, so a write attempted through this
repository must fail at the SQLite driver rather than succeed quietly.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from blogbrief.blogwatcher.repository import BlogWatcherRepository
from blogbrief.errors import BlogWatcherError

_BLOGS = [
    {
        "id": 1,
        "name": "Alpha",
        "url": "https://alpha.example/",
        "feed_url": "https://alpha.example/feed.xml",
        "last_scanned": "2026-07-25 09:00:00",
    },
    {
        "id": 2,
        "name": "Beta",
        "url": "https://beta.example/posts/",
        "scrape_selector": "",
        "user_agent": "",
    },
]

_ARTICLES = [
    {
        "id": 10,
        "blog_id": 1,
        "title": "First post",
        "url": "https://alpha.example/first",
        "published_date": "2026-07-24 12:00:00",
        "discovered_date": "2026-07-25 09:00:00",
        "is_read": 0,
    },
    {
        "id": 11,
        "blog_id": 2,
        "title": "Another post",
        "url": "https://beta.example/posts/another",
        "is_read": 1,
    },
]


def test_list_sources_returns_blogs(blogwatcher_db_factory: Callable[..., Path]) -> None:
    repository = BlogWatcherRepository(blogwatcher_db_factory(blogs=_BLOGS))

    blogs = repository.list_sources()

    assert [blog.name for blog in blogs] == ["Alpha", "Beta"]
    assert blogs[0].feed_url == "https://alpha.example/feed.xml"
    assert blogs[0].last_scanned == "2026-07-25 09:00:00"


def test_empty_strings_are_normalized_to_none(
    blogwatcher_db_factory: Callable[..., Path],
) -> None:
    """BlogWatcher writes `''` for some unset flags; treating that as a value
    would make reconciliation see a phantom change on every sync.
    """
    repository = BlogWatcherRepository(blogwatcher_db_factory(blogs=_BLOGS))

    beta = repository.list_sources()[1]

    assert beta.scrape_selector is None
    assert beta.user_agent is None


def test_list_articles_joins_blog_columns(blogwatcher_db_factory: Callable[..., Path]) -> None:
    """Spec 8.3's join: article columns plus the owning blog's settings."""
    repository = BlogWatcherRepository(blogwatcher_db_factory(blogs=_BLOGS, articles=_ARTICLES))

    articles = {article.id: article for article in repository.list_articles()}

    assert articles[10].blog_name == "Alpha"
    assert articles[10].blog_url == "https://alpha.example/"
    assert articles[10].feed_url == "https://alpha.example/feed.xml"
    assert articles[10].published_date == "2026-07-24 12:00:00"
    assert articles[10].is_read is False
    assert articles[11].is_read is True


def test_missing_database_reads_as_empty(tmp_path: Path) -> None:
    repository = BlogWatcherRepository(tmp_path / "never-created.db")

    assert repository.exists() is False
    assert repository.list_sources() == []
    assert repository.list_articles() == []


def test_connection_is_genuinely_read_only(
    blogwatcher_db_factory: Callable[..., Path],
) -> None:
    """Spec 3.4: BlogBrief MUST NOT modify BlogWatcher's database."""
    repository = BlogWatcherRepository(blogwatcher_db_factory(blogs=_BLOGS))

    with repository.connect() as connection:
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("DELETE FROM articles")
        with pytest.raises(sqlite3.OperationalError):
            connection.execute(
                "INSERT INTO blogs (id, name, url) VALUES (99, 'X', 'https://x.example/')"
            )
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("DROP TABLE blogs")


def test_read_only_connection_leaves_the_database_untouched(
    blogwatcher_db_factory: Callable[..., Path],
) -> None:
    path = blogwatcher_db_factory(blogs=_BLOGS)
    before = path.read_bytes()

    repository = BlogWatcherRepository(path)
    repository.list_sources()
    repository.list_articles()

    assert path.read_bytes() == before


def test_unreadable_database_raises_typed_error(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"this is definitely not a SQLite file")
    repository = BlogWatcherRepository(corrupt)

    with pytest.raises(BlogWatcherError):
        repository.list_sources()
