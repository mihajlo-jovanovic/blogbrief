"""Read-only queries against `blogwatcher.db` (spec section 8.3).

Spec 3.4 gives BlogWatcher exclusive ownership of this database: BlogBrief
may read it after the BlogWatcher process exits, but MUST NOT modify it.
That is enforced structurally rather than by convention -- every connection
opened here uses the SQLite `file:...?mode=ro` URI plus `PRAGMA query_only`,
so a stray `INSERT` fails at the driver rather than silently corrupting
another tool's state.

Timestamp columns are returned as the raw strings BlogWatcher wrote. Parsing
them into `datetime` belongs to candidate discovery (spec 11.4), which is
where the semantics of `published_date` vs `discovered_date` actually
matter; keeping the repository lossless avoids guessing at a format here.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from blogbrief.errors import BlogWatcherError

# Spec 8.3's join, verbatim in shape: the article columns plus the joined
# blog columns the pipeline needs to attribute an article to a source.
_ARTICLES_QUERY = """
SELECT
    a.id,
    a.blog_id,
    b.name AS blog_name,
    b.url AS blog_url,
    b.feed_url,
    b.scrape_selector,
    b.user_agent,
    a.title,
    a.url,
    a.published_date,
    a.discovered_date,
    a.is_read
FROM articles a
JOIN blogs b ON b.id = a.blog_id
"""

_BLOG_COLUMNS = ("id", "name", "url", "feed_url", "scrape_selector", "user_agent")

# Not part of spec 8.3's required column set, so it is queried only when
# present; `blogbrief sources` reports it as "last BlogWatcher scan time,
# when available" (spec 14.4).
_LAST_SCANNED_COLUMN = "last_scanned"


@dataclass(frozen=True)
class BlogWatcherBlog:
    """One row of BlogWatcher's `blogs` table."""

    id: int
    name: str
    url: str
    feed_url: str | None
    scrape_selector: str | None
    user_agent: str | None
    last_scanned: str | None


@dataclass(frozen=True)
class BlogWatcherArticle:
    """One row of spec 8.3's article/blog join."""

    id: int
    blog_id: int
    blog_name: str
    blog_url: str
    feed_url: str | None
    scrape_selector: str | None
    user_agent: str | None
    title: str
    url: str
    published_date: str | None
    discovered_date: str | None
    is_read: bool


def _text_or_none(value: object) -> str | None:
    """Normalize BlogWatcher's empty-string-vs-NULL inconsistency.

    The Go CLI writes `''` for unset optional flags on some paths and `NULL`
    on others; treating both as "unset" keeps reconciliation (spec 8.4) from
    seeing a phantom change on every sync.
    """
    if value is None:
        return None
    text = str(value).strip()
    return text or None


class BlogWatcherRepository:
    """Read-only accessor for a BlogWatcher SQLite database."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path).expanduser()

    def exists(self) -> bool:
        """Whether the database file is present.

        A missing file is normal before the first `blogwatcher add`, so
        callers treat it as "no sources yet" rather than an error.
        """
        return self.database_path.is_file()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a genuinely read-only connection (spec 3.4)."""
        resolved = self.database_path.resolve()
        uri = f"{resolved.as_uri()}?mode=ro"
        try:
            connection = sqlite3.connect(uri, uri=True)
        except sqlite3.Error as exc:
            raise BlogWatcherError(
                f"could not open BlogWatcher database {resolved} read-only: {exc}"
            ) from exc

        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only = ON")
            yield connection
        except sqlite3.Error as exc:
            raise BlogWatcherError(
                f"error reading BlogWatcher database {resolved}: {exc}"
            ) from exc
        finally:
            connection.close()

    def list_sources(self) -> list[BlogWatcherBlog]:
        """Return the blogs BlogWatcher currently tracks (spec 8.4 step 2)."""
        if not self.exists():
            return []

        with self.connect() as connection:
            has_last_scanned = _has_column(connection, "blogs", _LAST_SCANNED_COLUMN)
            columns = list(_BLOG_COLUMNS)
            if has_last_scanned:
                columns.append(_LAST_SCANNED_COLUMN)
            selected = ", ".join(f"b.{column}" for column in columns)
            rows = connection.execute(
                f"SELECT {selected} FROM blogs b ORDER BY b.id"  # noqa: S608 - fixed identifiers
            ).fetchall()

        return [
            BlogWatcherBlog(
                id=int(row["id"]),
                name=str(row["name"]),
                url=str(row["url"]),
                feed_url=_text_or_none(row["feed_url"]),
                scrape_selector=_text_or_none(row["scrape_selector"]),
                user_agent=_text_or_none(row["user_agent"]),
                last_scanned=_text_or_none(row[_LAST_SCANNED_COLUMN]) if has_last_scanned else None,
            )
            for row in rows
        ]

    def list_articles(self) -> list[BlogWatcherArticle]:
        """Return every known article joined to its blog (spec 8.3)."""
        if not self.exists():
            return []

        with self.connect() as connection:
            rows = connection.execute(_ARTICLES_QUERY).fetchall()

        return [
            BlogWatcherArticle(
                id=int(row["id"]),
                blog_id=int(row["blog_id"]),
                blog_name=str(row["blog_name"]),
                blog_url=str(row["blog_url"]),
                feed_url=_text_or_none(row["feed_url"]),
                scrape_selector=_text_or_none(row["scrape_selector"]),
                user_agent=_text_or_none(row["user_agent"]),
                title=str(row["title"]),
                url=str(row["url"]),
                published_date=_text_or_none(row["published_date"]),
                discovered_date=_text_or_none(row["discovered_date"]),
                is_read=bool(row["is_read"]),
            )
            for row in rows
        ]


def _has_column(connection: sqlite3.Connection, table: str, column: str) -> bool:
    rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
    return any(str(row["name"]) == column for row in rows)
