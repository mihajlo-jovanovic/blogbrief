"""Startup validation of the BlogWatcher SQLite schema (spec section 8.3).

Spec 8.3 requires checking, before anything reads the database, that:
tables `blogs` and `articles` exist; all required columns exist; the
database can be read; and the configured file is *not* the BlogBrief
application database. Failure messages must name the missing table or
column and the configured BlogWatcher version.

The BlogBrief-application-database check is the one with teeth: pointing
`paths.blogwatcher_database` at `blogbrief.db` would make BlogWatcher's
`add`/`remove` write to BlogBrief's own store, violating spec 3.4's
separation. It is detected by content (the presence of BlogBrief tables),
not by filename, so a renamed copy is caught too.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from blogbrief import constants
from blogbrief.blogwatcher.repository import BlogWatcherRepository
from blogbrief.errors import BlogWatcherError, BlogWatcherSchemaError

# Exactly the columns spec 8.3's query selects. Kept closed on purpose: an
# extra required column here would reject BlogWatcher builds that the spec
# considers compatible.
REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "blogs": ("id", "name", "url", "feed_url", "scrape_selector", "user_agent"),
    "articles": (
        "id",
        "blog_id",
        "title",
        "url",
        "published_date",
        "discovered_date",
        "is_read",
    ),
}

# Tables that only ever exist in BlogBrief's own database (spec 9.2). Seeing
# any of them in the configured BlogWatcher database means the two paths
# have been crossed.
_BLOGBRIEF_MARKER_TABLES: frozenset[str] = frozenset({"sources", "runs", "article_scores"})


@dataclass(frozen=True)
class SchemaCheckResult:
    """Outcome of a schema check.

    `initialized` is False when the database file does not exist yet, which
    is the normal state before the first `blogwatcher add` and therefore not
    an error.
    """

    database_path: Path
    initialized: bool


def validate_blogwatcher_schema(
    database_path: str | Path,
    *,
    application_database_path: str | Path | None = None,
    version_resolver: Callable[[], str] | None = None,
) -> SchemaCheckResult:
    """Validate the BlogWatcher database at `database_path` (spec 8.3).

    Args:
        database_path: `paths.blogwatcher_database`.
        application_database_path: `paths.application_database`, compared so
            the two can never be the same file (spec 3.4/8.3).
        version_resolver: Called only when a failure message is being built,
            so a healthy run never pays for a `blogwatcher --version`
            subprocess. Defaults to reporting the version as unknown.

    Raises:
        BlogWatcherSchemaError: on any spec 8.3 incompatibility.
        BlogWatcherError: if the file exists but cannot be opened at all.
    """
    path = Path(database_path).expanduser()

    if application_database_path is not None:
        _reject_application_database_path(path, Path(application_database_path).expanduser())

    repository = BlogWatcherRepository(path)
    if not repository.exists():
        # Nothing to validate yet: BlogWatcher creates the file and its
        # schema on its first `add`/`scan`. Spec 11.1 step 5 likewise only
        # requires compatibility to be verified "if the database exists".
        return SchemaCheckResult(database_path=path, initialized=False)

    resolve_version = version_resolver or (lambda: constants.UNKNOWN_BLOGWATCHER_VERSION)

    with repository.connect() as connection:
        try:
            table_names = {
                str(row["name"])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
        except sqlite3.DatabaseError as exc:
            raise BlogWatcherSchemaError(
                _message(
                    f"could not read the schema of BlogWatcher database {path}: {exc}",
                    resolve_version,
                )
            ) from exc

        crossed = sorted(_BLOGBRIEF_MARKER_TABLES & table_names)
        if crossed:
            raise BlogWatcherSchemaError(
                _message(
                    f"the configured BlogWatcher database {path} is the BlogBrief "
                    f"application database (it contains BlogBrief tables: "
                    f"{', '.join(crossed)}). BlogWatcher and BlogBrief must use separate "
                    "SQLite databases (spec 3.4); point paths.blogwatcher_database at a "
                    "different file",
                    resolve_version,
                )
            )

        missing_tables = [table for table in REQUIRED_COLUMNS if table not in table_names]
        if missing_tables:
            raise BlogWatcherSchemaError(
                _message(
                    f"BlogWatcher database {path} is missing required "
                    f"table{'' if len(missing_tables) == 1 else 's'}: "
                    f"{', '.join(sorted(missing_tables))}",
                    resolve_version,
                )
            )

        missing_columns: list[str] = []
        for table, columns in REQUIRED_COLUMNS.items():
            present = {
                str(row["name"])
                for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
            }
            missing_columns.extend(
                f"{table}.{column}" for column in columns if column not in present
            )

        if missing_columns:
            raise BlogWatcherSchemaError(
                _message(
                    f"BlogWatcher database {path} is missing required "
                    f"column{'' if len(missing_columns) == 1 else 's'}: "
                    f"{', '.join(sorted(missing_columns))}",
                    resolve_version,
                )
            )

    return SchemaCheckResult(database_path=path, initialized=True)


def _reject_application_database_path(
    blogwatcher_path: Path, application_path: Path
) -> None:
    """Fail when both configured paths name the same file.

    Compared after resolution so a relative path, a symlink, or `./data/../
    data/x.db` cannot slip past; falls back to the unresolved paths when the
    files do not exist yet.
    """
    try:
        same = blogwatcher_path.resolve() == application_path.resolve()
    except OSError:  # pragma: no cover - only on exotic filesystem errors
        same = blogwatcher_path == application_path

    if same:
        raise BlogWatcherSchemaError(
            "paths.blogwatcher_database and paths.application_database resolve to the "
            f"same file ({blogwatcher_path}); BlogWatcher and BlogBrief must use "
            "separate SQLite databases (spec 3.4)"
        )


def _message(detail: str, resolve_version: Callable[[], str]) -> str:
    """Append the configured BlogWatcher version, as spec 8.3 requires.

    The version is whatever the binary prints. The pinned build reports
    `dev` rather than a semver string, so it is never parsed -- only quoted.
    """
    try:
        version = resolve_version()
    except BlogWatcherError:
        version = constants.UNKNOWN_BLOGWATCHER_VERSION
    return f"{detail} (configured BlogWatcher version: {version})"
