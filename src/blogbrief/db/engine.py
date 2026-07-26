"""SQLite engine factory for the BlogBrief application database.

Per spec section 9.1, the BlogBrief database MUST run in WAL mode with
SQLite foreign keys enabled. This module only ever constructs engines for
`blogbrief.db` (the application database); `blogwatcher.db` is read
elsewhere, read-only, and never through this factory (spec 3.4).
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import Engine, create_engine, event


def _enable_sqlite_pragmas(dbapi_connection, connection_record) -> None:  # noqa: ANN001
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.close()


def create_application_engine(database_path: str | Path, *, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine for the BlogBrief application database.

    Ensures the parent directory exists, enables SQLite foreign key
    enforcement, and enables WAL mode on every new connection.
    """
    database_path = Path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(f"sqlite:///{database_path}", echo=echo, future=True)
    event.listen(engine, "connect", _enable_sqlite_pragmas)
    return engine
