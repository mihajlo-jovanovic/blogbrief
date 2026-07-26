"""Unit tests for `blogbrief.db.engine` (spec section 9.1: WAL mode and
foreign-key enforcement for the BlogBrief application database).
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import text

from blogbrief.db.engine import create_application_engine


def test_engine_enables_foreign_keys_and_wal(tmp_path: Path) -> None:
    engine = create_application_engine(tmp_path / "nested" / "blogbrief.db")

    with engine.connect() as connection:
        foreign_keys = connection.execute(text("PRAGMA foreign_keys")).scalar()
        journal_mode = connection.execute(text("PRAGMA journal_mode")).scalar()

    assert foreign_keys == 1
    assert journal_mode == "wal"


def test_engine_creates_parent_directory(tmp_path: Path) -> None:
    database_path = tmp_path / "does" / "not" / "exist" / "blogbrief.db"
    assert not database_path.parent.exists()

    create_application_engine(database_path)

    assert database_path.parent.exists()


def test_engine_pragmas_apply_to_every_new_connection(tmp_path: Path) -> None:
    engine = create_application_engine(tmp_path / "blogbrief.db")

    for _ in range(2):
        with engine.connect() as connection:
            assert connection.execute(text("PRAGMA foreign_keys")).scalar() == 1
