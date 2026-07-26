"""Programmatic Alembic upgrades for the BlogBrief application database
(spec section 11.1 step 6: "Apply BlogBrief database migrations").

`sync` and `run` both need the schema to exist before they can write, and
requiring the operator to remember a separate `alembic upgrade head` would
make the very first `blogbrief sync` on a fresh checkout fail for no good
reason.

Everything here goes through `alembic/env.py`, which is the single place
that resolves the database URL and refuses to ever point at `blogwatcher.db`
(spec 3.4). This module only supplies `BLOGBRIEF_DATABASE_PATH`; it never
constructs a URL itself.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from alembic.config import Config as AlembicConfig

from alembic import command
from blogbrief import constants
from blogbrief.errors import MigrationError
from blogbrief.logging_config import get_logger

_logger = get_logger("db.migrations")

_ALEMBIC_INI = "alembic.ini"


def find_alembic_config() -> Path:
    """Locate `alembic.ini` by walking up from this module.

    Present for a source checkout (the only supported layout for MVP, spec
    20); an installed wheel does not ship migration scripts, so this raises
    rather than silently creating an unversioned schema.
    """
    for directory in Path(__file__).resolve().parents:
        candidate = directory / _ALEMBIC_INI
        if candidate.is_file() and (directory / "alembic").is_dir():
            return candidate

    raise MigrationError(
        f"could not locate {_ALEMBIC_INI}: BlogBrief migrations must be run from a source "
        "checkout. Run `alembic upgrade head` manually against the application database."
    )


@contextmanager
def _database_path_override(database_path: Path) -> Iterator[None]:
    """Point `alembic/env.py` at `database_path` for the duration of a call."""
    previous = os.environ.get(constants.DATABASE_PATH_ENV_VAR)
    os.environ[constants.DATABASE_PATH_ENV_VAR] = str(database_path)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(constants.DATABASE_PATH_ENV_VAR, None)
        else:
            os.environ[constants.DATABASE_PATH_ENV_VAR] = previous


def upgrade_to_head(database_path: str | Path) -> None:
    """Bring the application database at `database_path` up to head.

    Raises:
        MigrationError: if migrations cannot be located or fail to apply
            (spec 15.1: a migration failure fails the whole run).
    """
    path = Path(database_path).expanduser()
    if path.name == "blogwatcher.db":
        raise MigrationError(
            f"refusing to migrate {path}: BlogWatcher owns that database exclusively "
            "(spec 3.4)"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    ini_path = find_alembic_config()

    alembic_config = AlembicConfig(str(ini_path))
    alembic_config.set_main_option("script_location", str(ini_path.parent / "alembic"))

    _logger.debug("applying migrations to %s using %s", path, ini_path)
    with _database_path_override(path):
        try:
            command.upgrade(alembic_config, "head")
        except Exception as exc:  # noqa: BLE001 - Alembic raises a wide variety
            raise MigrationError(f"failed to migrate application database {path}: {exc}") from exc
