"""Alembic environment for the BlogBrief *application* database only.

CRITICAL (spec section 3.4): BlogWatcher and BlogBrief use separate SQLite
databases, and `blogwatcher.db` is owned exclusively by BlogWatcher. This
file MUST NEVER be pointed at it. To make that structurally hard rather than
just documented:

- The database URL is never hardcoded here. It comes from either the
  `BLOGBRIEF_DATABASE_PATH` environment variable (a raw filesystem path,
  mirroring `paths.application_database`; intended for scratch/test
  databases that don't need a full YAML config) or, failing that, from
  `paths.application_database` in the BlogBrief config resolved the normal
  way (`BLOGBRIEF_CONFIG` env var, else the default path -- `alembic` has no
  `--config` flag of its own, per spec 7.1's CLI-flag precedence tier not
  applying here).
- `_resolve_database_url` refuses to proceed (raises `MigrationError`, spec
  14.5 exit code 5) if the resolved path's filename is `blogwatcher.db`.

`target_metadata` is `blogbrief.db.models.Base.metadata` so `alembic revision
--autogenerate` diffs against the real ORM models.
"""

from __future__ import annotations

import os
from logging.config import fileConfig
from pathlib import Path

from sqlalchemy import engine_from_config, pool

from alembic import context
from blogbrief import constants
from blogbrief.config import load_config, resolve_config_path
from blogbrief.db.models import Base
from blogbrief.errors import MigrationError

# This is the Alembic Config object, which provides access to values within
# the .ini file in use.
config = context.config

# Interpret the config file for Python logging. This line sets up loggers.
#
# `disable_existing_loggers=False` is load-bearing, not cosmetic: migrations
# are applied *inside* a running process (`db.migrations.upgrade_to_head`,
# spec 11.1 step 6), and `fileConfig`'s default would disable every logger
# that already exists but is not named in `alembic.ini` -- which is all of
# `blogbrief.*`. Without this, everything logged after the migration step
# (the entire pipeline, spec 16) would silently vanish.
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _resolve_database_url() -> str:
    """Determine the BlogBrief application database URL, refusing to ever
    resolve to `blogwatcher.db` (spec 3.4).
    """
    override = os.environ.get(constants.DATABASE_PATH_ENV_VAR)
    if override:
        database_path = Path(override)
    else:
        blogbrief_config = load_config(resolve_config_path(None))
        database_path = Path(blogbrief_config.paths.application_database)

    if database_path.name == "blogwatcher.db":
        raise MigrationError(
            "refusing to run Alembic against blogwatcher.db: BlogWatcher owns that "
            "database exclusively (spec 3.4). Point BLOGBRIEF_DATABASE_PATH or "
            "paths.application_database at blogbrief.db instead."
        )

    return f"sqlite:///{database_path}"


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (emits SQL without a live DB-API connection)."""
    context.configure(
        url=_resolve_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode (against a live DB-API connection)."""
    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = _resolve_database_url()
    connectable = engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
