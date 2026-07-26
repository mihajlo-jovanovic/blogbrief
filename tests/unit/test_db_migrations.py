"""Regression test for in-process Alembic migrations (spec 11.1 step 6).

`upgrade_to_head` runs inside the application process, so anything
`alembic/env.py` does to the logging configuration happens to the running
application's loggers too.
"""

from __future__ import annotations

import logging
from pathlib import Path

from blogbrief.db.migrations import upgrade_to_head
from blogbrief.logging_config import get_logger


def test_migrations_do_not_disable_application_loggers(tmp_path: Path) -> None:
    """`logging.config.fileConfig` disables existing loggers by default,
    which would silence every `blogbrief.*` logger for the rest of the run
    (spec 16). `alembic/env.py` opts out; this pins that behavior.
    """
    logger = get_logger("ingestion.timestamps")
    assert not logger.disabled

    upgrade_to_head(tmp_path / "blogbrief.db")

    assert not logger.disabled
    assert logger.isEnabledFor(logging.WARNING)
