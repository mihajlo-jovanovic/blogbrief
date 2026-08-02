"""Unit tests for `blogbrief.logging_config` (spec section 16).

The subject here is `ensure_logging_configured`, the half of this module that
exists because the deployed container has no startup hook: Agent Engine
unpickles the agent and never imports `deployment/entrypoint.py`, so logging has
to configure itself from inside the pipeline. Until 2026-07-30 nothing did, and
no `blogbrief.*` line reached Cloud Logging at all -- the incident that morning
had uncaught tracebacks and alembic's own console handler and nothing else.

Every test here restores the `blogbrief` logger afterwards. Handlers on a named
logger are process-global, and a test that left one attached would change what
`caplog` sees in every module that runs after it (`propagate = False` is the
reason -- see `tests/unit/test_ingestion_timestamps.py`).
"""

from __future__ import annotations

import io
import logging
from collections.abc import Iterator

import pytest

from blogbrief import logging_config


@pytest.fixture(autouse=True)
def pristine_logger() -> Iterator[logging.Logger]:
    """The `blogbrief` logger, unconfigured, and put back as it was."""
    logger = logging.getLogger(logging_config.ROOT_LOGGER_NAME)
    saved_handlers = list(logger.handlers)
    saved_level = logger.level
    saved_propagate = logger.propagate
    saved_run_id = logging_config.get_run_id()
    logger.handlers.clear()
    logger.propagate = True
    try:
        yield logger
    finally:
        logger.handlers[:] = saved_handlers
        logger.setLevel(saved_level)
        logger.propagate = saved_propagate
        logging_config.set_run_id(saved_run_id)


def test_it_attaches_a_handler_to_an_unconfigured_logger(
    pristine_logger: logging.Logger,
) -> None:
    logging_config.ensure_logging_configured()

    assert len(pristine_logger.handlers) == 1
    assert pristine_logger.level == logging.INFO


def test_calling_it_repeatedly_never_adds_a_second_handler(
    pristine_logger: logging.Logger,
) -> None:
    """Every stage may call it, so no caller can be required to go first."""
    for _ in range(5):
        logging_config.ensure_logging_configured()

    assert len(pristine_logger.handlers) == 1


def test_it_yields_to_a_logger_someone_else_configured(
    pristine_logger: logging.Logger,
) -> None:
    """`blogbrief run --verbose` gets to keep its DEBUG level."""
    logging_config.configure_logging(verbose=True)
    already = list(pristine_logger.handlers)

    logging_config.ensure_logging_configured()

    assert pristine_logger.handlers == already
    assert pristine_logger.level == logging.DEBUG


def test_the_env_var_overrides_the_level(
    pristine_logger: logging.Logger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The only dial a deployed run has -- there is no `--verbose` there."""
    monkeypatch.setenv(logging_config.LOG_LEVEL_ENV_VAR, "debug")

    logging_config.ensure_logging_configured()

    assert pristine_logger.level == logging.DEBUG


@pytest.mark.parametrize("raw", [None, "", "   ", "LOUD", "11"])
def test_an_unusable_level_falls_back_to_info_rather_than_raising(raw: str | None) -> None:
    """A typo in an env var must not stop a scheduled run from starting."""
    assert logging_config.resolve_log_level(raw) == logging.INFO


def test_it_leaves_the_root_logger_and_its_handlers_alone(
    pristine_logger: logging.Logger,
) -> None:
    """`alembic.ini` configures the root logger in-process (`fileConfig` runs
    inside `upgrade_to_head`). Touching it would either duplicate alembic's
    output or silence it, and its INFO lines were the only usable signal during
    the 2026-07-30 incident."""
    root = logging.getLogger()
    before = list(root.handlers)

    logging_config.ensure_logging_configured()

    assert root.handlers == before
    # ...and nothing propagates *up* into them either, which is the same
    # guarantee `configure_logging` makes.
    assert pristine_logger.propagate is False


def test_a_configured_logger_actually_writes_the_lines_it_is_given(
    pristine_logger: logging.Logger,
) -> None:
    """The property the whole exercise is for: an INFO line reaches a stream.

    Asserted against the handler's own output rather than a stand-in, so the
    formatter and the run-ID filter are on the path too -- a handler attached
    with a filter that raises would satisfy any weaker version of this.
    """
    logging_config.ensure_logging_configured()
    handler = pristine_logger.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    written = io.StringIO()
    handler.setStream(written)
    # Set rather than assumed absent: `set_run_id` writes to a `ContextVar`
    # that no test clears, so whichever module ran before this one decides what
    # "no run" would have printed.
    logging_config.set_run_id("run-under-test")

    logging_config.get_logger("sub_agents.state_sync").info("pulled %s", "blogbrief.db")

    line = written.getvalue()
    assert "pulled blogbrief.db" in line
    assert "blogbrief.sub_agents.state_sync" in line
    assert "[run=run-under-test]" in line  # spec 16.1, via the handler's filter
