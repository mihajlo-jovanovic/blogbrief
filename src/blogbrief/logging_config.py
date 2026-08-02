"""Human-readable, run-id-aware logging setup (spec section 16).

Every log line should carry the current run ID in structured context when
one is active (spec 16.1). Since most of the pipeline that generates run IDs
lands in later milestones, this module exposes a small context mechanism
now so later code has a stable place to plug into.

### Two entry points, because the deployed container has no `main()`

`configure_logging` is what a *program* calls: `blogbrief <command>` knows
whether `--verbose` was passed and owns the process, so it configures once, up
front, and replaces whatever was there.

`ensure_logging_configured` is what the *deployed pipeline* calls, and it exists
because there is nowhere in Agent Engine to put the first kind of call. The
container unpickles the agent object; it never imports `deployment/entrypoint.py`
and never runs a startup hook, so anything configured at packaging time is
either frozen into the pickle or simply never runs (M7's lesson, learned twice
-- see `LazySessionFactory` and `BLOGBRIEF_BW_BINARY`). The result, until
2026-07-30, was that **no `blogbrief.*` log line ever reached Cloud Logging**:
the only BlogBrief output in that day's incident was uncaught tracebacks on
stderr, and alembic's INFO lines showed up only because `alembic.ini` brings its
own console handler. So logging is configured at first *use*, from inside a code
path the unpickled agent provably executes.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from contextvars import ContextVar
from typing import Any

_run_id_var: ContextVar[str | None] = ContextVar("run_id", default=None)

REDACTED = "***REDACTED***"

# Matches `<secret-ish name><separator><value>` in free-form text: subprocess
# output, command lines, and URL query strings all share that shape, so one
# pattern covers spec 16.3's "API keys / authorization headers / cookies" and
# its "query parameter values SHOULD be redacted when they appear token-like".
_SECRETISH_ASSIGNMENT = re.compile(
    r"(?i)\b([A-Za-z0-9_.-]*(?:api[_-]?key|secret|token|password|passwd|authorization|cookie|"
    r"credential|access[_-]?key)[A-Za-z0-9_.-]*)(\s*[=:]\s*|=)([^\s&\"']+)"
)


def redact_secrets(text: str) -> str:
    """Replace secret-looking values in `text` with a fixed marker (spec 16.3).

    Deliberately pattern-based rather than allowlist-based: the text being
    redacted is external process output whose contents BlogBrief does not
    control, so the conservative option is to redact anything shaped like a
    credential assignment.
    """
    return _SECRETISH_ASSIGNMENT.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)


def set_run_id(run_id: str | None) -> None:
    """Set the run ID to be included in subsequent log records."""
    _run_id_var.set(run_id)


def get_run_id() -> str | None:
    return _run_id_var.get()


class _RunIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = get_run_id() or "-"
        return True


_LOG_FORMAT = "%(asctime)s %(levelname)-8s [run=%(run_id)s] %(name)s: %(message)s"

#: The name of the one logger this module owns. Everything BlogBrief logs is a
#: descendant of it (`get_logger` guarantees that), and nothing else in the
#: process is -- which is what lets both functions below configure application
#: logging without touching the root logger, alembic's, or SQLAlchemy's.
ROOT_LOGGER_NAME = "blogbrief"

#: Overrides the level `ensure_logging_configured` picks. A level *name*
#: (`DEBUG`, `INFO`, `WARNING`, ...), case-insensitive. Exists because the
#: deployed runtime has no `--verbose` flag: env vars are the only dial the
#: Agent Engine deployment exposes, and turning DEBUG on for one bad morning
#: should not require a redeploy of the agent.
LOG_LEVEL_ENV_VAR = "BLOGBRIEF_LOG_LEVEL"

DEFAULT_LOG_LEVEL = logging.INFO


def _make_handler() -> logging.StreamHandler[Any]:
    """A stream handler in this application's format, with the run-ID filter."""
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    handler.addFilter(_RunIdFilter())
    return handler


def resolve_log_level(raw: str | None) -> int:
    """`BLOGBRIEF_LOG_LEVEL`'s value as a level number.

    Unset, blank, or unrecognized all fall back to INFO rather than raising: a
    typo in an environment variable is not a reason for a scheduled run to
    refuse to start, and the fallback is the level it would have used anyway.
    """
    if raw is None or not raw.strip():
        return DEFAULT_LOG_LEVEL
    return logging.getLevelNamesMapping().get(raw.strip().upper(), DEFAULT_LOG_LEVEL)


def configure_logging(*, verbose: bool = False) -> None:
    """Configure human-readable logging for the whole application.

    Idempotent: safe to call multiple times (e.g. once per CLI invocation)
    without duplicating handlers.
    """
    root = logging.getLogger(ROOT_LOGGER_NAME)
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    root.propagate = False

    for existing in list(root.handlers):
        root.removeHandler(existing)

    root.addHandler(_make_handler())


def ensure_logging_configured() -> None:
    """Give `blogbrief.*` somewhere to log, if nobody already has.

    Called from inside the running pipeline rather than from a startup hook --
    see the module docstring for why the deployed container has no startup hook
    to call it from. Three properties make that safe to do from several places
    at once:

    - **Idempotent.** The presence of a handler on the `blogbrief` logger is
      the whole test. A second, tenth, or per-stage call adds nothing, so no
      caller needs to know whether it is the first.
    - **It yields to whoever got there first.** `blogbrief run` calls
      `configure_logging` with the user's `--verbose`, and this must not undo
      that. Only a completely unconfigured logger is touched.
    - **It touches exactly one logger.** Not the root logger, so `alembic.ini`'s
      console handler (which is the only reason alembic's INFO lines were
      visible during the 2026-07-30 incident) and SQLAlchemy's configuration
      are left alone. `propagate = False` for the same reason in reverse: with
      alembic's `fileConfig` having put a handler on the *root* logger
      in-process, propagation would print every BlogBrief record twice.
    """
    root = logging.getLogger(ROOT_LOGGER_NAME)
    if root.handlers:
        return
    root.setLevel(resolve_log_level(os.environ.get(LOG_LEVEL_ENV_VAR)))
    root.propagate = False
    root.addHandler(_make_handler())


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"blogbrief.{name}")
