"""Human-readable, run-id-aware logging setup (spec section 16).

Every log line should carry the current run ID in structured context when
one is active (spec 16.1). Since most of the pipeline that generates run IDs
lands in later milestones, this module exposes a small context mechanism
now so later code has a stable place to plug into.
"""

from __future__ import annotations

import logging
import re
import sys
from contextvars import ContextVar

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


def configure_logging(*, verbose: bool = False) -> None:
    """Configure human-readable logging for the whole application.

    Idempotent: safe to call multiple times (e.g. once per CLI invocation)
    without duplicating handlers.
    """
    root = logging.getLogger("blogbrief")
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    root.propagate = False

    for existing in list(root.handlers):
        root.removeHandler(existing)

    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    handler.addFilter(_RunIdFilter())
    root.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"blogbrief.{name}")
