"""BlogBrief process entry point.

`pyproject.toml`'s `[project.scripts]` points `blogbrief` at
`blogbrief.__main__:app`, so the console-script wrapper calls this module's
`app()` directly -- it must therefore be a plain callable, not the Typer
instance itself (that lives in `blogbrief.cli` as `cli_app`).

The spec-14.5 exit-code mapping for `BlogBriefError` is handled once, in
`blogbrief.cli._ExceptionHandlingGroup.invoke`, so it applies uniformly
whether `cli_app` is invoked from here, from `python -m blogbrief`, or from
Typer's `CliRunner` in tests. This module only adds a last-resort catch-all
for genuinely unexpected exceptions, so a bug never prints a raw traceback
to a user in place of a clean nonzero exit.
"""

from __future__ import annotations

import sys

from blogbrief import constants
from blogbrief.cli import app as cli_app
from blogbrief.logging_config import get_logger

_logger = get_logger("main")


def app() -> None:
    try:
        cli_app()
    except SystemExit:
        raise
    except Exception:
        _logger.exception("unexpected failure")
        raise SystemExit(constants.EXIT_OTHER_FAILURE) from None


if __name__ == "__main__":
    sys.exit(app())
