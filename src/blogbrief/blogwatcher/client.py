"""Subprocess adapter for the BlogWatcher executable (spec section 8.1/8.2).

Spec 8.1 fixes the operating model: resolve the binary from configuration,
invoke it without a shell, set `BLOGWATCHER_DB`, capture stdout/stderr/exit
code/duration, impose a configurable timeout, redact secrets from logs, and
raise typed application errors.

Only the three commands spec 8.2 lists are exposed. `blogwatcher articles`
is deliberately absent: spec 8.2 forbids parsing its colored human output,
and articles are read from SQLite instead (spec 8.3). Scan output is
captured for diagnostics only -- spec 8.6 says BlogBrief MUST NOT depend on
parsing it, so nothing here interprets it.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from blogbrief import constants
from blogbrief.blogwatcher.repository import BlogWatcherArticle, BlogWatcherRepository
from blogbrief.errors import BlogWatcherError, BlogWatcherProcessError
from blogbrief.logging_config import get_logger, redact_secrets

_logger = get_logger("blogwatcher.client")


def _ensure_executable(path: Path) -> bool:
    """True if `path` is an executable file, restoring the exec bit if it can.

    The `extra_packages` tarball does not reliably preserve the exec bit (M0's
    finding), and the entrypoint's chmod-at-import never runs when the agent
    arrives by unpickling instead of import -- so the restore has to live
    here, at the moment of use.
    """
    if not path.is_file():
        return False
    if not os.access(path, os.X_OK):
        try:
            mode = path.stat().st_mode
            path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            return False
    return os.access(path, os.X_OK)


def _bounded_tail(text: str, limit: int = constants.MAX_CAPTURED_OUTPUT_CHARS) -> str:
    """Keep the final `limit` characters (spec 11.3: retain the final portion)."""
    if len(text) <= limit:
        return text
    return f"...[truncated {len(text) - limit} characters]...\n{text[-limit:]}"


@dataclass(frozen=True)
class CommandResult:
    """Everything spec 8.1 requires the adapter to capture about one invocation.

    `command` holds the argv already redacted, so it is safe to log or store
    verbatim.
    """

    command: tuple[str, ...]
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float


@runtime_checkable
class IngestionAdapter(Protocol):
    """What the pipeline needs from an article-ingestion backend (spec 3.3).

    Spec 3.3 requires BlogWatcher to be replaceable, so the pipeline depends
    on this protocol rather than on `BlogWatcherClient` directly. A
    pure-Python `feedparser` implementation would satisfy it by fetching
    each configured feed in `scan` and returning the accumulated items from
    `list_articles`; no such implementation exists yet, and none is needed
    while the pinned binary is the only backend.

    Note what is *not* here: source reconciliation (spec 8.4). That exists
    only because BlogWatcher keeps its own mutable source list; a backend
    driven straight from the YAML configuration has nothing to reconcile.
    """

    def scan(self, *, workers: int | None = ..., timeout_seconds: int | None = ...) -> object:
        """Discover new articles for every tracked source."""

    def list_articles(self) -> list[BlogWatcherArticle]:
        """Return every article the backend currently knows about."""


class BlogWatcherClient:
    """Invokes the BlogWatcher binary (spec 8.1)."""

    def __init__(
        self,
        binary: str | Path,
        database_path: str | Path,
        *,
        timeout_seconds: int,
    ) -> None:
        self._configured_binary = str(binary)
        self.database_path = Path(database_path).expanduser()
        self.timeout_seconds = timeout_seconds
        self._resolved_binary: str | None = None

    @property
    def binary_path(self) -> str:
        """The resolved absolute path to the executable.

        Resolution is lazy so commands that never spawn a process (a
        `--dry-run` sync, for instance) do not require the binary to be
        installed.
        """
        if self._resolved_binary is None:
            self._resolved_binary = self._resolve_binary()
        return self._resolved_binary

    def _resolve_binary(self) -> str:
        # The env override outranks the configured path: the deployed agent is
        # pickled on the packaging machine, so paths.blogwatcher_binary can be
        # a laptop path by the time the container runs it. Only the deploy
        # knows where the bundle landed, and this is how it says so.
        override = os.environ.get(constants.BLOGWATCHER_BINARY_ENV_VAR, "").strip()
        if override:
            candidate = Path(override).expanduser()
            if _ensure_executable(candidate):
                return str(candidate.resolve())
            raise BlogWatcherError(
                f"BlogWatcher binary {override!r} (from "
                f"{constants.BLOGWATCHER_BINARY_ENV_VAR}) is not an executable file"
            )

        configured = Path(self._configured_binary).expanduser()
        # A bare name like `blogwatcher` goes through PATH; anything with a
        # separator is treated as an explicit filesystem location.
        if configured.parent != Path("."):
            if _ensure_executable(configured):
                return str(configured.resolve())
            raise BlogWatcherError(
                f"BlogWatcher binary {self._configured_binary!r} is not an executable file "
                "(paths.blogwatcher_binary)"
            )

        found = shutil.which(self._configured_binary)
        if found is None:
            raise BlogWatcherError(
                f"BlogWatcher binary {self._configured_binary!r} was not found on PATH "
                "(paths.blogwatcher_binary)"
            )
        return found

    def version(self) -> str:
        """Return the binary's reported version, or a placeholder.

        The pinned build is compiled without version ldflags and prints
        `dev`, so the result is treated purely as an opaque label for error
        messages (spec 8.3) and never parsed as semver. Any failure to run
        the binary degrades to `unknown` rather than propagating -- this is
        only ever called while composing another error.
        """
        try:
            result = self._run(["--version"])
        except BlogWatcherError:
            return constants.UNKNOWN_BLOGWATCHER_VERSION
        reported = result.stdout.strip() or result.stderr.strip()
        return reported or constants.UNKNOWN_BLOGWATCHER_VERSION

    def add(
        self,
        name: str,
        url: str,
        *,
        feed_url: str | None = None,
        scrape_selector: str | None = None,
        user_agent: str | None = None,
    ) -> CommandResult:
        """`blogwatcher add <name> <url> [flags]` (spec 8.2)."""
        args = ["add", name, url]
        if feed_url:
            args += ["--feed-url", feed_url]
        if scrape_selector:
            args += ["--scrape-selector", scrape_selector]
        if user_agent:
            args += ["--user-agent", user_agent]
        return self._run(args)

    def remove(self, name: str) -> CommandResult:
        """`blogwatcher remove <name> --yes` (spec 8.2).

        `--yes` is always passed: the command otherwise prompts on stdin,
        and stdin is closed for every invocation.
        """
        return self._run(["remove", name, "--yes"])

    def scan(
        self,
        *,
        workers: int | None = None,
        timeout_seconds: int | None = None,
    ) -> CommandResult:
        """`blogwatcher scan --workers <N>` (spec 8.2/11.3).

        The caller supplies the timeout because a full scan legitimately
        takes far longer than a single HTTP request.
        """
        args = ["scan"]
        if workers is not None:
            args += ["--workers", str(workers)]
        return self._run(args, timeout_seconds=timeout_seconds)

    def _run(self, args: Sequence[str], *, timeout_seconds: int | None = None) -> CommandResult:
        """Run one BlogWatcher invocation and return its captured result."""
        binary = self.binary_path
        argv = [binary, *args]
        effective_timeout = timeout_seconds if timeout_seconds is not None else self.timeout_seconds

        # BlogWatcher creates the database file itself but not its parent
        # directory, and a fresh checkout has no ./data yet.
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        environment = dict(os.environ)
        environment[constants.BLOGWATCHER_DB_ENV_VAR] = str(self.database_path)

        redacted_command = tuple(redact_secrets(part) for part in argv)
        _logger.debug("invoking blogwatcher: %s", " ".join(redacted_command))

        started = time.monotonic()
        try:
            completed = subprocess.run(  # noqa: S603 - argv list, shell=False, no user shell
                argv,
                shell=False,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                env=environment,
                stdin=subprocess.DEVNULL,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - started
            raise BlogWatcherProcessError(
                f"BlogWatcher command {' '.join(redacted_command[1:])!r} timed out after "
                f"{effective_timeout}s (ran {duration:.1f}s)"
            ) from exc
        except OSError as exc:
            raise BlogWatcherError(
                f"could not execute BlogWatcher binary {binary}: {exc}"
            ) from exc

        duration = time.monotonic() - started
        result = CommandResult(
            command=redacted_command,
            exit_code=completed.returncode,
            stdout=_bounded_tail(redact_secrets(completed.stdout or "")),
            stderr=_bounded_tail(redact_secrets(completed.stderr or "")),
            duration_seconds=duration,
        )

        _logger.info(
            "blogwatcher %s exited %d in %.2fs",
            args[0] if args else "",
            result.exit_code,
            result.duration_seconds,
        )

        if result.exit_code != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "no output"
            raise BlogWatcherProcessError(
                f"BlogWatcher command {' '.join(redacted_command[1:])!r} failed with exit "
                f"code {result.exit_code}: {detail}"
            )

        return result


class BlogWatcherIngestion:
    """The concrete `IngestionAdapter` (spec 3.3): binary for writes, SQLite
    for reads.

    Composing the two halves here is what lets the rest of the application
    depend on one narrow protocol instead of on both a subprocess client and
    a database repository.
    """

    def __init__(self, client: BlogWatcherClient, repository: BlogWatcherRepository) -> None:
        self.client = client
        self.repository = repository

    def scan(
        self, *, workers: int | None = None, timeout_seconds: int | None = None
    ) -> CommandResult:
        return self.client.scan(workers=workers, timeout_seconds=timeout_seconds)

    def list_articles(self) -> list[BlogWatcherArticle]:
        return self.repository.list_articles()
