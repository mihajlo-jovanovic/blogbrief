"""Unit tests for `blogbrief.blogwatcher.client` (spec section 8.1/8.2).

Process behavior is exercised against throwaway executables rather than the
real binary, so the timeout, nonzero-exit, environment, and redaction rules
are deterministic and never touch the network.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from blogbrief import constants
from blogbrief.blogwatcher.client import (
    BlogWatcherClient,
    BlogWatcherIngestion,
    IngestionAdapter,
    _bounded_tail,
)
from blogbrief.blogwatcher.repository import BlogWatcherRepository
from blogbrief.errors import BlogWatcherError, BlogWatcherProcessError

_ECHO_ARGV = """
import json, os, sys
print(json.dumps({"argv": sys.argv[1:], "db": os.environ.get("BLOGWATCHER_DB")}))
"""


def _client(binary: Path, tmp_path: Path, *, timeout_seconds: int = 30) -> BlogWatcherClient:
    return BlogWatcherClient(
        binary, tmp_path / "data" / "blogwatcher.db", timeout_seconds=timeout_seconds
    )


def test_sets_blogwatcher_db_environment_variable(
    fake_binary_factory: Callable[..., Path], tmp_path: Path
) -> None:
    client = _client(fake_binary_factory(_ECHO_ARGV), tmp_path)

    result = client.add("Alpha", "https://alpha.example/")

    assert json.loads(result.stdout)["db"] == str(tmp_path / "data" / "blogwatcher.db")


def test_creates_the_database_parent_directory(
    fake_binary_factory: Callable[..., Path], tmp_path: Path
) -> None:
    client = _client(fake_binary_factory(_ECHO_ARGV), tmp_path)

    client.add("Alpha", "https://alpha.example/")

    assert (tmp_path / "data").is_dir()


def test_invokes_without_a_shell(
    fake_binary_factory: Callable[..., Path], tmp_path: Path
) -> None:
    """A name containing shell metacharacters must reach the process
    verbatim, proving `shell=False` (spec 8.1).
    """
    client = _client(fake_binary_factory(_ECHO_ARGV), tmp_path)
    hostile = "Alpha; rm -rf /tmp/nope && echo $HOME"

    result = client.add(hostile, "https://alpha.example/")

    assert json.loads(result.stdout)["argv"] == ["add", hostile, "https://alpha.example/"]


def test_add_passes_optional_flags(
    fake_binary_factory: Callable[..., Path], tmp_path: Path
) -> None:
    client = _client(fake_binary_factory(_ECHO_ARGV), tmp_path)

    result = client.add(
        "Alpha",
        "https://alpha.example/",
        feed_url="https://alpha.example/feed.xml",
        scrape_selector="article h2",
        user_agent="BlogBrief/0.1",
    )

    assert json.loads(result.stdout)["argv"] == [
        "add",
        "Alpha",
        "https://alpha.example/",
        "--feed-url",
        "https://alpha.example/feed.xml",
        "--scrape-selector",
        "article h2",
        "--user-agent",
        "BlogBrief/0.1",
    ]


def test_remove_always_passes_yes(
    fake_binary_factory: Callable[..., Path], tmp_path: Path
) -> None:
    """Without `--yes` the real command prompts on stdin and would hang."""
    client = _client(fake_binary_factory(_ECHO_ARGV), tmp_path)

    result = client.remove("Alpha")

    assert json.loads(result.stdout)["argv"] == ["remove", "Alpha", "--yes"]


def test_scan_passes_workers(fake_binary_factory: Callable[..., Path], tmp_path: Path) -> None:
    client = _client(fake_binary_factory(_ECHO_ARGV), tmp_path)

    result = client.scan(workers=4)

    assert json.loads(result.stdout)["argv"] == ["scan", "--workers", "4"]


def test_captures_exit_code_and_duration(
    fake_binary_factory: Callable[..., Path], tmp_path: Path
) -> None:
    client = _client(fake_binary_factory("print('ok')\n"), tmp_path)

    result = client.add("Alpha", "https://alpha.example/")

    assert result.exit_code == 0
    assert result.stdout.strip() == "ok"
    assert result.duration_seconds >= 0


def test_nonzero_exit_raises_with_stderr_detail(
    fake_binary_factory: Callable[..., Path], tmp_path: Path
) -> None:
    binary = fake_binary_factory(
        "import sys\nsys.stderr.write(\"Error: Blog 'Alpha' not found\\n\")\nsys.exit(1)\n"
    )
    client = _client(binary, tmp_path)

    with pytest.raises(BlogWatcherProcessError) as excinfo:
        client.remove("Alpha")

    message = excinfo.value.message
    assert "exit code 1" in message
    assert "Blog 'Alpha' not found" in message
    assert excinfo.value.exit_code == 4


def test_timeout_raises_typed_error(
    fake_binary_factory: Callable[..., Path], tmp_path: Path
) -> None:
    binary = fake_binary_factory("import time\ntime.sleep(30)\n")
    client = _client(binary, tmp_path, timeout_seconds=1)

    with pytest.raises(BlogWatcherProcessError) as excinfo:
        client.scan()

    assert "timed out after 1s" in excinfo.value.message


def test_per_call_timeout_overrides_the_default(
    fake_binary_factory: Callable[..., Path], tmp_path: Path
) -> None:
    """A full scan legitimately outlives a single-request timeout (spec 11.3)."""
    binary = fake_binary_factory("import time\ntime.sleep(30)\n")
    client = _client(binary, tmp_path, timeout_seconds=600)

    with pytest.raises(BlogWatcherProcessError) as excinfo:
        client.scan(timeout_seconds=1)

    assert "timed out after 1s" in excinfo.value.message


def test_redacts_secretish_values_from_captured_output(
    fake_binary_factory: Callable[..., Path], tmp_path: Path
) -> None:
    binary = fake_binary_factory(
        "print('fetching https://alpha.example/feed?api_key=sk-live-abc123&page=2')\n"
    )
    client = _client(binary, tmp_path)

    result = client.add("Alpha", "https://alpha.example/")

    assert "sk-live-abc123" not in result.stdout
    assert "REDACTED" in result.stdout
    assert "page=2" in result.stdout


def test_redacts_secretish_values_from_the_recorded_command(
    fake_binary_factory: Callable[..., Path], tmp_path: Path
) -> None:
    client = _client(fake_binary_factory("pass\n"), tmp_path)

    result = client.add("Alpha", "https://alpha.example/feed?token=super-secret")

    assert "super-secret" not in " ".join(result.command)


def test_missing_binary_on_path_raises() -> None:
    client = BlogWatcherClient(
        "definitely-not-a-real-blogwatcher-binary", "/tmp/x.db", timeout_seconds=5
    )

    with pytest.raises(BlogWatcherError) as excinfo:
        client.add("Alpha", "https://alpha.example/")

    assert "was not found on PATH" in excinfo.value.message


def test_missing_explicit_binary_path_raises(tmp_path: Path) -> None:
    client = BlogWatcherClient(tmp_path / "nope" / "blogwatcher", "/tmp/x.db", timeout_seconds=5)

    with pytest.raises(BlogWatcherError) as excinfo:
        client.add("Alpha", "https://alpha.example/")

    assert "is not an executable file" in excinfo.value.message


def test_the_env_override_outranks_a_dead_configured_path(
    fake_binary_factory: Callable[..., Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deployed agent is pickled with the packaging machine's binary path;
    the container supplies its real location through the env override."""
    real = fake_binary_factory(_ECHO_ARGV)
    monkeypatch.setenv(constants.BLOGWATCHER_BINARY_ENV_VAR, str(real))

    client = _client(tmp_path / "laptop" / "blogwatcher-linux-amd64", tmp_path)

    assert client.binary_path == str(real.resolve())


def test_the_env_override_restores_a_stripped_exec_bit(
    fake_binary_factory: Callable[..., Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """extra_packages tarballs drop the exec bit (M0), and the entrypoint's
    chmod-at-import never runs for an unpickled agent -- the client restores
    it at the moment of use."""
    real = fake_binary_factory(_ECHO_ARGV)
    real.chmod(0o644)
    monkeypatch.setenv(constants.BLOGWATCHER_BINARY_ENV_VAR, str(real))

    client = _client(tmp_path / "laptop" / "blogwatcher-linux-amd64", tmp_path)

    assert client.binary_path == str(real.resolve())
    assert os.access(real, os.X_OK)


def test_a_dead_env_override_fails_loudly_rather_than_falling_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A set-but-wrong override is a deploy bug; silently using the configured
    path would mask it (and on a container that path is a laptop's)."""
    monkeypatch.setenv(constants.BLOGWATCHER_BINARY_ENV_VAR, str(tmp_path / "gone"))

    client = _client(tmp_path / "also-gone", tmp_path)

    with pytest.raises(BlogWatcherError) as excinfo:
        client.add("Alpha", "https://alpha.example/")

    assert "BLOGBRIEF_BW_BINARY" in excinfo.value.message


def test_binary_resolution_is_lazy() -> None:
    """`sync --dry-run` must work on a machine without the binary."""
    client = BlogWatcherClient("definitely-not-a-real-binary", "/tmp/x.db", timeout_seconds=5)

    assert client.database_path.name == "x.db"


def test_version_degrades_to_unknown_when_the_binary_is_unavailable() -> None:
    client = BlogWatcherClient("definitely-not-a-real-binary", "/tmp/x.db", timeout_seconds=5)

    assert client.version() == "unknown"


def test_version_reports_whatever_the_binary_prints(
    fake_binary_factory: Callable[..., Path], tmp_path: Path
) -> None:
    """The pinned build prints `dev`, not semver; it is quoted, never parsed."""
    client = _client(fake_binary_factory("print('dev')\n"), tmp_path)

    assert client.version() == "dev"


def test_bounded_tail_retains_the_final_portion() -> None:
    """Spec 11.3: retain the final portion when truncation is necessary."""
    text = "".join(f"line {index}\n" for index in range(5000))

    bounded = _bounded_tail(text, limit=200)

    assert len(bounded) < len(text)
    assert bounded.endswith("line 4999\n")
    assert "truncated" in bounded


def test_bounded_tail_leaves_short_output_untouched() -> None:
    assert _bounded_tail("short", limit=200) == "short"


def test_concrete_adapter_satisfies_the_ingestion_protocol(tmp_path: Path) -> None:
    """Spec 3.3's replaceability seam: a `feedparser` backend would satisfy
    this same protocol.
    """
    ingestion = BlogWatcherIngestion(
        BlogWatcherClient("blogwatcher", tmp_path / "bw.db", timeout_seconds=5),
        BlogWatcherRepository(tmp_path / "bw.db"),
    )

    assert isinstance(ingestion, IngestionAdapter)
