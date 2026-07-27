"""CLI integration tests (spec section 14) driven through Typer's CliRunner
against the actual `blogbrief.__main__.app` entry point, so the top-level
exception handler and its exit-code mapping (spec 14.5) are exercised too.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from blogbrief import constants
from blogbrief.cli import app as cli_app

runner = CliRunner()

_VALID_YAML = """
version: 1
sources:
  - id: harper
    name: Harper Reed
    url: https://harper.blog/
"""

_INVALID_YAML = """
version: 99
sources:
  - id: Bad-ID
    name: Same
    url: https://example.com/a
  - id: bad-id-2
    name: Same
    url: https://example.com/a
llm:
  provider: not-a-real-provider
"""


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "sources.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _invoke_main(args: list[str]) -> int:
    """Invoke through `blogbrief.__main__.app`, which is what the installed
    console script actually calls, so the top-level exception handler runs.
    Returns the process exit code (captured via SystemExit).
    """
    import blogbrief.__main__ as main_module

    old_argv = main_module.sys.argv
    main_module.sys.argv = ["blogbrief", *args]
    try:
        main_module.app()
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 0
    else:
        return 0
    finally:
        main_module.sys.argv = old_argv


def test_validate_exits_zero_on_valid_config(tmp_path: Path) -> None:
    config_path = _write(tmp_path, _VALID_YAML)

    result = runner.invoke(cli_app, ["validate", "--config", str(config_path)])

    assert result.exit_code == 0
    assert "Configuration valid" in result.stdout


def test_validate_exits_nonzero_on_missing_config() -> None:
    result = runner.invoke(cli_app, ["validate", "--config", "/no/such/file.yaml"])

    assert result.exit_code == constants.EXIT_CONFIG_OR_USAGE_ERROR


def test_validate_via_main_prints_all_errors_and_exits_config_error(tmp_path: Path) -> None:
    config_path = _write(tmp_path, _INVALID_YAML)

    exit_code = _invoke_main(["validate", "--config", str(config_path)])

    assert exit_code == constants.EXIT_CONFIG_OR_USAGE_ERROR


def test_validate_via_main_prints_every_collected_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = _write(tmp_path, _INVALID_YAML)

    _invoke_main(["validate", "--config", str(config_path)])

    captured = capsys.readouterr()
    stderr = captured.err
    assert "version 99 is not supported" in stderr
    assert "duplicate source name" in stderr
    assert "duplicate source url" in stderr
    assert "provider 'not-a-real-provider' is not supported" in stderr


def test_every_documented_command_is_implemented() -> None:
    """`run` was the last stub; M6 implemented it (see `test_cli_run.py`).

    Kept as a guard: a command that silently regressed to a stub, or one added
    to spec 14 without an implementation, fails here.
    """
    result = runner.invoke(cli_app, ["--help"])

    assert result.exit_code == constants.EXIT_SUCCESS
    for command in ("validate", "sync", "run", "sources"):
        assert command in result.stdout
        assert "not implemented" not in runner.invoke(cli_app, [command, "--help"]).stdout
