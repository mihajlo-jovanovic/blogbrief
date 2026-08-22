"""Unit tests for `blogbrief.memory_probe` (2026-08-22).

The probe exists to test one hypothesis about an open incident: that the Agent
Engine container is killed in *reused* containers because memory leaks across
invocations (`memory_probe`'s module docstring has the six-run table). Two
properties matter more than the numbers themselves:

1. **It cannot break a run.** A diagnostic that raises would turn "we do not
   know why the container dies" into "the container dies because of the code we
   added to find out why the container dies".
2. **It works where it is developed as well as where it is deployed.** `/proc`
   does not exist on macOS and `ru_maxrss` is in different units there, so the
   platform difference is exercised in both directions rather than assumed.

`caplog` needs the `blogbrief` logger to propagate; `ensure_logging_configured`
turns that off process-wide the first time any stage runs, so the fixture below
restores it for these tests exactly as `test_logging_config` does.
"""

from __future__ import annotations

import asyncio
import logging
import types
from collections.abc import Iterator
from pathlib import Path

import pytest
from google.adk.runners import InMemoryRunner
from google.genai import types as genai_types

from blogbrief import logging_config, memory_probe
from blogbrief.config import Config
from blogbrief.memory_probe import (
    RUN_START,
    UNKNOWN,
    current_rss_mb,
    log_memory,
    memory_line,
    peak_rss_mb,
)
from blogbrief.sub_agents.base import stage_event
from blogbrief.sub_agents.state_sync import PullStateAgent
from tests.conftest import make_config
from tests.storage_helpers import FakeStorage

MEMORY_LOGGER = "blogbrief.memory"

# One kibibyte short of 400 MiB, written the way `/proc/self/status` writes it.
VM_RSS_KIB = 409_600


@pytest.fixture(autouse=True)
def propagating_logger() -> Iterator[None]:
    """Let `caplog` see `blogbrief.*` records, and put the logger back.

    `ensure_logging_configured` sets `propagate = False` on the `blogbrief`
    logger the first time it configures it, which is exactly what keeps
    alembic's root handler from printing every line twice in production -- and
    exactly what would leave `caplog` with nothing to capture here. Configuring
    it *first* makes the pipeline's own call a no-op (it returns early when
    handlers exist), so flipping propagation back on afterwards sticks for the
    duration of the test.
    """
    logging_config.ensure_logging_configured()
    logger = logging.getLogger(logging_config.ROOT_LOGGER_NAME)
    saved = logger.propagate
    logger.propagate = True
    try:
        yield
    finally:
        logger.propagate = saved


def status_file(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "status"
    path.write_text(body, encoding="utf-8")
    return path


def fake_status(tmp_path: Path, body: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory_probe, "PROC_SELF_STATUS", status_file(tmp_path, body))


def fake_peak(value: int, *, in_bytes: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin `ru_maxrss` *and* the platform's interpretation of its units."""
    monkeypatch.setattr(memory_probe, "_PEAK_RSS_IS_BYTES", in_bytes)
    monkeypatch.setattr(
        memory_probe.resource,
        "getrusage",
        lambda who: types.SimpleNamespace(ru_maxrss=value),
    )


# ---------------------------------------------------------------------------
# Reading the numbers
# ---------------------------------------------------------------------------


def test_the_current_rss_comes_from_vm_rss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kernel labels it `kB` and means KiB; the conversion follows that."""
    fake_status(
        tmp_path,
        f"Name:\tpython\nVmPeak:\t 1000000 kB\nVmRSS:\t {VM_RSS_KIB} kB\nThreads:\t9\n",
        monkeypatch,
    )

    assert current_rss_mb() == pytest.approx(400.0)


def test_a_missing_proc_status_reports_unknown_instead_of_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """macOS, where this is developed, has no `/proc` at all.

    The probe has to degrade to "peak only" there rather than raise, because
    the same code path runs in every local test and every `blogbrief run`.
    """
    monkeypatch.setattr(memory_probe, "PROC_SELF_STATUS", tmp_path / "no-proc-here")

    assert current_rss_mb() is None
    assert f"rss={UNKNOWN}" in memory_line("stage")


def test_a_status_file_without_vm_rss_reports_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_status(tmp_path, "Name:\tpython\nThreads:\t9\n", monkeypatch)

    assert current_rss_mb() is None


def test_an_unparseable_vm_rss_reports_unknown_rather_than_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing about this file's format is guaranteed, so nothing is trusted."""
    fake_status(tmp_path, "VmRSS:\tplenty\n", monkeypatch)

    assert current_rss_mb() is None


def test_the_peak_is_kilobytes_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_peak(409_600, in_bytes=False, monkeypatch=monkeypatch)

    assert peak_rss_mb() == pytest.approx(400.0)


def test_the_peak_is_bytes_on_darwin(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ru_maxrss` units are unspecified by POSIX and really do differ.

    Reading a Darwin figure as kilobytes would report 400 GB and make the whole
    diagnostic look like a leak on the one machine it is developed on.
    """
    fake_peak(419_430_400, in_bytes=True, monkeypatch=monkeypatch)

    assert peak_rss_mb() == pytest.approx(400.0)


def test_a_zero_peak_is_reported_as_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """A kernel that does not track it says 0, which is not a measurement."""
    fake_peak(0, in_bytes=False, monkeypatch=monkeypatch)

    assert peak_rss_mb() is None


def test_the_real_platform_reports_a_plausible_peak() -> None:
    """Unmocked, on whatever this is running on: a positive number of MB."""
    peak = peak_rss_mb()
    assert peak is not None
    assert 1.0 < peak < 100_000.0


# ---------------------------------------------------------------------------
# The line, which is meant to be parsed
# ---------------------------------------------------------------------------


def test_the_line_is_greppable_and_machine_parseable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exact shape `awk` is pointed at across a log export."""
    fake_status(tmp_path, f"VmRSS:\t {VM_RSS_KIB} kB\n", monkeypatch)
    fake_peak(512_000, in_bytes=False, monkeypatch=monkeypatch)

    assert memory_line("summarize") == "memory: rss=400.0MB peak=500.0MB stage=summarize"


def test_an_unavailable_value_is_not_dressed_up_as_a_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`unknown`, not `0.0MB`: a zero would be averaged in as if it were real."""
    monkeypatch.setattr(memory_probe, "PROC_SELF_STATUS", tmp_path / "absent")
    fake_peak(0, in_bytes=False, monkeypatch=monkeypatch)

    assert memory_line("pull_state") == (
        f"memory: rss={UNKNOWN} peak={UNKNOWN} stage=pull_state"
    )


def test_log_memory_logs_one_info_line(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=MEMORY_LOGGER):
        log_memory(RUN_START)

    lines = [record.getMessage() for record in caplog.records]
    assert len(lines) == 1
    assert lines[0].startswith("memory: rss=")
    assert lines[0].endswith(f"stage={RUN_START}")


def test_log_memory_survives_a_probe_that_cannot_read_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The property that matters most: it may never break a run."""
    monkeypatch.setattr(memory_probe, "PROC_SELF_STATUS", tmp_path / "absent")

    def explode(who: int) -> None:
        raise OSError("no rusage on this platform")

    monkeypatch.setattr(memory_probe.resource, "getrusage", explode)

    log_memory("stage")  # must not raise


def test_even_a_broken_logger_cannot_fail_the_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Belt and braces: the swallow covers the logging call itself."""

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("the handler is gone")

    monkeypatch.setattr(memory_probe._logger, "info", explode)

    log_memory("stage")  # must not raise


# ---------------------------------------------------------------------------
# Where it is called from
# ---------------------------------------------------------------------------


def test_every_stage_boundary_logs_exactly_one_reading(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`stage_event` is the one funnel every deterministic stage's event goes
    through, including the two sync stages that are not `IngestionStageAgent`s.

    Asserted against `stage_event` rather than against a stage, because that is
    the seam: a stage that stopped using it would stop being measured.
    """
    ctx = types.SimpleNamespace(invocation_id="inv-1", branch=None)

    with caplog.at_level(logging.INFO, logger=MEMORY_LOGGER):
        stage_event("push_state", ctx, text="pushed", state_delta={})

    lines = [record.getMessage() for record in caplog.records]
    assert len(lines) == 1
    assert lines[0].endswith("stage=push_state")


async def _pull(config: Config) -> None:
    agent = PullStateAgent(config=config, client=FakeStorage())
    runner = InMemoryRunner(agent=agent, app_name="blogbrief_memory_probe")
    await runner.session_service.create_session(
        app_name="blogbrief_memory_probe", user_id="u", session_id="s1", state={}
    )
    message = genai_types.Content(role="user", parts=[genai_types.Part(text="pull")])
    async for _event in runner.run_async(
        user_id="u", session_id="s1", new_message=message
    ):
        pass


def test_a_run_takes_its_first_reading_before_it_does_anything(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The single most important probe, and why it lives in `PullStateAgent`.

    That stage is the first BlogBrief code a deployed run executes, so on a
    reused container this line reports what the *previous* invocation left
    resident -- the across-run leak, measured directly, before this run has
    allocated anything of its own. The pull's own stage-boundary reading
    follows it, which is what a run's memory trace looks like from then on.
    """
    config = make_config(tmp_path, gcs={"bucket": "blogbrief-state"})

    with caplog.at_level(logging.INFO, logger=MEMORY_LOGGER):
        asyncio.run(_pull(config))

    stages = [
        record.getMessage().rsplit("stage=", 1)[1]
        for record in caplog.records
        if record.name == MEMORY_LOGGER
    ]
    assert stages == [RUN_START, "pull_state"]
