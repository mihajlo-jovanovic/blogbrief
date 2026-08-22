"""Unit tests for the stage heartbeat (`sub_agents.base.with_heartbeat`).

The heartbeat exists because the pipeline is invoked over a streaming response
and every deterministic stage emits exactly one event, at its boundary: a stage
that runs longer than the stream's idle tolerance leaves the socket silent for
its whole duration. On 2026-08-22 that was 60.7 seconds of silence followed by
`UNAVAILABLE: Stream removed (Socket closed)`, while the container went on
working for another 91 seconds. `with_heartbeat`'s docstring has the evidence
and the caveat.

**Nothing here sleeps for a realistic interval.** The interval is a parameter,
so these tests set it to 20 milliseconds and control when the work finishes,
which makes the *ordering* deterministic (a heartbeat cannot be emitted before
the stage starts, or after its real event) without making the suite slow. Only
the cadence assertion looks at the clock at all, and only as a lower bound --
`asyncio.wait_for` guarantees at least the interval elapsed, never at most.

That parameterisation is also why the rest of the suite did not have to change:
a heartbeat only fires when a stage exceeds the interval, and every other test's
stages finish in microseconds.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.events import Event
from google.adk.runners import InMemoryRunner
from google.genai import types as genai_types

from blogbrief import logging_config
from blogbrief.config import Config
from blogbrief.errors import BlogBriefError
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.base import (
    HEARTBEAT_AUTHOR_SUFFIX,
    HEARTBEAT_TEXT_PREFIX,
    heartbeat_author,
    heartbeat_interval_seconds,
    with_heartbeat,
)
from blogbrief.sub_agents.state_sync import PullStateAgent, PushStateAgent
from tests.conftest import make_config
from tests.storage_helpers import FakeStorage

APP_NAME = "blogbrief_heartbeat"
USER_ID = "test-user"

#: Small enough that a whole test costs a few dozen milliseconds, large enough
#: that a loaded CI machine still resolves the beats in order.
INTERVAL = 0.02

#: An upper bound on any wait in this module. Reached only on a real hang, and
#: there to fail a broken test in a second rather than block the suite forever.
TIMEOUT = 5.0

CTX = SimpleNamespace(invocation_id="inv-heartbeat", branch=None)


# ---------------------------------------------------------------------------
# Controllable work
# ---------------------------------------------------------------------------


async def controllable(
    release: asyncio.Event,
    *,
    result: Any = "finished",
    error: BaseException | None = None,
) -> Any:
    """A stage's work, in the only shape these tests need: it ends when told.

    Deliberately not `asyncio.sleep(25)`. The question under test is "does the
    generator keep yielding while the work is outstanding", and an event the
    consumer sets answers it in milliseconds *and* deterministically -- the
    work cannot finish early and steal a beat.
    """
    await release.wait()
    if error is not None:
        raise error
    return result


def is_heartbeat(event: Event) -> bool:
    return event.author.endswith(HEARTBEAT_AUTHOR_SUFFIX)


def text_of(event: Event) -> str:
    parts = (event.content.parts or []) if event.content else []
    return "".join(part.text or "" for part in parts)


@pytest.fixture(autouse=True)
def propagating_logger() -> Any:
    """Let `caplog` see `blogbrief.*` records, and put the logger back.

    Same reason as `test_memory_probe`: `ensure_logging_configured` sets
    `propagate = False` process-wide the first time any stage runs.
    """
    logging_config.ensure_logging_configured()
    logger = logging.getLogger(logging_config.ROOT_LOGGER_NAME)
    saved = logger.propagate
    logger.propagate = True
    try:
        yield
    finally:
        logger.propagate = saved


# ---------------------------------------------------------------------------
# Cadence
# ---------------------------------------------------------------------------


def test_a_slow_stage_beats_until_its_work_finishes_then_stops() -> None:
    """The property the whole change is for: silence is bounded by the interval."""

    async def scenario() -> tuple[list[Event], list[float], Any, int]:
        release = asyncio.Event()
        work = with_heartbeat(
            "slow_stage", CTX, controllable(release), interval_seconds=INTERVAL
        )
        beats: list[Event] = []
        stamps: list[float] = []
        async for beat in work:
            beats.append(beat)
            stamps.append(time.monotonic())
            if len(beats) == 3:
                release.set()
        return beats, stamps, work.result, work.beats

    beats, stamps, result, counted = asyncio.run(asyncio.wait_for(scenario(), TIMEOUT))

    assert len(beats) == 3
    assert counted == 3
    assert result == "finished"
    # A lower bound only: `wait_for` promises at least the interval passed, and
    # a busy machine may take longer. An upper bound would be a flaky test.
    gaps = [later - earlier for earlier, later in zip(stamps, stamps[1:], strict=False)]
    assert all(gap >= INTERVAL * 0.9 for gap in gaps), gaps
    # Each beat is numbered, and reports a non-decreasing elapsed time.
    assert [f"beat {n}" in text_of(beat) for n, beat in enumerate(beats, 1)] == [True] * 3
    elapsed = [float(text_of(beat).split("(")[1].split("s ")[0]) for beat in beats]
    assert elapsed == sorted(elapsed)


def test_a_stage_that_finishes_inside_the_interval_beats_not_at_all() -> None:
    """Why the existing suite did not have to change: a fast stage is untouched."""

    async def scenario() -> tuple[list[Event], Any]:
        release = asyncio.Event()
        release.set()
        work = with_heartbeat(
            "fast_stage", CTX, controllable(release), interval_seconds=INTERVAL
        )
        beats = [beat async for beat in work]
        return beats, work.result

    beats, result = asyncio.run(asyncio.wait_for(scenario(), TIMEOUT))

    assert beats == []
    assert result == "finished"


# ---------------------------------------------------------------------------
# Inertness
# ---------------------------------------------------------------------------


def test_a_heartbeat_carries_no_state_and_is_never_authored_by_the_stage() -> None:
    """A heartbeat must not be mistakable for the stage's real output."""

    async def scenario() -> Event:
        release = asyncio.Event()
        work = with_heartbeat(
            "classify", CTX, controllable(release), interval_seconds=INTERVAL
        )
        agen = work.__aiter__()
        beat = await agen.__anext__()
        release.set()
        await agen.aclose()
        return beat

    beat = asyncio.run(asyncio.wait_for(scenario(), TIMEOUT))

    assert beat.author == "classify_heartbeat" == heartbeat_author("classify")
    assert beat.author != "classify"
    assert beat.actions.state_delta == {}
    assert beat.actions.transfer_to_agent is None
    assert not beat.actions.escalate
    assert text_of(beat).startswith(HEARTBEAT_TEXT_PREFIX)
    # `partial` is what keeps it out of the session entirely: ADK's Runner
    # yields partial events but never appends them, and `append_event` is the
    # only thing that applies a `state_delta`.
    assert beat.partial is True
    assert beat.invocation_id == CTX.invocation_id


# ---------------------------------------------------------------------------
# Failure and cancellation
# ---------------------------------------------------------------------------


def test_a_stage_that_raises_propagates_and_stops_beating() -> None:
    async def scenario() -> tuple[list[Event], BaseException | None, int]:
        release = asyncio.Event()
        boom = BlogBriefError("the stage failed")
        work = with_heartbeat(
            "classify", CTX, controllable(release, error=boom), interval_seconds=INTERVAL
        )
        beats: list[Event] = []
        raised: BaseException | None = None
        try:
            async for beat in work:
                beats.append(beat)
                if len(beats) == 2:
                    release.set()
        except BlogBriefError as exc:
            raised = exc
        return beats, raised, work.beats

    beats, raised, counted = asyncio.run(asyncio.wait_for(scenario(), TIMEOUT))

    assert isinstance(raised, BlogBriefError)
    assert raised.message == "the stage failed"
    assert len(beats) == counted == 2


def test_closing_the_generator_cancels_the_work_and_leaks_no_task() -> None:
    """ADK closes a sub-agent's generator through `Aclosing`; nothing may survive."""

    async def scenario() -> tuple[int, set[asyncio.Task[Any]]]:
        release = asyncio.Event()
        before = asyncio.all_tasks()
        work = with_heartbeat(
            "slow_stage", CTX, controllable(release), interval_seconds=INTERVAL
        )
        agen = work.__aiter__()
        await agen.__anext__()
        await agen.__anext__()
        await agen.aclose()
        for _ in range(10):  # let the cancellation actually land
            await asyncio.sleep(0)
        leaked = asyncio.all_tasks() - before - {asyncio.current_task()}
        return work.beats, leaked

    beats, leaked = asyncio.run(asyncio.wait_for(scenario(), TIMEOUT))

    assert beats == 2
    assert leaked == set()


def test_cancelling_the_consumer_propagates_cancellation_untouched() -> None:
    """`CancelledError` is a `BaseException` and the heartbeat must not eat it."""

    async def scenario() -> set[asyncio.Task[Any]]:
        release = asyncio.Event()
        seen = asyncio.Event()
        before = asyncio.all_tasks()

        async def consume() -> None:
            work = with_heartbeat(
                "push_state", CTX, controllable(release), interval_seconds=INTERVAL
            )
            async for _beat in work:
                seen.set()

        task = asyncio.create_task(consume())
        await asyncio.wait_for(seen.wait(), TIMEOUT)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        for _ in range(10):
            await asyncio.sleep(0)
        return asyncio.all_tasks() - before - {asyncio.current_task()}

    assert asyncio.run(asyncio.wait_for(scenario(), TIMEOUT)) == set()


# ---------------------------------------------------------------------------
# The configuration switch
# ---------------------------------------------------------------------------


def test_the_default_interval_leaves_margin_under_the_observed_timeout(
    tmp_path: Path,
) -> None:
    """20s against the ~60s seen on 2026-08-22 -- roughly 3x margin."""
    assert heartbeat_interval_seconds(make_config(tmp_path)) == 20.0


@pytest.mark.parametrize("value", [0, 0.0, -1])
def test_a_non_positive_interval_disables_heartbeats(
    tmp_path: Path, value: float
) -> None:
    config = make_config(tmp_path, processing={"heartbeat_interval_seconds": value})
    assert heartbeat_interval_seconds(config) is None


def test_a_disabled_interval_emits_no_events_however_long_the_stage_runs() -> None:
    async def scenario() -> tuple[list[Event], Any]:
        release = asyncio.Event()
        work = with_heartbeat("slow_stage", CTX, controllable(release), interval_seconds=None)
        beats: list[Event] = []

        async def collect() -> None:
            async for beat in work:
                beats.append(beat)

        task = asyncio.create_task(collect())
        # Far longer than INTERVAL would have been: with heartbeats on, several
        # beats would have landed by now.
        await asyncio.sleep(INTERVAL * 5)
        release.set()
        await task
        return beats, work.result

    beats, result = asyncio.run(asyncio.wait_for(scenario(), TIMEOUT))

    assert beats == []
    assert result == "finished"


# ---------------------------------------------------------------------------
# Through a real stage, driven by a real ADK Runner
# ---------------------------------------------------------------------------


@dataclass
class GatedStorage(FakeStorage):
    """`FakeStorage` whose first call blocks until the test lets it through.

    A `threading.Event` rather than an `asyncio.Event` because both state-sync
    stages do their work in `asyncio.to_thread`, so the block has to happen on
    the worker thread -- which is exactly what makes the event loop free to
    emit heartbeats meanwhile.
    """

    gate: threading.Event = field(default_factory=threading.Event)

    def exists(self, object_name: str) -> bool:
        self.gate.wait(timeout=TIMEOUT)
        return super().exists(object_name)

    def upload(self, object_name: str, source: Path) -> None:
        self.gate.wait(timeout=TIMEOUT)
        super().upload(object_name, source)


def gcs_config(tmp_path: Path, **overrides: Any) -> Config:
    return make_config(
        tmp_path,
        gcs={"bucket": "blogbrief-state"},
        processing={"heartbeat_interval_seconds": INTERVAL, **overrides},
    )


async def _drive(agent: Any, *, release_after: int) -> tuple[list[Event], Any, Any]:
    """Run `agent` under a real `Runner`, releasing its work after N heartbeats."""
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id="s1", state={}
    )
    message = genai_types.Content(role="user", parts=[genai_types.Part(text="sync")])
    seen: list[Event] = []
    async for event in runner.run_async(
        user_id=USER_ID, session_id="s1", new_message=message
    ):
        seen.append(event)
        if sum(1 for item in seen if is_heartbeat(item)) >= release_after:
            agent._storage().gate.set()  # noqa: SLF001 - the test owns this fake
    session = await runner.session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id="s1"
    )
    return seen, session, runner


def test_a_real_stage_streams_heartbeats_then_its_own_event_last(
    tmp_path: Path,
) -> None:
    """End to end through ADK: `PullStateAgent`, a real `Runner`, a real session.

    Asserted on a state-sync stage specifically because those two are *not*
    `IngestionStageAgent`s -- they call `with_heartbeat` directly, the same
    precedent `stage_event` set -- so this covers the seam that is easiest to
    forget.
    """
    config = gcs_config(tmp_path)
    agent = PullStateAgent(config=config, client=GatedStorage())

    events, session, _runner = asyncio.run(
        asyncio.wait_for(_drive(agent, release_after=2), TIMEOUT)
    )

    heartbeats = [event for event in events if is_heartbeat(event)]
    assert len(heartbeats) >= 2
    assert {event.author for event in heartbeats} == {"pull_state_heartbeat"}

    # The stage's own event is still the last thing it emits, and still carries
    # the state the next stage reads.
    final = events[-1]
    assert final.author == "pull_state"
    assert state_keys.STATE_PULL in final.actions.state_delta
    assert all(beat.actions.state_delta == {} for beat in heartbeats)

    # ...and the heartbeats never reached the session at all, because ADK does
    # not append partial events. This is the inertness claim, proved.
    assert session.state[state_keys.STATE_PULL]["downloaded"] == 0
    assert [event.author for event in session.events if is_heartbeat(event)] == []


def test_the_push_stays_shielded_while_it_beats(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The 2026-08-14 defence must survive the heartbeat.

    `PushStateAgent` awaits `asyncio.shield(push)`, so a cancelled invocation
    stops *waiting* for the upload but never cancels it. The heartbeat wrapper
    is given the shield rather than the task, so its own cleanup cancels the
    throwaway wrapper and the upload in its thread runs to completion.
    """
    config = gcs_config(tmp_path)
    Path(config.paths.application_database).write_bytes(b"application")
    Path(config.paths.blogwatcher_database).write_bytes(b"blogwatcher")
    storage = GatedStorage()
    agent = PushStateAgent(config=config, client=storage)

    async def scenario() -> None:
        runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
        await runner.session_service.create_session(
            app_name=APP_NAME, user_id=USER_ID, session_id="s1", state={}
        )
        message = genai_types.Content(role="user", parts=[genai_types.Part(text="push")])
        beat = asyncio.Event()

        async def drive() -> None:
            async for event in runner.run_async(
                user_id=USER_ID, session_id="s1", new_message=message
            ):
                if is_heartbeat(event):
                    beat.set()

        task = asyncio.create_task(drive())
        await asyncio.wait_for(beat.wait(), TIMEOUT)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # The invocation is gone; the shielded upload is not.
        storage.gate.set()
        deadline = time.monotonic() + TIMEOUT
        while time.monotonic() < deadline:
            if "state/blogbrief.db" in storage.objects:
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"the shielded upload never completed: {storage.calls}")

    with caplog.at_level(logging.ERROR, logger="blogbrief.sub_agents.state_sync"):
        asyncio.run(asyncio.wait_for(scenario(), TIMEOUT * 2))

    # And the 2026-08-14 alarm still goes off: the heartbeat neither swallowed
    # the cancellation nor reordered it behind `except Exception`.
    assert any("state push CANCELLED" in record.getMessage() for record in caplog.records)


def test_each_heartbeat_is_logged_for_cloud_logging(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The beats are the measurement, so they have to be greppable."""
    config = gcs_config(tmp_path)
    agent = PullStateAgent(config=config, client=GatedStorage())

    with caplog.at_level(logging.INFO, logger="blogbrief.sub_agents.heartbeat"):
        events, _session, _runner = asyncio.run(
            asyncio.wait_for(_drive(agent, release_after=2), TIMEOUT)
        )

    beats = sum(1 for event in events if is_heartbeat(event))
    lines = [
        record.getMessage()
        for record in caplog.records
        if record.name == "blogbrief.sub_agents.heartbeat"
    ]
    assert len(lines) == beats
    assert all("stage pull_state" in line for line in lines)
    assert lines[0].startswith("heartbeat 1 from stage pull_state")
