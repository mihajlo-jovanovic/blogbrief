"""Shared plumbing for the deterministic ADK stages.

Verified against the installed `google-adk==2.5.0`
(`.venv/lib/python3.12/site-packages/google/adk/agents/base_agent.py`):
`BaseAgent` is a pydantic model whose `model_config` sets
`extra='forbid'` (line ~93), so injected collaborators cannot simply be
assigned as ad-hoc attributes. They are held in a pydantic `PrivateAttr`
instead, which keeps the model's declared field set (and therefore ADK's
own serialization of it) untouched.

It is also where the stage *heartbeat* lives -- see `with_heartbeat` -- for the
same reason `stage_event` is a free function: the two state-sync stages are not
`IngestionStageAgent`s and still need it.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Awaitable
from datetime import UTC, datetime
from typing import Any

from google.adk.agents import BaseAgent
from google.adk.events import Event, EventActions
from google.genai import types as genai_types
from pydantic import PrivateAttr

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.errors import BlogBriefError
from blogbrief.ingestion import runs as run_records
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.logging_config import ensure_logging_configured, get_logger, set_run_id
from blogbrief.memory_probe import log_memory
from blogbrief.sub_agents import state_keys

_logger = get_logger("sub_agents")


class IngestionStageAgent(BaseAgent):
    """Base class for the M3 stages: dependency injection plus run bookkeeping."""

    _deps: IngestionDependencies = PrivateAttr()

    def __init__(self, *, deps: IngestionDependencies, name: str) -> None:
        super().__init__(name=name)
        self._deps = deps

    @property
    def deps(self) -> IngestionDependencies:
        return self._deps

    def _activate_run(self, state: dict[str, Any]) -> str:
        """Return the current run ID and bind it to the logging context.

        The `runs` row is created by whoever starts the pipeline (spec 11.1
        step 7 -- `blogbrief run` in M6), which then seeds it as the ADK
        session's initial state. A stage that cannot find it has been wired
        up wrong, and says so rather than inventing a run.

        This is also where a run that came in through neither `blogbrief run`
        nor `PullStateAgent` -- `adk web`, a bare `Runner`, a future
        deployment shape -- gets a log handler: binding a run ID to a logging
        context nothing drains would be an empty gesture, and
        `ensure_logging_configured` yields to the CLI when the CLI got here
        first.
        """
        ensure_logging_configured()
        run_id = state.get(state_keys.RUN_ID)
        if not isinstance(run_id, str) or not run_id:
            raise BlogBriefError(
                f"session state has no {state_keys.RUN_ID!r}: the pipeline must create a "
                "runs record (spec 11.1) and seed it into the ADK session before the "
                "ingestion stages run"
            )
        set_run_id(run_id)
        return run_id

    def _fail_run(self, run_id: str, exc: BaseException, *, stderr: str | None = None) -> None:
        """Mark the run failed and store the error (spec 15.1).

        Best-effort: a failure while recording the failure must not mask the
        original error, so it is logged and swallowed.
        """
        try:
            with self._deps.session_scope() as session:
                run = run_records.get_run(session, run_id)
                if stderr is not None:
                    run_records.record_scan_output(session, run, stdout=None, stderr=stderr)
                run_records.finalize_run(
                    session,
                    run,
                    status=constants.RUN_STATUS_FAILED,
                    failure=run_records.RunFailure.from_exception(exc),
                )
        except Exception:  # noqa: BLE001 - never mask the original failure
            _logger.exception("could not record run failure for run %s", run_id)

    def _event(
        self,
        ctx: Any,
        *,
        text: str,
        state_delta: dict[str, Any],
    ) -> Event:
        """Build this stage's single output event."""
        return stage_event(self.name, ctx, text=text, state_delta=state_delta)

    def _with_heartbeat[T](self, ctx: Any, awaitable: Awaitable[T]) -> StageWork[T]:
        """Run this stage's work, emitting heartbeats from the configured interval.

        The convenience wrapper for the common case: a stage that already holds
        `deps.config` and so already knows the interval. `with_heartbeat` is the
        general form, and is what the two state-sync stages call.
        """
        return with_heartbeat(
            self.name,
            ctx,
            awaitable,
            interval_seconds=heartbeat_interval_seconds(self.deps.config),
        )


def stage_event(
    author: str,
    ctx: Any,
    *,
    text: str,
    state_delta: dict[str, Any],
) -> Event:
    """Build one stage's output event.

    `EventActions.state_delta` is how the ADK `Runner` persists state between
    sub-agents (`google/adk/runners.py` applies it through
    `session_service.append_event` as each event is yielded), so a later stage
    in the same `SequentialAgent` sees what this one wrote.

    A free function rather than only a method, because M7's state-sync stages
    are not `IngestionStageAgent`s -- `PullStateAgent` runs *before* the
    application database exists, so it cannot inherit run bookkeeping that
    reads it -- and they still have to emit the same kind of event.

    That is also why the per-stage memory probe hangs off *this* function
    rather than off `IngestionStageAgent._event`: every deterministic stage
    yields exactly one *output* event and every one of them is built here,
    including the two sync stages, and the push is precisely where the
    2026-08-14 kill landed. (A stage may now also yield heartbeats, which are
    built by `heartbeat_event` and deliberately do not sample memory: a reading
    per stage boundary is what makes consecutive lines attributable.)
    A stage boundary is the natural place to sample -- the reading is taken
    after the stage's work and before the next stage's, so consecutive lines
    attribute growth to the stage between them. `memory_probe` explains what
    the numbers mean and why every run carries them.
    """
    log_memory(author)
    return Event(
        invocation_id=ctx.invocation_id,
        author=author,
        branch=ctx.branch,
        content=genai_types.Content(role="model", parts=[genai_types.Part(text=text)]),
        actions=EventActions(state_delta=state_delta),
    )


# ---------------------------------------------------------------------------
# Heartbeats
# ---------------------------------------------------------------------------

#: Appended to a stage's name to author its heartbeats. A consumer, a log
#: reader, or a future `if event.author == "classify"` therefore never mistakes
#: a heartbeat for the stage's real output.
HEARTBEAT_AUTHOR_SUFFIX = "_heartbeat"

#: ...and the same distinction inside the content, for anyone reading text.
HEARTBEAT_TEXT_PREFIX = "[heartbeat]"

#: Interval of 0 (or `None`) means "do not emit heartbeats at all".
HEARTBEATS_DISABLED = 0.0

_heartbeat_logger = get_logger("sub_agents.heartbeat")


def heartbeat_author(stage_name: str) -> str:
    """The `Event.author` a stage's heartbeats carry."""
    return f"{stage_name}{HEARTBEAT_AUTHOR_SUFFIX}"


def heartbeat_interval_seconds(config: Config) -> float | None:
    """`processing.heartbeat_interval_seconds`, or `None` when disabled."""
    interval = config.processing.heartbeat_interval_seconds
    return None if interval <= HEARTBEATS_DISABLED else float(interval)


def heartbeat_event(
    stage_name: str,
    ctx: Any,
    *,
    sequence: int,
    elapsed_seconds: float,
) -> Event:
    """Build one inert keep-alive event for a stage that is still working.

    Three properties make it inert, and all three are load-bearing:

    1. **`partial=True`.** ADK's `Runner` yields partial events to the caller
       but does *not* append them to the session
       (`google/adk/runners.py`: `if event.partial is not True:
       await self.session_service.append_event(...)`), and `append_event` is
       the only thing that applies an event's `state_delta`. So a heartbeat
       cannot touch the state `SequentialAgent` threads between sub-agents even
       in principle -- not merely "its delta happens to be empty".
    2. **An empty `EventActions`.** No `state_delta`, no transfer, no escalation.
    3. **A distinct author.** `<stage>_heartbeat`, never `<stage>`.

    It carries no `usage_metadata`, no function call, and no `output`, so
    nothing downstream reads it as a stage's result. The synthesis `LlmAgent`
    is `include_contents='none'`, so the text cannot reach a prompt either.
    """
    return Event(
        invocation_id=ctx.invocation_id,
        author=heartbeat_author(stage_name),
        branch=ctx.branch,
        partial=True,
        content=genai_types.Content(
            role="model",
            parts=[
                genai_types.Part(
                    text=(
                        f"{HEARTBEAT_TEXT_PREFIX} {stage_name} still running "
                        f"({elapsed_seconds:.1f}s elapsed, beat {sequence})"
                    )
                )
            ],
        ),
        actions=EventActions(),
    )


class StageWork[T]:
    """One stage's unit of work, iterated for the heartbeats it emits.

    Used as::

        work = self._with_heartbeat(ctx, self._classify(run_id, ids))
        try:
            async for beat in work:
                yield beat
        except BlogBriefError as exc:
            ...
        result = work.result

    The `async for` is not decoration: an ADK stage is an async *generator*, so
    the only thing that can put bytes on the response stream while the stage
    works is the stage's own `yield`. A background task cannot do it. That is
    why this is an iterator over events with the result on the side, rather
    than the more obvious `await run_with_heartbeat(...)`.

    Cancellation is not intercepted. `CancelledError` and `GeneratorExit` both
    propagate untouched -- `PushStateAgent` depends on being able to see the
    first of those -- and the `finally` merely stops waiting.
    """

    _UNSET: Any = object()

    def __init__(
        self,
        stage_name: str,
        ctx: Any,
        awaitable: Awaitable[T],
        *,
        interval_seconds: float | None,
    ) -> None:
        self._stage_name = stage_name
        self._ctx = ctx
        self._awaitable = awaitable
        self._interval = interval_seconds
        self._result: Any = StageWork._UNSET
        self._beats = 0

    @property
    def beats(self) -> int:
        """How many heartbeats were emitted. Zero for any stage under the interval."""
        return self._beats

    @property
    def result(self) -> T:
        """What the awaitable returned. Only valid once iteration has finished."""
        if self._result is StageWork._UNSET:  # pragma: no cover - a caller bug
            raise BlogBriefError(
                f"the {self._stage_name!r} stage asked for its result before its work "
                "finished: iterate the StageWork to completion first"
            )
        return self._result  # type: ignore[no-any-return]

    def __aiter__(self) -> AsyncGenerator[Event, None]:
        return self._run()

    async def _run(self) -> AsyncGenerator[Event, None]:
        task = asyncio.ensure_future(self._awaitable)
        started = time.monotonic()
        try:
            while True:
                if self._interval is None:
                    self._result = await task
                    return
                try:
                    # `shield` so the timeout cancels *this wait*, never the
                    # work: `wait_for` cancels what it is given, and what it is
                    # given here is a throwaway wrapper.
                    self._result = await asyncio.wait_for(
                        asyncio.shield(task), self._interval
                    )
                except TimeoutError:
                    self._beats += 1
                    elapsed = time.monotonic() - started
                    _heartbeat_logger.info(
                        "heartbeat %d from stage %s: still working after %.1fs "
                        "(interval=%.1fs) -- the response stream stays open",
                        self._beats,
                        self._stage_name,
                        elapsed,
                        self._interval,
                    )
                    yield heartbeat_event(
                        self._stage_name,
                        self._ctx,
                        sequence=self._beats,
                        elapsed_seconds=elapsed,
                    )
                    continue
                return
        finally:
            # Reached on every path -- normal return, the work raising, the
            # consumer cancelling us, and `aclose()` throwing `GeneratorExit`
            # in at a `yield`. Cancelling a finished task is a no-op, so this
            # is only ever "stop waiting on what we started".
            if not task.done():
                task.cancel()


def with_heartbeat[T](
    stage_name: str,
    ctx: Any,
    awaitable: Awaitable[T],
    *,
    interval_seconds: float | None,
) -> StageWork[T]:
    """Wrap one stage's work so the response stream never goes silent.

    ### Why this exists (2026-08-22)

    The pipeline is invoked over a streaming response (`stream_query` /
    `:streamQuery`) and every deterministic stage emits **exactly one** event,
    at its boundary. A stage that runs longer than the stream's idle tolerance
    therefore leaves the socket silent for its whole duration.

    On 2026-08-22, on a brand-new engine (so a fresh container, and with a peak
    RSS of 378 MB against a 4 GiB ceiling, which rules OOM out by direct
    measurement):

        15:39:19.26  last event to reach the client (`candidate_discovery`)
        15:40:20     client: UNAVAILABLE: Stream removed (Socket closed)
                     -- 60.7s after that event
        15:41:46     server: `classify` COMPLETES and logs normally
                     -- 91s after the client had already given up
        15:41:51     server: logs stop mid-fetch; the run never completes

    The container was alive and working long after the socket closed, and
    `classify` had taken 147 seconds.

    ### This is a candidate fix *and* the experiment that discriminates

    **With one data point a ~60s idle timeout cannot be told apart from a ~64s
    total-elapsed limit**, because every stage before `classify` finished within
    4 seconds -- so the last event and the last possible moment of the
    invocation are only a few seconds apart, and either rule predicts what was
    observed. Emitting progress events discriminates between them: if the client
    now survives past ~64 seconds, total-elapsed is ruled out and idle-gap is
    confirmed. If the stream still dies at ~64s with heartbeats flowing, the
    limit is on total elapsed time and this change is not the fix (it remains a
    better diagnostic).

    Note also that a Cloud Scheduler (HTTP) invocation held a connection for
    363 seconds on that same day, so a 60s limit is **not universal across
    invocation paths**; the two paths may well fail differently.

    Args:
        stage_name: The stage's `name`. Heartbeats are authored
            `<stage_name>_heartbeat`.
        ctx: The ADK `InvocationContext` (only `invocation_id` and `branch` are
            read, so tests can pass any object with those two).
        awaitable: The stage's work. Pass `asyncio.shield(task)` to keep the
            underlying task running if this wrapper is cancelled --
            `PushStateAgent` does exactly that.
        interval_seconds: Seconds of silence before a heartbeat. `None`
            disables heartbeats entirely, in which case the work is simply
            awaited and no event is ever yielded.
    """
    return StageWork(stage_name, ctx, awaitable, interval_seconds=interval_seconds)


def utc_now() -> datetime:
    """Aware UTC "now", isolated so tests can monkeypatch one symbol."""
    return datetime.now(UTC)
