"""The synthesis stage's heartbeat (`sub_agents.base.HeartbeatingAgent`).

`with_heartbeat` covers every stage that is *ours*, because ours are async
generators that can yield a keep-alive while they work. Synthesis is ADK's
`LlmAgent`, so there is no `await` of ours to wrap: it was the one stage still
able to leave the response stream silent, and on the successful 2026-08-22 run
it was silent for 52.0 seconds against an idle ceiling bounded to
(31.6s, 60.7s]. `HeartbeatingAgent` drives the `LlmAgent`'s own generator and
beats in the gaps.

**Nothing here sleeps for a realistic interval**, for the reasons
`test_stage_heartbeat` gives: the interval is a parameter, so it is set to 20
milliseconds and the model is gated on an `asyncio.Event` the test controls.
That makes the ordering deterministic -- a heartbeat cannot arrive after the
real event -- without making the suite slow.
"""

from __future__ import annotations

import asyncio
import contextvars
import time
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from google.adk.agents import BaseAgent, LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.run_config import RunConfig
from google.adk.events import Event, EventActions
from google.adk.models.llm_request import LlmRequest
from google.adk.runners import InMemoryRunner
from google.adk.sessions import InMemorySessionService, Session
from google.genai import types as genai_types
from pydantic import PrivateAttr

from blogbrief.llm.fake import FakeLlm
from blogbrief.sub_agents.base import (
    HEARTBEAT_TEXT_PREFIX,
    HeartbeatingAgent,
    heartbeat_author,
)

APP_NAME = "blogbrief_synthesis_heartbeat"
USER_ID = "test-user"

#: Same trade-off as `test_stage_heartbeat.INTERVAL`.
INTERVAL = 0.02

#: An upper bound on any wait here. Reached only on a real hang.
TIMEOUT = 5.0

#: How many beats a test waits for before letting the model answer.
BEATS = 3

#: What the gated model finally answers. `FakeLlm`'s deterministic responder
#: dispatches on `config.response_schema`, and these agents set none.
BRIEF_TEXT = "a synthesized brief"

STAGE = "synthesize_stage"
AGENT = "synthesize"
BEAT_AUTHOR = heartbeat_author(AGENT)


# ---------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------


class GatedLlm(FakeLlm):
    """A `FakeLlm` that answers only once the test releases it.

    Deliberately not `asyncio.sleep(25)`: the question is "does the wrapper keep
    yielding while ADK is inside the model call", and an event the consumer sets
    answers it in milliseconds and deterministically -- the call cannot finish
    early and steal a beat.
    """

    _release: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)

    @property
    def release(self) -> asyncio.Event:
        return self._release

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[Any, None]:
        await self._release.wait()
        async for response in super().generate_content_async(llm_request, stream):
            yield response


class StubChild(BaseAgent):
    """A sub-agent whose every step the test drives by hand.

    Used where an `LlmAgent` would only add noise: what is under test is the
    wrapper's contract with *any* child generator -- that it never leaks the
    task driving it, and that the child's steps share one `contextvars.Context`.
    """

    _gates: list[asyncio.Event] = PrivateAttr(default_factory=list)
    _closed: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    _seen: list[Any] = PrivateAttr(default_factory=list)

    def __init__(self, *, name: str = AGENT, events: int = 1) -> None:
        super().__init__(name=name)
        self._gates = [asyncio.Event() for _ in range(events)]

    @property
    def gates(self) -> list[asyncio.Event]:
        """One per event; the child yields event *i* once `gates[i]` is set."""
        return self._gates

    @property
    def closed(self) -> asyncio.Event:
        """Set when the child's `finally` has run -- i.e. it was cleaned up."""
        return self._closed

    @property
    def seen(self) -> list[Any]:
        """What `PROBE` held at the start of each step, for the context test."""
        return self._seen

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Event, None]:
        try:
            for index, gate in enumerate(self._gates):
                self._seen.append(PROBE.get())
                PROBE.set(f"step-{index}")
                await gate.wait()
                yield Event(
                    invocation_id=ctx.invocation_id,
                    author=self.name,
                    branch=ctx.branch,
                    content=genai_types.Content(
                        role="model", parts=[genai_types.Part(text=f"event-{index}")]
                    ),
                    actions=EventActions(state_delta={"brief": f"event-{index}"}),
                )
        finally:
            self._closed.set()


#: Set by `StubChild` in one step and read in the next. If every `__anext__`
#: ran in its own copied context this would come back `None` every time.
PROBE: contextvars.ContextVar[str | None] = contextvars.ContextVar("probe", default=None)


# ---------------------------------------------------------------------------
# Assembly helpers
# ---------------------------------------------------------------------------


def llm_stage(
    *,
    responder: Any = None,
    interval: float | None = INTERVAL,
    gated: bool = True,
) -> tuple[HeartbeatingAgent, FakeLlm]:
    """A real `LlmAgent` named `synthesize`, wrapped in the stage that beats.

    `output_key` rather than `output_schema` only because the assertion this
    supports is "the state delta survived the pump", and `output_key` produces
    one from any text.
    """
    answer: Any = responder or (lambda request: BRIEF_TEXT)
    model: FakeLlm = GatedLlm(responder=answer) if gated else FakeLlm(responder=answer)
    child = LlmAgent(name=AGENT, model=model, output_key="brief")
    return HeartbeatingAgent(name=STAGE, child=child, interval_seconds=interval), model


def make_ctx(agent: BaseAgent) -> InvocationContext:
    """The smallest context ADK's `LlmAgent` will actually run in."""
    return InvocationContext(
        session_service=InMemorySessionService(),
        invocation_id="inv-synthesis-heartbeat",
        agent=agent,
        session=Session(id="s", app_name=APP_NAME, user_id=USER_ID),
        run_config=RunConfig(),
    )


def is_heartbeat(event: Event) -> bool:
    return event.author == BEAT_AUTHOR


def text_of(event: Event) -> str:
    parts = (event.content.parts or []) if event.content else []
    return "".join(part.text or "" for part in parts)


async def run_through_runner(
    stage: HeartbeatingAgent, model: FakeLlm, *, release_after: int | None = BEATS
) -> tuple[list[Event], Any]:
    """Drive the stage through a real `Runner`, releasing the model mid-flight.

    The `Runner` is the point: it is what decides that a `partial` event never
    reaches `session.events`, which is the whole reason a heartbeat is safe.
    """
    runner = InMemoryRunner(agent=stage, app_name=APP_NAME)
    session = await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id="synthesis-heartbeat"
    )
    message = genai_types.Content(role="user", parts=[genai_types.Part(text="go")])

    if release_after is None and isinstance(model, GatedLlm):
        model.release.set()

    events: list[Event] = []
    beats = 0
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session.id, new_message=message
    ):
        events.append(event)
        if is_heartbeat(event):
            beats += 1
            if release_after is not None and beats == release_after:
                assert isinstance(model, GatedLlm)
                model.release.set()

    stored = await runner.session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session.id
    )
    assert stored is not None
    return events, stored


# ---------------------------------------------------------------------------
# Cadence, and what a heartbeat is allowed to be
# ---------------------------------------------------------------------------


def test_a_slow_llm_agent_beats_until_its_own_event_arrives() -> None:
    """The point of the whole change: silence becomes a stream of keep-alives."""

    async def scenario() -> None:
        stage, model = llm_stage()
        started = time.monotonic()
        events, session = await asyncio.wait_for(
            run_through_runner(stage, model), TIMEOUT
        )
        elapsed = time.monotonic() - started

        beats = [event for event in events if is_heartbeat(event)]
        assert len(beats) >= BEATS
        # `wait_for` guarantees *at least* the interval per beat, never at most,
        # so the clock is only ever a lower bound.
        assert elapsed >= BEATS * INTERVAL

        # A heartbeat is inert, and all three properties are load-bearing.
        for sequence, beat in enumerate(beats, start=1):
            assert beat.partial is True
            assert beat.author == BEAT_AUTHOR == "synthesize_heartbeat"
            assert beat.actions.state_delta == {}
            assert beat.actions.transfer_to_agent is None
            assert beat.actions.escalate is None
            assert text_of(beat).startswith(HEARTBEAT_TEXT_PREFIX)
            assert f"beat {sequence}" in text_of(beat)

        # The real event still arrives, still last, still itself.
        assert not is_heartbeat(events[-1])
        assert events[-1].author == AGENT
        assert events[-1].partial is not True
        assert events[-1].actions.state_delta == {"brief": text_of(events[-1])}
        assert text_of(events[-1])
        assert session.state["brief"] == text_of(events[-1])

        # And no heartbeat was ever written down: the `Runner` does not append
        # a partial event, which is what keeps a beat structurally incapable of
        # touching the state `SequentialAgent` threads between sub-agents.
        assert [event.author for event in session.events if is_heartbeat(event)] == []
        assert AGENT in [event.author for event in session.events]

    asyncio.run(scenario())


def test_a_fast_llm_agent_emits_no_heartbeat() -> None:
    """A beat fires only past the interval, so ordinary stages cost nothing."""

    async def scenario() -> None:
        stage, model = llm_stage(gated=False)
        events, _ = await asyncio.wait_for(
            run_through_runner(stage, model, release_after=None), TIMEOUT
        )
        assert [event for event in events if is_heartbeat(event)] == []
        assert events[-1].author == AGENT

    asyncio.run(scenario())


def test_a_disabled_interval_emits_no_heartbeat_however_slow_the_model_is() -> None:
    """`processing.heartbeat_interval_seconds: 0` means off, not "off unless"."""

    async def scenario() -> None:
        stage, model = llm_stage(interval=None)
        assert stage.interval_seconds is None
        assert isinstance(model, GatedLlm)
        # Slower than several intervals would have been, and still silent.
        asyncio.get_running_loop().call_later(BEATS * INTERVAL, model.release.set)

        events, _ = await asyncio.wait_for(
            run_through_runner(stage, model, release_after=None), TIMEOUT
        )
        assert [event for event in events if is_heartbeat(event)] == []
        assert events[-1].author == AGENT

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Failure
# ---------------------------------------------------------------------------


def test_a_raising_llm_agent_propagates_and_the_beats_stop() -> None:
    """The wrapper adds no error handling: the child's failure is the stage's."""

    async def scenario() -> None:
        boom = RuntimeError("the model refused")
        stage, model = llm_stage(responder=lambda request: boom)
        assert isinstance(model, GatedLlm)
        asyncio.get_running_loop().call_later(BEATS * INTERVAL, model.release.set)

        events: list[Event] = []
        with pytest.raises(RuntimeError, match="the model refused"):
            async for event in stage.run_async(make_ctx(stage)):
                events.append(event)

        assert events, "the stream should have been kept alive before it failed"
        assert all(is_heartbeat(event) for event in events)
        # Nothing beats after the failure: the generator is finished.
        before = len(events)
        await asyncio.sleep(BEATS * INTERVAL)
        assert len(events) == before

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Teardown: the pending `__anext__` must never outlive the wrapper
# ---------------------------------------------------------------------------


def other_tasks() -> list[asyncio.Task[Any]]:
    return [
        task
        for task in asyncio.all_tasks()
        if task is not asyncio.current_task() and not task.done()
    ]


def test_aclose_at_a_heartbeat_leaves_no_pending_task() -> None:
    """A consumer that walks away mid-beat must not strand the child."""

    async def scenario() -> None:
        child = StubChild()
        stage = HeartbeatingAgent(name=STAGE, child=child, interval_seconds=INTERVAL)
        baseline = len(other_tasks())

        events = stage.run_async(make_ctx(stage))
        first = await asyncio.wait_for(events.__anext__(), TIMEOUT)
        assert is_heartbeat(first)
        # The child is mid-step, so the driving task is outstanding right now.
        assert len(other_tasks()) == baseline + 1

        await asyncio.wait_for(events.aclose(), TIMEOUT)

        assert child.closed.is_set(), "the child's own cleanup must have run"
        assert len(other_tasks()) == baseline

    asyncio.run(scenario())


def test_cancelling_the_consumer_leaves_no_pending_task() -> None:
    """Same for the harder case: the cancellation arrives at our own `await`."""

    async def scenario() -> None:
        child = StubChild()
        stage = HeartbeatingAgent(name=STAGE, child=child, interval_seconds=INTERVAL)
        baseline = len(other_tasks())
        drained: list[Event] = []

        async def consume() -> None:
            async for event in stage.run_async(make_ctx(stage)):
                drained.append(event)

        consumer = asyncio.ensure_future(consume())
        while not drained:
            await asyncio.sleep(0)
        consumer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(consumer, TIMEOUT)

        await asyncio.sleep(0)
        assert child.closed.is_set()
        assert len(other_tasks()) == baseline

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# The two things that make driving a generator by hand correct
# ---------------------------------------------------------------------------


def test_the_child_keeps_one_context_across_its_events() -> None:
    """Every `__anext__` runs in a `Task`, and a `Task` copies the context.

    Left to `asyncio.ensure_future`, each step would therefore get a *fresh*
    copy: nothing the child set in step 1 would survive into step 2, ADK's
    `record_agent_invocation` could not detach in a later step the OTel token it
    attached in an earlier one ("Failed to detach context"), and
    `logging_config.set_run_id` -- a `ContextVar`, set by the synthesis
    `before_model` callback -- would be lost the same way. The wrapper hands
    every step the same `contextvars.Context` instead.
    """

    async def scenario() -> None:
        child = StubChild(events=3)
        stage = HeartbeatingAgent(name=STAGE, child=child, interval_seconds=INTERVAL)
        for gate in child.gates:
            gate.set()

        events = [
            event
            async for event in stage.run_async(make_ctx(stage))
            if not is_heartbeat(event)
        ]

        assert [text_of(event) for event in events] == [
            "event-0",
            "event-1",
            "event-2",
        ]
        assert child.seen == [None, "step-0", "step-1"]

    asyncio.run(asyncio.wait_for(scenario(), TIMEOUT))


def test_the_wrapper_adopts_the_llm_agent_as_its_one_sub_agent() -> None:
    """An ADK agent has a single `parent_agent`, so the tree has to say so."""
    stage, _ = llm_stage()

    assert stage.sub_agents == [stage.child]
    assert stage.child.name == AGENT
    assert stage.child.parent_agent is stage
    assert stage.find_agent(AGENT) is stage.child
    assert stage.root_agent is stage
