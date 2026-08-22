"""Shared plumbing for the deterministic ADK stages.

Verified against the installed `google-adk==2.5.0`
(`.venv/lib/python3.12/site-packages/google/adk/agents/base_agent.py`):
`BaseAgent` is a pydantic model whose `model_config` sets
`extra='forbid'` (line ~93), so injected collaborators cannot simply be
assigned as ad-hoc attributes. They are held in a pydantic `PrivateAttr`
instead, which keeps the model's declared field set (and therefore ADK's
own serialization of it) untouched.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from google.adk.agents import BaseAgent
from google.adk.events import Event, EventActions
from google.genai import types as genai_types
from pydantic import PrivateAttr

from blogbrief import constants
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
    yields exactly one event and every one of them is built here, including the
    two sync stages, and the push is precisely where the 2026-08-14 kill landed.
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


def utc_now() -> datetime:
    """Aware UTC "now", isolated so tests can monkeypatch one symbol."""
    return datetime.now(UTC)
