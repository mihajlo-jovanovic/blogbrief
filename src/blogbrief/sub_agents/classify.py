"""`ClassifyPreviewsAgent`: preliminary classification (spec 11.8, plan §3).

As with M3's and M4's stages, this class is bookkeeping only. Every decision
lives in `blogbrief.llm.classification`, so the whole of spec 11.8 is testable
without an ADK `Runner`.

### Why this is a `BaseAgent` and not a bare `LlmAgent`

Plan §3 sketches this stage as `LlmAgent(output_schema=ClassificationBatch,
output_key="scores")` "batched <= `classification_batch_size`". Those two
requirements are in tension: a `SequentialAgent` runs each sub-agent exactly
once, so a bare `LlmAgent` gets exactly one model call, and 250 candidates
(spec 18's burst ceiling) at a batch size of 10 need 25. Plan §3 rule 1 already
resolves the identical problem for summarization -- "a custom `BaseAgent` that
iterates ... and drives a summarizer `LlmAgent` (or direct ... call with the
same schema) per article" -- and this stage follows it.

One alternative was tried and rejected: keep the `LlmAgent`, run it once per
batch from a driver, and pass the batch through session state
(`state["classify_batch_ids"]`) so the agent's `InstructionProvider` could read
that batch out of SQLite. It works, but only because the ADK `Runner` happens
to apply an event's `state_delta` before pulling the next event out of the
driver's generator. Making 25 model calls depend on the framework's event-loop
ordering is not a trade worth making for a stage whose observable behavior is
identical either way. The plan's intent -- Pydantic `output_schema`, no
transcript leakage, prompts versioned, IDs in state -- is preserved: the driven
call goes through ADK's own `LlmRequest.set_output_schema` and carries no prior
contents at all, which is strictly stronger than `include_contents='none'`.

Reads `state["to_classify_ids"]` (M3's output) and writes
`state["to_fetch_ids"]` plus `state["scores"]`, a flat count summary. Article
titles, excerpts, and bodies never enter session state (plan §3 rule 3).
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence
from typing import Any

from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.models.base_llm import BaseLlm
from pydantic import PrivateAttr

from blogbrief import constants
from blogbrief.errors import BlogBriefError
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.llm import classification
from blogbrief.llm.classification import ClassificationOutcome
from blogbrief.llm.client import StructuredLlmClient
from blogbrief.logging_config import get_logger
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.base import IngestionStageAgent, utc_now

_logger = get_logger("sub_agents.classify")

DEFAULT_AGENT_NAME = "classify"


class ClassificationError(BlogBriefError):
    """Every classification batch failed (the LLM analogue of spec 11.6's clause)."""

    error_code = "CLASSIFICATION_ALL_BATCHES_FAILED"


class ClassifyPreviewsAgent(IngestionStageAgent):
    """Scores article previews and applies spec 11.8's fetch rule."""

    _client: StructuredLlmClient | None = PrivateAttr(default=None)
    _model: str | BaseLlm | None = PrivateAttr(default=None)
    _eligible_states: tuple[str, ...] = PrivateAttr(default=classification.ELIGIBLE_STATES)
    _fail_when_all_batches_fail: bool = PrivateAttr(default=True)

    def __init__(
        self,
        *,
        deps: IngestionDependencies,
        name: str = DEFAULT_AGENT_NAME,
        client: StructuredLlmClient | None = None,
        model: str | BaseLlm | None = None,
        eligible_states: Sequence[str] | None = None,
        fail_when_all_batches_fail: bool = True,
    ) -> None:
        """
        Args:
            deps: M3's dependency bundle (config, ingestion adapter, sessions).
            client: The model seam. Injecting one built around a `FakeLlm` is
                how the tests stay entirely offline. When omitted, one is built
                from configuration on first use.
            model: A model string or `BaseLlm` to build the client around,
                overriding `llm.classification_model`. Ignored when `client` is
                given.
            eligible_states: Overrides which `articles.status` values may be
                classified.
            fail_when_all_batches_fail: When every batch failed, escalate to a
                run-level failure. Off, the run continues and the articles are
                retried tomorrow.
        """
        super().__init__(deps=deps, name=name)
        self._client = client
        self._model = model
        self._eligible_states = tuple(
            eligible_states if eligible_states is not None else classification.ELIGIBLE_STATES
        )
        self._fail_when_all_batches_fail = fail_when_all_batches_fail

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        run_id = self._activate_run(state)
        article_ids = _coerce_id_list(state.get(state_keys.TO_CLASSIFY_IDS))

        _logger.info(
            "classification stage starting: %s article(s) from the previous stage, "
            "eligible states=%s",
            "all eligible" if article_ids is None else len(article_ids),
            ", ".join(self._eligible_states),
        )

        # 25 sequential model calls with no event between them is exactly the
        # silence that closed the 2026-08-22 stream (`base.with_heartbeat`):
        # this stage took 147s and emitted nothing for 147s.
        work = self._with_heartbeat(ctx, self._classify(run_id, article_ids))
        try:
            async for beat in work:
                yield beat
        except BlogBriefError as exc:
            self._fail_run(run_id, exc)
            _logger.error("classification stage failed: %s", exc.message)
            raise
        result = work.result

        if self._fail_when_all_batches_fail and result.all_batches_failed:
            failure = ClassificationError(
                f"every classification batch failed: {result.batches} batch(es), "
                f"{result.considered} article(s); errors={result.errors}"
            )
            self._fail_run(run_id, failure)
            _logger.error("classification stage failed: %s", failure.message)
            raise failure

        summary = _summarize(result)
        yield self._event(
            ctx,
            text=(
                f"{summary['scored']} article(s) classified; "
                f"{summary['to_fetch']} to fetch, {summary['irrelevant']} irrelevant."
            ),
            state_delta={
                state_keys.TO_FETCH_IDS: list(result.to_fetch_ids),
                state_keys.SCORES: summary,
            },
        )

    async def _classify(
        self, run_id: str, article_ids: list[str] | None
    ) -> ClassificationOutcome:
        """One session for the pass, but *one transaction per batch*.

        Not one transaction around the whole pass: since 2026-07-27
        `classify_previews` commits after each batch, so 25 sequential batches
        are no longer an all-or-nothing unit of work (spec 15.4).
        `session_scope`'s own commit/rollback still bounds whatever the stage
        had not yet committed when it stopped.

        The database session is held across `await` points, which is safe
        because the loop is sequential and nothing inside a model call touches
        the session.
        """
        client = self._resolve_client()
        with self.deps.session_scope() as session:
            return await classification.classify_previews(
                session,
                config=self.deps.config,
                client=client,
                run_id=run_id,
                article_ids=article_ids,
                eligible_states=self._eligible_states,
                now=utc_now(),
            )

    def _resolve_client(self) -> StructuredLlmClient:
        """Build the client once, lazily.

        Lazily so that constructing the agent -- which `agent.py`'s module-level
        `root_agent` does at import time -- never needs a configured model. A
        missing `llm.classification_model` fails the run that needs it, not the
        import (spec 14.1: `validate` makes no provider call).
        """
        if self._client is None:
            self._client = StructuredLlmClient.from_config(
                self.deps.config,
                constants.LLM_OPERATION_CLASSIFICATION,
                model=self._model,
            )
        return self._client


def _summarize(result: ClassificationOutcome) -> dict[str, Any]:
    """A flat, JSON-safe summary -- counts and codes, no titles, no excerpts."""
    return {
        "considered": result.considered,
        "scored": len(result.scored_ids),
        "to_fetch": len(result.to_fetch_ids),
        "irrelevant": len(result.irrelevant_ids),
        "feed_complete": len(result.feed_complete_ids),
        "unscored": len(result.unscored_ids),
        "batches": result.batches,
        "failed_batches": result.failed_batches,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "errors": dict(result.errors),
    }


def _coerce_id_list(value: object) -> list[str] | None:
    """`None` means "every article in an eligible state"."""
    if value is None:
        return None
    if isinstance(value, list | tuple):
        return [str(item) for item in value]
    return None


__all__ = ["DEFAULT_AGENT_NAME", "ClassificationError", "ClassifyPreviewsAgent"]
