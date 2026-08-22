"""`SummarizeArticlesAgent`: full-content score + summary (spec 11.11, plan §3).

Plan §3 rule 1 in full: "`SummarizeArticlesAgent` is a custom `BaseAgent` that
iterates over fetched articles and drives a summarizer `LlmAgent` (or direct
... call with the same schema) **per article**, with bounded concurrency
(`summarization_concurrency`). `LoopAgent` was considered and rejected: its loop
condition model fits retry-until-done, not data-driven fan-out."

This is that agent. As with every other stage it is bookkeeping only -- the
work is `blogbrief.llm.summarization.summarize_articles`, which is where the
fan-out, the semaphore, and every database write live.

Reads `state["fetched_ids"]`, writes `state["summary_ids"]` plus
`state["summarization"]`, a flat count summary. Article bodies are read from
`articles.extracted_content` and go nowhere near session state (plan §3
rule 3).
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
from blogbrief.llm import summarization
from blogbrief.llm.client import StructuredLlmClient
from blogbrief.llm.summarization import SummarizationOutcome
from blogbrief.logging_config import get_logger
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.base import IngestionStageAgent, utc_now

_logger = get_logger("sub_agents.summarize")

DEFAULT_AGENT_NAME = "summarize_articles"


class SummarizationError(BlogBriefError):
    """Every article with content failed to summarize."""

    error_code = "SUMMARIZATION_ALL_FAILED"


class SummarizeArticlesAgent(IngestionStageAgent):
    """Scores and summarizes each fetched article in its own call (spec 11.11)."""

    _client: StructuredLlmClient | None = PrivateAttr(default=None)
    _model: str | BaseLlm | None = PrivateAttr(default=None)
    _eligible_states: tuple[str, ...] = PrivateAttr(default=summarization.ELIGIBLE_STATES)
    _fail_when_all_failed: bool = PrivateAttr(default=False)

    def __init__(
        self,
        *,
        deps: IngestionDependencies,
        name: str = DEFAULT_AGENT_NAME,
        client: StructuredLlmClient | None = None,
        model: str | BaseLlm | None = None,
        eligible_states: Sequence[str] | None = None,
        fail_when_all_failed: bool = False,
    ) -> None:
        """
        Args:
            deps: M3's dependency bundle (config, ingestion adapter, sessions).
            client: The model seam; inject one around a `FakeLlm` to stay
                offline. Built from configuration on first use when omitted.
            model: Overrides `llm.summarization_model`. Ignored with `client`.
            eligible_states: Overrides which `articles.status` values may be
                summarized.
            fail_when_all_failed: Off by default, unlike the classification and
                content stages. Spec 11.16 makes "no articles qualified" a
                *successful* run that still produces a report, and a day on
                which every summary was refused is indistinguishable from that
                as far as the report is concerned. A caller that would rather
                know can turn it on.
        """
        super().__init__(deps=deps, name=name)
        self._client = client
        self._model = model
        self._eligible_states = tuple(
            eligible_states if eligible_states is not None else summarization.ELIGIBLE_STATES
        )
        self._fail_when_all_failed = fail_when_all_failed

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        run_id = self._activate_run(state)
        article_ids = _coerce_id_list(state.get(state_keys.FETCHED_IDS))

        _logger.info(
            "summarization stage starting: %s article(s) from the previous stage, "
            "eligible states=%s, concurrency=%d",
            "all eligible" if article_ids is None else len(article_ids),
            ", ".join(self._eligible_states),
            self.deps.config.processing.summarization_concurrency,
        )

        work = self._with_heartbeat(ctx, self._summarize(run_id, article_ids))
        try:
            async for beat in work:
                yield beat
        except BlogBriefError as exc:
            self._fail_run(run_id, exc)
            _logger.error("summarization stage failed: %s", exc.message)
            raise
        result = work.result

        if self._fail_when_all_failed and result.all_failed:
            failure = SummarizationError(
                f"every article failed to summarize: {result.considered} article(s); "
                f"errors={result.errors}"
            )
            self._fail_run(run_id, failure)
            _logger.error("summarization stage failed: %s", failure.message)
            raise failure

        summary = _summarize(result)
        yield self._event(
            ctx,
            text=(
                f"{summary['summarized']} article(s) summarized; {summary['failed']} failed."
            ),
            state_delta={
                state_keys.SUMMARY_IDS: list(result.summary_ids),
                state_keys.SUMMARIZATION: summary,
            },
        )

    async def _summarize(
        self, run_id: str, article_ids: list[str] | None
    ) -> SummarizationOutcome:
        """One session for the pass, but *one transaction per article*.

        Not one transaction around the whole pass: since 2026-07-27
        `summarize_articles` commits each article as its call returns, so a run
        killed mid-stage keeps the summaries it already produced (spec 15.4).
        `session_scope`'s own commit/rollback still bounds whatever the stage
        had not yet committed when it stopped.

        The session is held across `await` points. That is safe because the
        fan-out is coroutines on one event loop and every write happens in a
        stretch of code with no `await` in it -- see `llm.summarization`'s
        module docstring, which is where that invariant is stated and must be
        preserved.
        """
        client = self._resolve_client()
        with self.deps.session_scope() as session:
            return await summarization.summarize_articles(
                session,
                config=self.deps.config,
                client=client,
                run_id=run_id,
                article_ids=article_ids,
                eligible_states=self._eligible_states,
                now=utc_now(),
            )

    def _resolve_client(self) -> StructuredLlmClient:
        """Build the client once, lazily (see `classify.ClassifyPreviewsAgent`)."""
        if self._client is None:
            self._client = StructuredLlmClient.from_config(
                self.deps.config,
                constants.LLM_OPERATION_SUMMARY,
                model=self._model,
            )
        return self._client


def _summarize(result: SummarizationOutcome) -> dict[str, Any]:
    """A flat, JSON-safe summary -- counts and codes, no summaries, no bodies."""
    return {
        "considered": result.considered,
        "summarized": len(result.summary_ids),
        "failed": len(result.failed_ids),
        "empty_body": len(result.skipped_empty_body),
        "calls": len(result.records),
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


__all__ = ["DEFAULT_AGENT_NAME", "SummarizationError", "SummarizeArticlesAgent"]
