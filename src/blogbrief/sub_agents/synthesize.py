"""The daily-synthesis stage: a real `LlmAgent` (spec 11.14, plan §3).

Spec 13.5 makes synthesis "one call per report", which is exactly what a
`SequentialAgent` gives a sub-agent, so this stage needs no driver and is the
plan's `LlmAgent` verbatim:

    LlmAgent(output_schema=DailyBrief, output_key="brief", include_contents='none')

Three ADK mechanisms carry the weight, all verified against the installed
`google-adk==2.5.0`:

1. **`instruction` as an `InstructionProvider`** rather than a template string.
   `LlmAgent.canonical_instruction` returns `(text, bypass_state_injection)`
   and sets the flag to `True` for a callable
   (`google/adk/agents/llm_agent.py:696`), so ADK does *not* run the result
   through `inject_session_state`. That matters: the provider's output embeds
   article summaries, and a summary containing `{anything}` would otherwise be
   treated as a state placeholder. The provider reads IDs from session state
   and the text itself from SQLite, so no summary ever enters state (plan §3
   rule 3).
2. **`static_instruction` + `instruction` together.** When both are set, ADK
   appends the static half to the system instruction and the dynamic half as a
   *user* content (`flows/llm_flows/instructions.py:_build_instructions`). That
   is the same instructions-in-system / untrusted-data-in-user split
   `llm.client.StructuredLlmClient` builds by hand, and spec 17 is the reason
   for it.
3. **`before_model_callback` / `after_model_callback`** for the `llm_calls`
   telemetry row and for spec 11.14's mandatory rejection of unknown or
   duplicate article IDs. The after-callback is the only place that sees the
   raw response together with `usage_metadata`.

`include_contents='none'` is set per plan §3 rule 4.
"""

from __future__ import annotations

import time

from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types as genai_types
from pydantic import ValidationError

from blogbrief import constants
from blogbrief.config import Config
from blogbrief.db.repositories import record_llm_call
from blogbrief.errors import BlogBriefError, LLMInvalidStructuredOutput
from blogbrief.ingestion.dependencies import IngestionDependencies
from blogbrief.llm import synthesis
from blogbrief.llm.client import (
    error_for_response_code,
    model_for,
    usage_from_metadata,
)
from blogbrief.logging_config import get_logger, set_run_id
from blogbrief.prompts import synthesize as synthesize_prompt
from blogbrief.schemas import DailyBrief
from blogbrief.sub_agents import state_keys

_logger = get_logger("sub_agents.synthesize")

DEFAULT_AGENT_NAME = "synthesize"


class SynthesisStage:
    """The database-aware collaborators of the synthesis `LlmAgent`.

    Held as a plain object rather than on the agent: `LlmAgent` is a pydantic
    model with `extra='forbid'`, so it cannot carry ad-hoc attributes, and its
    `instruction` / `*_model_callback` fields are exactly the hooks that need
    these collaborators. One instance serves one agent.

    Per-invocation bookkeeping (the call's start time and the article IDs the
    prompt actually used) is keyed by `invocation_id`, so two overlapping
    invocations of the same assembled agent cannot mix up each other's
    telemetry.
    """

    def __init__(
        self,
        *,
        deps: IngestionDependencies,
        model_name: str = "unknown",
        word_budget: int | None = None,
    ) -> None:
        self._deps = deps
        self._model_name = model_name
        self._word_budget = word_budget
        self._started: dict[str, float] = {}
        self._prompt_ids: dict[str, tuple[str, ...]] = {}

    # -- instruction -------------------------------------------------------

    def instruction(self, ctx: ReadonlyContext) -> str:
        """Build the synthesis user turn from state IDs plus SQLite.

        Reads `state["selected_ids"]` -- M6's `RankSelectAgent` output, the
        articles spec 11.14 says to use and only use -- and falls back to
        `state["summary_ids"]` while that stage does not exist yet. That
        fallback *is* the M6 seam: when the selector lands, the key it writes is
        already the preferred one and nothing here changes.
        """
        state = ctx.state
        article_ids = _coerce_id_list(state.get(state_keys.SELECTED_IDS))
        source = state_keys.SELECTED_IDS
        if article_ids is None:
            article_ids = _coerce_id_list(state.get(state_keys.SUMMARY_IDS)) or []
            source = state_keys.SUMMARY_IDS

        with self._deps.session_scope() as session:
            prompt = synthesis.build_prompt_for(
                session,
                article_ids,
                config=self._deps.config,
                word_budget=self._word_budget,
            )

        self._prompt_ids[ctx.invocation_id] = prompt.article_ids
        _logger.info(
            "synthesis stage: %d article(s) from state[%r] (%d usable), budget=%d words",
            len(article_ids),
            source,
            len(prompt.article_ids),
            self._word_budget or self._deps.config.editorial.report_word_budget,
        )
        return prompt.payload

    # -- callbacks ---------------------------------------------------------

    def before_model(
        self, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> LlmResponse | None:
        """Start the stopwatch. Returning `None` lets the call proceed."""
        run_id = callback_context.state.get(state_keys.RUN_ID)
        if isinstance(run_id, str) and run_id:
            set_run_id(run_id)
        self._started[callback_context.invocation_id] = time.monotonic()
        return None

    def after_model(
        self, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> LlmResponse | None:
        """Record `llm_calls`, then enforce spec 11.14's ID rules.

        Raising here aborts the invocation, which is the correct severity: there
        is exactly one synthesis call per report, so an unusable response means
        there is no report to render.
        """
        invocation_id = callback_context.invocation_id
        started = self._started.pop(invocation_id, None)
        latency_ms = 0 if started is None else max(0, round((time.monotonic() - started) * 1000))
        article_ids = self._prompt_ids.pop(invocation_id, ())
        run_id = callback_context.state.get(state_keys.RUN_ID)

        error: BlogBriefError | None = None
        brief: DailyBrief | None = None
        if llm_response.error_code:
            error = error_for_response_code(
                str(llm_response.error_code), llm_response.error_message
            )
        else:
            try:
                brief = _parse_brief(llm_response)
                synthesis.require_valid_brief(brief, article_ids)
            except BlogBriefError as exc:
                error = exc

        self._record(
            run_id,
            article_count=len(article_ids),
            latency_ms=latency_ms,
            usage=llm_response.usage_metadata,
            error=error,
        )

        if error is not None:
            _logger.error("synthesis stage failed: %s", error.message)
            raise error

        if brief is None:  # pragma: no cover - set on every non-error path
            return None
        _logger.info(
            "synthesis stage finished: %d section(s), %d article(s) placed, %d noted",
            len(brief.sections),
            sum(len(section.article_ids) for section in brief.sections),
            len(brief.worth_noting_article_ids),
        )
        return None

    def _record(
        self,
        run_id: object,
        *,
        article_count: int,
        latency_ms: int,
        usage: genai_types.GenerateContentResponseUsageMetadata | None,
        error: BlogBriefError | None,
    ) -> None:
        """Append the `llm_calls` row (spec 9.2), best-effort.

        Best-effort because a telemetry write must never be the reason a run
        fails, and must never mask the real error it was recording.
        """
        if not isinstance(run_id, str) or not run_id:
            _logger.warning("synthesis telemetry skipped: session state has no run_id")
            return

        input_tokens, output_tokens = usage_from_metadata(usage)
        try:
            with self._deps.session_scope() as session:
                record_llm_call(
                    session,
                    run_id=run_id,
                    operation=constants.LLM_OPERATION_SYNTHESIS,
                    provider=self._deps.config.llm.provider,
                    model=self._model_label(),
                    prompt_version=synthesize_prompt.VERSION,
                    article_count=article_count,
                    latency_ms=latency_ms,
                    status=(
                        constants.LLM_CALL_STATUS_FAILED
                        if error
                        else constants.LLM_CALL_STATUS_SUCCEEDED
                    ),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    error_code=error.error_code if error else None,
                )
        except Exception:  # noqa: BLE001 - never mask the original outcome
            _logger.exception("could not record the synthesis llm_calls row")

    def _model_label(self) -> str:
        """The model name for telemetry, as the agent was constructed with it."""
        return self._model_name or "unknown"


def build_synthesize_agent(
    *,
    deps: IngestionDependencies,
    name: str = DEFAULT_AGENT_NAME,
    model: str | BaseLlm | None = None,
    word_budget: int | None = None,
) -> LlmAgent:
    """Assemble the synthesis `LlmAgent` (spec 11.14, plan §3).

    Args:
        deps: M3's dependency bundle. The stage needs its config and sessions.
        model: A model string or `BaseLlm`, overriding `llm.synthesis_model`.
            Tests pass a `FakeLlm`; the deployed path passes nothing and gets
            the configured Gemini model string.
        word_budget: Overrides `editorial.report_word_budget`. M6's selector
            computes the real allocation.

    Raises:
        LLMConfigurationError: `llm.synthesis_model` is unset or still holds an
            unresolved placeholder, and no `model` was supplied. Unlike the two
            driven stages this one resolves eagerly, because `LlmAgent.model` is
            a constructor field rather than something looked up per call.
    """
    resolved = (
        model
        if model is not None
        else model_for(deps.config, constants.LLM_OPERATION_SYNTHESIS)
    )
    stage = SynthesisStage(
        deps=deps,
        model_name=resolved if isinstance(resolved, str) else resolved.model,
        word_budget=word_budget,
    )

    return LlmAgent(
        name=name,
        model=resolved,
        # Plan §3 rule 4: no earlier stage's transcript reaches this prompt.
        include_contents="none",
        # Plan §3 rule 2: a Pydantic model, never a bare list.
        output_schema=DailyBrief,
        output_key=state_keys.BRIEF,
        static_instruction=synthesize_prompt.SYSTEM_INSTRUCTION,
        instruction=stage.instruction,
        before_model_callback=stage.before_model,
        after_model_callback=stage.after_model,
        generate_content_config=_generate_config(deps.config),
    )


def _generate_config(config: Config) -> genai_types.GenerateContentConfig:
    """`llm.temperature` -- 0 by default, because the brief must reproduce."""
    return genai_types.GenerateContentConfig(temperature=config.llm.temperature)


def _parse_brief(llm_response: LlmResponse) -> DailyBrief:
    """Validate the response against `DailyBrief` (spec 13.2).

    ADK also does this when it writes `output_key`, but that happens *after*
    this callback, and spec 11.14's rejection has to run before an invalid
    brief reaches session state.
    """
    text = ""
    if llm_response.content and llm_response.content.parts:
        text = "".join(
            part.text for part in llm_response.content.parts if part.text and not part.thought
        )
    if not text.strip():
        raise LLMInvalidStructuredOutput("synthesis returned an empty response body")
    try:
        return DailyBrief.model_validate_json(text)
    except ValidationError as exc:
        raise LLMInvalidStructuredOutput(
            f"the synthesis JSON did not match DailyBrief: {exc.error_count()} error(s)"
        ) from exc


def _coerce_id_list(value: object) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, list | tuple):
        return [str(item) for item in value]
    return None


__all__ = ["DEFAULT_AGENT_NAME", "SynthesisStage", "build_synthesize_agent"]
