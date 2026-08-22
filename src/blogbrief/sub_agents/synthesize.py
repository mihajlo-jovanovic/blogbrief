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

`include_contents='none'` is set per plan §3 rule 4. That is also what keeps
the stage heartbeats (`sub_agents.base.with_heartbeat`) out of this prompt: no
earlier event's content reaches it, heartbeats included.

### This stage now has a heartbeat too, and here is what it cost

Every other stage in the pipeline is one of ours: an async generator whose own
`yield` can put a keep-alive event on the response stream while it works. This
one is ADK's `LlmAgent`. Its `_run_async_impl` is ADK's code, it makes the model
call itself, and nothing of ours sits between the request going out and the
response coming back -- so there is no `await` here to wrap and no generator of
ours to yield from. It was, until 2026-08-22, the one uncovered stage.

**The precondition for fixing it is now met.** This docstring used to decline
the fix as "not a trade worth making before the heartbeats have shown whether an
idle gap is the mechanism at all". They have: the gap is per-*idle-interval*,
not per-invocation. A 60.7s gap killed the socket, a 31.61s gap survived it, so
the threshold is bounded to (31.6s, 60.7s]; and `classify` then ran 178s under
38 heartbeats where it had previously died. On the same successful run,
synthesis was silent from 16:41:32.15 to 16:42:24.18 -- **52.0 seconds**. It
cleared a ceiling of at most 60.7s by single-digit seconds. It is the next thing
to break, and nothing about it is under our control: the brief's size is set by
`report_word_budget` and the latency by the model.

`build_synthesize_stage` is the fix. It wraps the `LlmAgent` in
`base.HeartbeatingAgent`, which drives `llm_agent.run_async(ctx)` -- the
child's own async generator, no queue -- and yields a `synthesize_heartbeat`
event every `processing.heartbeat_interval_seconds` while that generator is
between events. `HeartbeatingAgent`'s docstring has the design and the three
properties that make driving a generator by hand correct: `shield`, never
re-entering a pending `__anext__`, and one shared `contextvars.Context` for
every step (without which ADK's own OpenTelemetry span cannot be detached and
`set_run_id` stops reaching this stage's logs).

The three risks this docstring named as reasons to defer were checked against
the installed `google-adk==2.5.0`, and none of them survived contact:

1. **Agent-state events.** The wrapper emits none, exactly like the eight
   hand-written stages beside it. The `LlmAgent`'s own end-of-agent event
   (`llm_agent.py:563-570`) passes through untouched, and heartbeats cannot
   pollute the record because they are `partial=True` and the `Runner` never
   appends a partial event to the session -- so
   `InvocationContext.populate_invocation_agent_states`, which rebuilds
   `agent_states` by walking *session* events, cannot see one.
2. **`should_pause_invocation`.** It is the parent's check, not the child's:
   `SequentialAgent._run_async_impl` calls it on every event a sub-agent yields,
   and it still does -- on the same events, in the same order. It returns False
   unless an event carries `long_running_tool_ids` *and* function calls, which
   an `output_schema` response and a heartbeat both structurally cannot.
3. **Resumability.** The wrapper holds exactly one child, so the granularity is
   unchanged: `SequentialAgent` records the wrapper's name as
   `current_sub_agent` instead of the child's, and re-entering the wrapper
   re-enters the child with the same `ctx`, whose `_load_agent_state` still
   reads the child's own unchanged name. It is also moot in practice --
   `ctx.is_resumable` requires an `App` carrying a `ResumabilityConfig`, and
   neither `blogbrief run`'s `Runner` nor the deployed `AdkApp` supplies one.

What *does* change: the wrapper is a second agent, so ADK opens a second
`record_agent_invocation` span per synthesis, and the pipeline's eighth
sub-agent is now named `synthesize_stage`. The `LlmAgent` keeps the name
`synthesize`, so **every event on the wire still reads exactly as it did** --
the brief is still authored `synthesize`, and heartbeats are authored after the
child, never after the wrapper.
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
from blogbrief.sub_agents.base import HeartbeatingAgent, heartbeat_interval_seconds

_logger = get_logger("sub_agents.synthesize")

DEFAULT_AGENT_NAME = "synthesize"

#: The `HeartbeatingAgent` wrapping it, and therefore the name the pipeline's
#: eighth sub-agent carries. Distinct from `DEFAULT_AGENT_NAME` because ADK
#: agent names must be unique in the tree -- and it is the *inner* name that
#: stays `synthesize`, because that is the one that reaches the wire.
DEFAULT_STAGE_NAME = "synthesize_stage"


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

    Returns the bare `LlmAgent`. The pipeline uses `build_synthesize_stage`,
    which wraps this in the heartbeat the model call cannot emit for itself --
    see the module docstring.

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


def build_synthesize_stage(
    *,
    deps: IngestionDependencies,
    name: str = DEFAULT_STAGE_NAME,
    agent_name: str = DEFAULT_AGENT_NAME,
    model: str | BaseLlm | None = None,
    word_budget: int | None = None,
    interval_seconds: float | None = None,
) -> HeartbeatingAgent:
    """`build_synthesize_agent`, plus the keep-alive the model call cannot emit.

    This is what `agent.py` puts in the pipeline; `build_synthesize_agent` is
    the `LlmAgent` on its own, which is what the stage's own tests drive and
    what anyone reaching for `output_schema` or `generate_content_config`
    wants. Two builders rather than one because the wrapper is a transport
    concern -- it has nothing to say about synthesis -- and because an
    `LlmAgent` may be adopted as a sub-agent exactly once, so a test that wants
    the bare agent has to be handed a fresh one rather than reaching inside an
    assembled tree.

    Args:
        deps: As `build_synthesize_agent`. Also supplies the default interval.
        name: The wrapper's name, and so the pipeline stage's name.
        agent_name: The wrapped `LlmAgent`'s name. This is the one that reaches
            the wire, as the brief event's author and as the stem of
            `synthesize_heartbeat`, so it is left alone by default.
        model: As `build_synthesize_agent`.
        word_budget: As `build_synthesize_agent`.
        interval_seconds: Overrides `processing.heartbeat_interval_seconds`.
            `None` means "use the configured value" (which is itself allowed to
            be 0, i.e. heartbeats off); tests pass a small number.
    """
    return HeartbeatingAgent(
        name=name,
        child=build_synthesize_agent(
            deps=deps, name=agent_name, model=model, word_budget=word_budget
        ),
        interval_seconds=(
            heartbeat_interval_seconds(deps.config)
            if interval_seconds is None
            else interval_seconds
        ),
    )


def _generate_config(config: Config) -> genai_types.GenerateContentConfig:
    """`llm.temperature`, plus the wall-clock ceiling this stage used to lack.

    Temperature is 0 by default, because the brief must reproduce.

    ### The timeout, and why it is expressed here

    The 2026-07-27 incident (LEARNINGS, M6) was three summarization calls
    parked forever on connections a network interruption had killed without a
    reset. The fix was `llm.request_timeout_seconds`, applied by
    `StructuredLlmClient._generate_bounded` -- which covers classification and
    summarization, because those are *driven* calls. Synthesis is a real
    `LlmAgent`, so ADK makes the call and nothing of ours wraps the await: it
    was the one LLM call in the pipeline with no ceiling at all.

    Three routes were checked against the installed
    `google-adk==2.5.0`/`google-genai`, and only one of them is both correct
    and non-invasive:

    1. **`Gemini(http_options=...)` -- does not exist.** ADK 2.5.0's
       `google/adk/models/google_llm.py` declares `model`, `client_kwargs`,
       `base_url`, `speech_config`, `use_interactions_api`, and
       `retry_options`; there is no `http_options` field, and the class
       docstring says so outright ("To set `google.genai.Client` options ADK
       doesn't expose as fields directly (location, project, credentials,
       http_options, etc.), subclass `Gemini` and override the `api_client`
       property").
    2. **`Gemini(client_kwargs={"http_options": ...})` -- works, but clobbers.**
       `Gemini.api_client` builds `HttpOptions(headers=self._tracking_headers(),
       retry_options=..., base_url=...)` and then does
       `kwargs.update(self.client_kwargs)`, so passing `http_options` there
       replaces the whole object, dropping ADK's tracking headers and resolved
       base URL. Also model-specific: it would not apply to a `FakeLlm`.
    3. **`GenerateContentConfig.http_options` -- the one used.** ADK copies the
       agent's `generate_content_config` onto the outgoing `LlmRequest` and
       then *adds to* whatever `http_options` it finds
       (`google_llm.py`: "if not llm_request.config.http_options:
       llm_request.config.http_options = types.HttpOptions()", then sets
       `.headers` and `.api_version` on it), so our timeout survives and the
       tracking headers still get merged. `google-genai`'s
       `models.generate_content` passes `config.http_options` down as the
       per-request options, `patch_http_options` layers them over the client's,
       and the result becomes the httpx/aiohttp request timeout
       (`_api_client.py`: `timeout_in_seconds =
       get_timeout_in_seconds(patched_http_options.timeout)`). It also sets an
       `X-Server-Timeout` header, so the server knows too.

    **`HttpOptions.timeout` is in milliseconds** (`google/genai/types.py`:
    "Timeout for the request in milliseconds", and `get_timeout_in_seconds`
    divides by 1000), while `llm.request_timeout_seconds` is in seconds -- so
    it is converted here. That unit mismatch is the entire reason this is a
    named function with a docstring rather than one more constructor argument.

    `LlmAgent.validate_generate_content_config` rejects `tools`,
    `system_instruction`, and `response_schema` on this object; `http_options`
    is not among them.
    """
    timeout_seconds = config.llm.request_timeout_seconds
    http_options = (
        genai_types.HttpOptions(timeout=int(timeout_seconds * 1000))
        if timeout_seconds > 0
        else None
    )
    return genai_types.GenerateContentConfig(
        temperature=config.llm.temperature,
        http_options=http_options,
    )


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


__all__ = [
    "DEFAULT_AGENT_NAME",
    "DEFAULT_STAGE_NAME",
    "SynthesisStage",
    "build_synthesize_agent",
    "build_synthesize_stage",
]
