"""One structured LLM call, with telemetry, retries, and typed errors.

This is the seam that replaces spec 13's `LLMProvider` protocol (plan §1: "the
orchestration layer and the `LLMProvider` protocol (§13) become ADK
constructs"). It is deliberately built on ADK's own primitives rather than on a
provider SDK:

- the request is a `google.adk.models.llm_request.LlmRequest`;
- the schema is attached with ADK's `LlmRequest.set_output_schema`, the same
  call `LlmAgent`'s flow makes for `output_schema`
  (`google/adk/flows/llm_flows/basic.py`);
- the call goes through `BaseLlm.generate_content_async`.

So a stage driven through this client and a stage expressed as an `LlmAgent`
send the *same* request shape, and both accept the same `FakeLlm` substitute.

### Why the driven stages are not bare `LlmAgent`s

A `SequentialAgent` runs each sub-agent exactly once (plan §3 rule 1), but
spec 11.8 batches classification at `classification_batch_size` and spec 11.11
summarizes one article per call -- both are data-driven fan-outs of N calls.
Plan §3 rule 1 resolves this for summarization ("a custom `BaseAgent` that
iterates ... and drives a summarizer `LlmAgent` (or direct ... call with the
same schema) per article"), and classification has exactly the same shape. See
`sub_agents/classify.py` for the alternative that was tried and rejected.

### Prompt shape: instructions in the system turn, data in the user turn

`system_instruction` carries BlogBrief's own text only. The run-specific
payload -- which contains untrusted article text -- is a separate user
`Content`. Spec 17 requires prompts to treat article text as data; keeping it
out of the instruction channel entirely is the strongest available version of
that. It also means nothing here goes through ADK's `{placeholder}` state
injection, which would happily expand a `{` that a blog post happened to
contain.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.models.registry import LLMRegistry
from google.genai import types as genai_types
from pydantic import BaseModel, ValidationError

from blogbrief import constants
from blogbrief.config import Config, UnresolvedPlaceholder
from blogbrief.errors import (
    LLMAuthenticationFailed,
    LLMConfigurationError,
    LLMContentRejected,
    LLMError,
    LLMInvalidStructuredOutput,
    LLMRateLimited,
    LLMTimeout,
    LLMTransientProviderError,
)
from blogbrief.logging_config import get_logger
from blogbrief.prompts.context import redact_prompt_for_log

_logger = get_logger("llm.client")

SchemaT = TypeVar("SchemaT", bound=BaseModel)

# The default is the constant rather than `None` so that a client built by hand
# -- which is what every test and every future caller does -- is bounded unless
# it deliberately opts out. The 2026-07-27 incident was a missing default, not a
# missing feature.
DEFAULT_REQUEST_TIMEOUT_SECONDS: float = float(constants.DEFAULT_LLM_REQUEST_TIMEOUT_SECONDS)

# Spec 13.2: "retry transient provider failures according to application
# policy; do not retry invalid content indefinitely". Invalid structured output
# is therefore absent from this set -- a schema the model cannot satisfy will
# not start satisfying it on attempt three.
RETRYABLE_ERRORS: tuple[type[LLMError], ...] = (
    LLMRateLimited,
    LLMTimeout,
    LLMTransientProviderError,
)

# Finish/block reasons that mean the model refused, not that it failed.
_CONTENT_REJECTION_CODES = frozenset(
    {
        "SAFETY",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "OTHER",
    }
)

# `llm.<field>` per `llm_calls.operation` (spec 9.2, 7.2).
MODEL_FIELDS: dict[str, str] = {
    constants.LLM_OPERATION_CLASSIFICATION: "classification_model",
    constants.LLM_OPERATION_SUMMARY: "summarization_model",
    constants.LLM_OPERATION_SYNTHESIS: "synthesis_model",
}


# ---------------------------------------------------------------------------
# Model resolution
# ---------------------------------------------------------------------------


def resolve_model(spec: str | BaseLlm) -> BaseLlm:
    """Turn a configured model *string* into a `BaseLlm`, or pass one through.

    A plain Gemini model string ("gemini-2.5-pro") resolves through ADK's
    `LLMRegistry` to its native Gemini implementation -- no `LiteLlm`, no API
    key, ADC on Vertex (plan §2's provider decision, validated in M0). Passing
    an already-constructed `BaseLlm` is how tests substitute `FakeLlm`, and is
    the same mechanism `LlmAgent.model` accepts (`model: Union[str, BaseLlm]`,
    `google/adk/agents/llm_agent.py:238`).
    """
    if isinstance(spec, BaseLlm):
        return spec
    if not isinstance(spec, str) or not spec.strip():
        raise LLMConfigurationError(f"model must be a non-empty string or a BaseLlm, got {spec!r}")
    try:
        return LLMRegistry.new_llm(spec)
    except Exception as exc:  # noqa: BLE001 - registry raises bare ValueError
        raise LLMConfigurationError(
            f"no ADK model implementation is registered for {spec!r}: {exc}"
        ) from exc


def model_for(config: Config, operation: str) -> BaseLlm:
    """Resolve the model configured for one `llm_calls.operation`.

    Fails with `LLM_CONFIGURATION_ERROR` rather than calling an unconfigured
    provider: `config._validate_llm` deliberately lets `blogbrief validate`
    pass with the three model fields unset (they are only "required" once a run
    actually needs to call the provider), so this is where that debt is
    settled.

    Google models dispatch by model string through the registry (see
    `resolve_model`). `provider: anthropic` dispatches explicitly instead: the
    registry's `claude-*` patterns resolve to the Vertex-backed `Claude` class
    and do not cover Claude 5 model ids, and a local run wants the direct
    Anthropic API either way.
    """
    field = MODEL_FIELDS.get(operation)
    if field is None:
        raise LLMConfigurationError(f"unknown LLM operation {operation!r}")

    value = getattr(config.llm, field)
    if value is None:
        raise LLMConfigurationError(
            f"llm.{field} is not configured; it is required to run the {operation} stage"
        )
    if isinstance(value, UnresolvedPlaceholder):
        raise LLMConfigurationError(
            f"llm.{field} still holds the unresolved placeholder {value.raw!r}; "
            f"export {value.var_name} before running the {operation} stage"
        )
    if config.llm.provider == constants.LLM_PROVIDER_ANTHROPIC:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise LLMConfigurationError(
                "llm.provider is 'anthropic' but ANTHROPIC_API_KEY is not set; "
                f"export it before running the {operation} stage"
            )
        # Imported here so the `anthropic` package is only required when this
        # provider is actually selected.
        from blogbrief.llm.anthropic_direct import AnthropicDirectLlm

        return AnthropicDirectLlm(model=value)
    return resolve_model(value)


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CallRecord:
    """One row's worth of `llm_calls` (spec 9.2), before it is persisted.

    Deliberately carries no prompt text: spec 9.2 forbids storing "complete raw
    prompts" in this table, and spec 16.3 forbids logging them.
    """

    operation: str
    provider: str
    model: str
    prompt_version: str
    article_count: int
    latency_ms: int
    status: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    error_code: str | None = None
    attempts: int = 1

    @property
    def succeeded(self) -> bool:
        return self.status == constants.LLM_CALL_STATUS_SUCCEEDED


@dataclass(frozen=True)
class CallOutcome:
    """The result of one `StructuredLlmClient.call`.

    Both halves are always present: `record` for `llm_calls`, and exactly one
    of `parsed` / `error`. Returning the failure rather than raising it is what
    lets a caller keep spec 15.2's item-level failures item-level -- one
    article's refused summary must not abort the run.
    """

    record: CallRecord
    parsed: BaseModel | None = None
    error: LLMError | None = None

    @property
    def ok(self) -> bool:
        return self.parsed is not None

    def require(self) -> BaseModel:
        """The parsed value, or the stored error re-raised."""
        if self.error is not None:
            raise self.error
        if self.parsed is None:  # pragma: no cover - defensive
            raise LLMError("call produced neither a result nor an error")
        return self.parsed


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------


class StructuredLlmClient:
    """Makes one schema-constrained model call at a time."""

    def __init__(
        self,
        *,
        model: str | BaseLlm,
        provider: str,
        temperature: float = 0.0,
        retry_count: int = 0,
        retry_backoff_seconds: float = 0.0,
        request_timeout_seconds: float | None = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        """
        Args:
            model: A model string or a `BaseLlm` (see `resolve_model`).
            provider: Stored verbatim in `llm_calls.provider` and
                `article_scores.provider` (spec 9.2). This is `llm.provider`
                from configuration, not a guess derived from the model name.
            temperature: `llm.temperature`; 0 by default, because a
                reproducible brief is the whole point (plan §1).
            retry_count/retry_backoff_seconds: `processing.retry_count` and
                `processing.retry_backoff_seconds`, applied to transient
                provider failures only (spec 13.2).
            request_timeout_seconds: `llm.request_timeout_seconds` -- the
                wall-clock ceiling on *one attempt*. `None` disables it, which
                is the pre-2026-07-27 behaviour and is only ever what a test
                wants; see `_generate_bounded` for why a live run must not run
                without it.
            sleep: The backoff seam. Tests pass a recorder so the retry
                schedule is asserted without waiting for it.
        """
        self._model = resolve_model(model)
        self._provider = provider
        self._temperature = temperature
        self._retry_count = max(0, retry_count)
        self._retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._request_timeout_seconds = (
            None
            if request_timeout_seconds is None or request_timeout_seconds <= 0
            else float(request_timeout_seconds)
        )
        self._sleep = sleep or asyncio.sleep

    @classmethod
    def from_config(
        cls,
        config: Config,
        operation: str,
        *,
        model: str | BaseLlm | None = None,
    ) -> StructuredLlmClient:
        """Build the production client for one stage, or wrap an injected model."""
        return cls(
            model=model if model is not None else model_for(config, operation),
            provider=config.llm.provider,
            temperature=config.llm.temperature,
            retry_count=config.processing.retry_count,
            retry_backoff_seconds=float(config.processing.retry_backoff_seconds),
            request_timeout_seconds=float(config.llm.request_timeout_seconds),
            sleep=None,
        )

    @property
    def model_name(self) -> str:
        return self._model.model

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def request_timeout_seconds(self) -> float | None:
        return self._request_timeout_seconds

    async def call(
        self,
        *,
        system_instruction: str,
        payload: str,
        output_schema: type[SchemaT],
        operation: str,
        prompt_version: str,
        article_count: int,
    ) -> CallOutcome:
        """Make one structured call and return its result plus telemetry.

        Never raises for a provider or validation failure -- see `CallOutcome`.
        A programming error (a bad schema, a broken model object) still
        propagates.
        """
        attempts = 0
        last_error: LLMError = LLMError("no attempt was made")
        latency_ms = 0
        input_tokens: int | None = None
        output_tokens: int | None = None

        while attempts <= self._retry_count:
            attempts += 1
            request = self._build_request(system_instruction, payload, output_schema)
            started = time.monotonic()
            try:
                response = await self._generate_bounded(request)
                latency_ms = _elapsed_ms(started)
                input_tokens, output_tokens = _tokens(response)
                parsed = _parse(response, output_schema)
            except LLMError as exc:
                latency_ms = _elapsed_ms(started)
                last_error = exc
                retryable = isinstance(exc, RETRYABLE_ERRORS)
                _logger.warning(
                    "llm call failed: operation=%s model=%s articles=%d attempt=%d/%d "
                    "duration=%dms error=%s (%s)",
                    operation,
                    self.model_name,
                    article_count,
                    attempts,
                    self._retry_count + 1,
                    latency_ms,
                    exc.error_code,
                    "retrying" if retryable and attempts <= self._retry_count else "giving up",
                )
                if not retryable or attempts > self._retry_count:
                    break
                if self._retry_backoff_seconds:
                    await self._sleep(self._retry_backoff_seconds * (2 ** (attempts - 1)))
                continue

            _logger.info(
                "llm call ok: operation=%s model=%s prompt=%s articles=%d duration=%dms "
                "tokens=%s/%s attempt=%d",
                operation,
                self.model_name,
                prompt_version,
                article_count,
                latency_ms,
                input_tokens,
                output_tokens,
                attempts,
            )
            _logger.debug(
                "llm call payload head: operation=%s %s",
                operation,
                redact_prompt_for_log(payload),
            )
            return CallOutcome(
                record=CallRecord(
                    operation=operation,
                    provider=self._provider,
                    model=self.model_name,
                    prompt_version=prompt_version,
                    article_count=article_count,
                    latency_ms=latency_ms,
                    status=constants.LLM_CALL_STATUS_SUCCEEDED,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    attempts=attempts,
                ),
                parsed=parsed,
            )

        return CallOutcome(
            record=CallRecord(
                operation=operation,
                provider=self._provider,
                model=self.model_name,
                prompt_version=prompt_version,
                article_count=article_count,
                latency_ms=latency_ms,
                status=constants.LLM_CALL_STATUS_FAILED,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                error_code=last_error.error_code,
                attempts=attempts,
            ),
            error=last_error,
        )

    def _build_request(
        self, system_instruction: str, payload: str, output_schema: type[BaseModel]
    ) -> LlmRequest:
        """Assemble the request an `LlmAgent` with `output_schema` would send."""
        request = LlmRequest(
            model=self.model_name,
            contents=[
                genai_types.Content(role="user", parts=[genai_types.Part(text=payload)])
            ],
            config=genai_types.GenerateContentConfig(
                temperature=self._temperature,
                system_instruction=system_instruction,
            ),
        )
        # ADK's own helper, so the mime type and schema are set exactly as the
        # `LlmAgent` flow sets them (`models/llm_request.py:set_output_schema`).
        request.set_output_schema(output_schema)
        return request

    async def _generate_bounded(self, request: LlmRequest) -> LlmResponse:
        """`_generate` under a wall-clock ceiling, per attempt.

        The 2026-07-27 incident: a network-level interruption killed three
        in-flight HTTPS connections without a reset, and because nothing here
        bounded the await, the three summarization slots stayed parked forever.
        Spec 13.2's retry policy could not help -- it only ever sees a call that
        *returns*, and these never did.

        `asyncio.wait_for` cancels the inner coroutine on expiry, so the
        abandoned connection does not keep a slot; the resulting `TimeoutError`
        is remapped to spec 13.3's `LLM_TIMEOUT`, which is already in
        `RETRYABLE_ERRORS`. So a timeout retries like any other transient
        failure and, once the budget is spent, is recorded in `llm_calls` as a
        failed call with `error_code='LLM_TIMEOUT'` by the ordinary path -- no
        new failure mode, and none of `call`'s bookkeeping is bypassed.
        """
        if self._request_timeout_seconds is None:
            return await self._generate(request)
        try:
            return await asyncio.wait_for(
                self._generate(request), timeout=self._request_timeout_seconds
            )
        except TimeoutError as exc:
            raise LLMTimeout(
                f"the model did not respond within {self._request_timeout_seconds:g}s "
                f"(llm.request_timeout_seconds)"
            ) from exc

    async def _generate(self, request: LlmRequest) -> LlmResponse:
        """Run one non-streaming turn and return its final response."""
        final: LlmResponse | None = None
        try:
            async for response in self._model.generate_content_async(request, stream=False):
                if response.partial:
                    continue
                final = response
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001 - provider SDKs raise anything
            raise classify_provider_error(exc) from exc

        if final is None:
            raise LLMTransientProviderError("the model produced no response")
        if final.error_code:
            raise error_for_response_code(str(final.error_code), final.error_message)
        return final


# ---------------------------------------------------------------------------
# Error mapping (spec 13.3)
# ---------------------------------------------------------------------------


def classify_provider_error(exc: BaseException) -> LLMError:
    """Map a provider/transport exception onto spec 13.3's categories."""
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, TimeoutError | asyncio.TimeoutError):
        return LLMTimeout(f"the model call timed out: {exc}")

    status = getattr(exc, "code", None)
    if not isinstance(status, int):
        # The anthropic SDK's exceptions carry `status_code`, not `code`.
        status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        if status in (401, 403):
            return LLMAuthenticationFailed(f"the provider rejected our credentials (HTTP {status})")
        if status == 429:
            return LLMRateLimited(f"the provider rate limited us (HTTP {status})")
        if status == 400:
            return LLMConfigurationError(
                f"the provider rejected the request (HTTP {status}): {exc}"
            )
        if status >= 500:
            return LLMTransientProviderError(f"the provider returned HTTP {status}")
        return LLMError(f"the provider returned HTTP {status}: {exc}")

    name = type(exc).__name__.lower()
    if "timeout" in name:
        return LLMTimeout(f"the model call timed out: {exc}")
    if "connect" in name or "transport" in name:
        return LLMTransientProviderError(f"could not reach the provider: {exc}")
    return LLMError(f"{type(exc).__name__}: {exc}")


def error_for_response_code(code: str, message: str | None) -> LLMError:
    """Map a finish/block reason ADK reported on the response itself.

    ADK's Gemini wrapper does not raise for a blocked or truncated candidate;
    it returns an `LlmResponse` carrying `error_code`
    (`models/llm_response.py:LlmResponse.create`).
    """
    detail = message or code
    upper = code.upper()
    if upper in _CONTENT_REJECTION_CODES:
        return LLMContentRejected(f"the model declined to answer ({code}): {detail}")
    if upper == "MAX_TOKENS":
        return LLMInvalidStructuredOutput(
            f"the model hit its output limit before finishing the JSON ({code})"
        )
    return LLMTransientProviderError(f"the model returned {code}: {detail}")


# ---------------------------------------------------------------------------
# Response handling
# ---------------------------------------------------------------------------


def _parse[T: BaseModel](response: LlmResponse, output_schema: type[T]) -> T:
    """Validate the response text against the schema (spec 13.2)."""
    text = _response_text(response)
    if not text.strip():
        raise LLMInvalidStructuredOutput("the model returned an empty response body")
    try:
        return output_schema.model_validate_json(text)
    except ValidationError as exc:
        raise LLMInvalidStructuredOutput(
            f"the model's JSON did not match {output_schema.__name__}: "
            f"{exc.error_count()} validation error(s); first: {_first_error(exc)}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise LLMInvalidStructuredOutput(
            f"the model returned text that is not valid JSON: {exc}"
        ) from exc


def _response_text(response: LlmResponse) -> str:
    """Concatenate the non-thought text parts of a response."""
    if response.content is None or not response.content.parts:
        return ""
    return "".join(
        part.text for part in response.content.parts if part.text and not part.thought
    )


def _first_error(exc: ValidationError) -> str:
    """One validation error, location and message only.

    Pydantic's default rendering includes the offending *input*, which for
    these schemas is model output derived from an article body -- exactly what
    spec 16.3 says must not reach a log.
    """
    errors = exc.errors()
    if not errors:  # pragma: no cover - ValidationError always has one
        return "unknown"
    first = errors[0]
    location = ".".join(str(part) for part in first.get("loc", ())) or "<root>"
    return f"{location}: {first.get('msg', 'invalid')}"


def _tokens(response: LlmResponse) -> tuple[int | None, int | None]:
    """Input/output token counts, when the provider reported them (spec 9.2).

    Thinking tokens are billed as output and are counted as output here; M0
    measured 425 of them on a single trivial `gemini-2.5-pro` call, so leaving
    them out would understate the cost of a run by a wide margin.
    """
    usage = response.usage_metadata
    if usage is None:
        return None, None
    output = _sum_optional(usage.candidates_token_count, usage.thoughts_token_count)
    return usage.prompt_token_count, output


def _sum_optional(*values: int | None) -> int | None:
    present = [value for value in values if value is not None]
    return sum(present) if present else None


def _elapsed_ms(started: float) -> int:
    return max(0, round((time.monotonic() - started) * 1000))


def usage_from_metadata(usage: Any) -> tuple[int | None, int | None]:
    """`_tokens` for a caller that has the raw usage metadata.

    Used by the synthesis stage, which is a real `LlmAgent` and therefore sees
    usage through an `after_model_callback` rather than through this client.
    """
    if usage is None:
        return None, None
    return usage.prompt_token_count, _sum_optional(
        usage.candidates_token_count, getattr(usage, "thoughts_token_count", None)
    )


__all__ = [
    "DEFAULT_REQUEST_TIMEOUT_SECONDS",
    "MODEL_FIELDS",
    "RETRYABLE_ERRORS",
    "CallOutcome",
    "CallRecord",
    "StructuredLlmClient",
    "classify_provider_error",
    "error_for_response_code",
    "model_for",
    "resolve_model",
    "usage_from_metadata",
]
