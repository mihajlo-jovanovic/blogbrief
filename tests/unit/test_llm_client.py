"""Unit tests for `llm.client` and `llm.fake` -- the model seam.

Nothing here reaches a network: every model is a `FakeLlm`, which is the whole
point of the class. The one test that asserts that fact explicitly is
`test_nothing_here_can_reach_a_real_model`.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import PrivateAttr

from blogbrief import constants
from blogbrief.config import UnresolvedPlaceholder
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
from blogbrief.llm.client import (
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    RETRYABLE_ERRORS,
    CallOutcome,
    StructuredLlmClient,
    classify_provider_error,
    model_for,
    resolve_model,
)
from blogbrief.llm.fake import FakeLlm, deterministic_responder
from blogbrief.schemas import ClassificationBatch, DailyBrief, ScoredArticleSummary
from tests.llm_helpers import make_llm_config

PAYLOAD = "article_id: a1\narticle_id: a2\n"


def client(model: Any, **kwargs: Any) -> StructuredLlmClient:
    kwargs.setdefault("provider", constants.LLM_PROVIDER_GOOGLE)
    return StructuredLlmClient(model=model, **kwargs)


def call(
    llm_client: StructuredLlmClient,
    *,
    payload: str = PAYLOAD,
    schema: Any = ClassificationBatch,
    operation: str = constants.LLM_OPERATION_CLASSIFICATION,
) -> CallOutcome:
    return asyncio.run(
        llm_client.call(
            system_instruction="You are a test.",
            payload=payload,
            output_schema=schema,
            operation=operation,
            prompt_version="test-v1",
            article_count=2,
        )
    )


def api_error(code: int) -> genai_errors.APIError:
    return genai_errors.APIError(code, {"error": {"message": f"HTTP {code}"}})


# ---------------------------------------------------------------------------
# Model substitution (the mechanism the whole suite depends on)
# ---------------------------------------------------------------------------


def test_a_baselm_instance_passes_straight_through() -> None:
    """ADK's model seam is a field, not a registry lookup, so substituting a
    model needs no monkeypatching (`LlmAgent.model: Union[str, BaseLlm]`)."""
    fake = FakeLlm()
    assert resolve_model(fake) is fake


def test_a_gemini_model_string_resolves_through_the_adk_registry() -> None:
    """The deployed path is a bare model string -- no LiteLlm, no API key."""
    resolved = resolve_model("gemini-2.5-pro")
    assert resolved.model == "gemini-2.5-pro"
    assert type(resolved).__name__ == "Gemini"


def test_an_unknown_model_string_is_a_configuration_error() -> None:
    with pytest.raises(LLMConfigurationError):
        resolve_model("not-a-real-provider/not-a-real-model")


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_an_empty_model_spec_is_a_configuration_error(bad: Any) -> None:
    with pytest.raises(LLMConfigurationError):
        resolve_model(bad)


def test_model_for_reads_the_field_matching_the_operation(tmp_path: Path) -> None:
    config = make_llm_config(
        tmp_path,
        llm={
            "provider": "google",
            "classification_model": "gemini-2.5-flash",
            "summarization_model": "gemini-2.5-pro",
            "synthesis_model": "gemini-2.5-pro",
        },
    )
    assert model_for(config, constants.LLM_OPERATION_CLASSIFICATION).model == "gemini-2.5-flash"
    assert model_for(config, constants.LLM_OPERATION_SUMMARY).model == "gemini-2.5-pro"


def test_an_unconfigured_model_fails_at_run_time_not_validate_time(tmp_path: Path) -> None:
    """Spec 14.1 lets `validate` pass without the three model fields set; this
    is where that debt comes due."""
    config = make_llm_config(tmp_path, llm={"provider": "google"})
    with pytest.raises(LLMConfigurationError, match="classification_model is not configured"):
        model_for(config, constants.LLM_OPERATION_CLASSIFICATION)


def test_an_unresolved_placeholder_names_the_environment_variable(tmp_path: Path) -> None:
    config = make_llm_config(tmp_path)
    config.llm.synthesis_model = UnresolvedPlaceholder(
        "${BLOGBRIEF_SYNTHESIS_MODEL}", "BLOGBRIEF_SYNTHESIS_MODEL"
    )
    with pytest.raises(LLMConfigurationError, match="BLOGBRIEF_SYNTHESIS_MODEL"):
        model_for(config, constants.LLM_OPERATION_SYNTHESIS)


def test_an_unknown_operation_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(LLMConfigurationError, match="unknown LLM operation"):
        model_for(make_llm_config(tmp_path), "translation")


# ---------------------------------------------------------------------------
# The happy path and the request it builds
# ---------------------------------------------------------------------------


def test_a_successful_call_returns_a_parsed_model_and_telemetry() -> None:
    fake = FakeLlm()
    outcome = call(client(fake))

    assert outcome.ok
    assert isinstance(outcome.parsed, ClassificationBatch)
    assert [score.article_id for score in outcome.parsed.scores] == ["a1", "a2"]

    record = outcome.record
    assert record.status == constants.LLM_CALL_STATUS_SUCCEEDED
    assert record.operation == constants.LLM_OPERATION_CLASSIFICATION
    assert record.provider == constants.LLM_PROVIDER_GOOGLE
    assert record.model == fake.model
    assert record.prompt_version == "test-v1"
    assert record.article_count == 2
    assert record.error_code is None
    assert record.attempts == 1
    assert record.input_tokens and record.output_tokens
    assert record.latency_ms >= 0


def test_the_request_carries_the_schema_and_the_json_mime_type() -> None:
    """`set_output_schema` is ADK's own helper, so a driven call and an
    `LlmAgent` send the same request shape."""
    fake = FakeLlm()
    call(client(fake))

    request = fake.requests[0]
    assert request.config.response_schema is ClassificationBatch
    assert request.config.response_mime_type == "application/json"


def test_instructions_go_in_the_system_turn_and_data_in_the_user_turn() -> None:
    """Spec 17's separation, and the reason no `{placeholder}` in an article
    body can ever be expanded."""
    fake = FakeLlm()
    call(client(fake))

    request = fake.requests[0]
    assert request.config.system_instruction == "You are a test."
    assert [content.role for content in request.contents] == ["user"]
    assert request.contents[0].parts[0].text == PAYLOAD


def test_the_request_carries_no_prior_contents_at_all() -> None:
    """Plan §3 rule 4 wants no transcript leakage; a driven call starts empty,
    which is strictly stronger than `include_contents='none'`."""
    fake = FakeLlm()
    call(client(fake))
    assert len(fake.requests[0].contents) == 1


def test_the_configured_temperature_reaches_the_request() -> None:
    fake = FakeLlm()
    call(client(fake, temperature=0.3))
    assert fake.requests[0].config.temperature == 0.3


def test_from_config_wires_provider_temperature_and_retries(tmp_path: Path) -> None:
    config = make_llm_config(
        tmp_path,
        llm={"provider": "google", "classification_model": "gemini-2.5-pro", "temperature": 0.5},
        processing={"retry_count": 3, "retry_backoff_seconds": 1},
    )
    built = StructuredLlmClient.from_config(
        config, constants.LLM_OPERATION_CLASSIFICATION, model=FakeLlm()
    )
    assert built.provider == "google"
    assert built._temperature == 0.5
    assert built._retry_count == 3


# ---------------------------------------------------------------------------
# Failure handling (spec 13.2, 13.3, 15.2)
# ---------------------------------------------------------------------------


def test_a_provider_failure_is_returned_not_raised() -> None:
    """Spec 15.2: one failed call must not abort a run, so the client hands the
    failure back with its telemetry rather than throwing."""
    fake = FakeLlm(responder=lambda request: api_error(503))
    outcome = call(client(fake))

    assert not outcome.ok
    assert isinstance(outcome.error, LLMTransientProviderError)
    assert outcome.record.status == constants.LLM_CALL_STATUS_FAILED
    assert outcome.record.error_code == "LLM_TRANSIENT_PROVIDER_ERROR"

    with pytest.raises(LLMTransientProviderError):
        outcome.require()


def test_malformed_json_is_invalid_structured_output() -> None:
    fake = FakeLlm(responder=lambda request: "this is not json")
    outcome = call(client(fake))
    assert isinstance(outcome.error, LLMInvalidStructuredOutput)


def test_json_that_misses_the_schema_is_invalid_structured_output() -> None:
    fake = FakeLlm(responder=lambda request: '{"scores": [{"article_id": "a1"}]}')
    outcome = call(client(fake))
    assert isinstance(outcome.error, LLMInvalidStructuredOutput)
    assert outcome.record.error_code == "LLM_INVALID_STRUCTURED_OUTPUT"


def test_an_empty_response_body_is_invalid_structured_output() -> None:
    fake = FakeLlm(responder=lambda request: "")
    outcome = call(client(fake))
    assert isinstance(outcome.error, LLMInvalidStructuredOutput)


def test_a_validation_error_message_never_quotes_the_model_output() -> None:
    """Spec 16.3: pydantic's default rendering includes the offending input,
    which here is text derived from an article body."""
    secret = "a-very-distinctive-article-sentence"
    fake = FakeLlm(responder=lambda request: f'{{"scores": "{secret}"}}')
    outcome = call(client(fake))
    assert outcome.error is not None
    assert secret not in outcome.error.message


def test_a_blocked_response_is_content_rejected() -> None:
    """ADK does not raise for a blocked candidate; it returns an `LlmResponse`
    carrying `error_code` (`models/llm_response.py:LlmResponse.create`)."""
    blocked = LlmResponse(error_code="SAFETY", error_message="blocked")
    fake = FakeLlm(responder=lambda request: blocked)
    outcome = call(client(fake))
    assert isinstance(outcome.error, LLMContentRejected)


def test_a_truncated_response_is_invalid_structured_output() -> None:
    truncated = LlmResponse(error_code="MAX_TOKENS", error_message=None)
    fake = FakeLlm(responder=lambda request: truncated)
    outcome = call(client(fake))
    assert isinstance(outcome.error, LLMInvalidStructuredOutput)


def test_a_model_that_yields_nothing_is_a_transient_failure() -> None:
    class Silent(FakeLlm):
        async def generate_content_async(self, llm_request, stream=False):  # type: ignore[override]
            self._requests.append(llm_request)
            return
            yield  # pragma: no cover

    outcome = call(client(Silent()))
    assert isinstance(outcome.error, LLMTransientProviderError)


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (api_error(401), LLMAuthenticationFailed),
        (api_error(403), LLMAuthenticationFailed),
        (api_error(429), LLMRateLimited),
        (api_error(400), LLMConfigurationError),
        (api_error(500), LLMTransientProviderError),
        (api_error(503), LLMTransientProviderError),
        (api_error(418), LLMError),
        (TimeoutError("slow"), LLMTimeout),
        (RuntimeError("boom"), LLMError),
    ],
)
def test_provider_errors_map_onto_spec_13_3_categories(
    exc: BaseException, expected: type[LLMError]
) -> None:
    mapped = classify_provider_error(exc)
    assert isinstance(mapped, expected)


def test_an_llm_error_is_passed_through_unchanged() -> None:
    original = LLMRateLimited("already classified")
    assert classify_provider_error(original) is original


def test_a_timeout_shaped_exception_class_name_is_enough() -> None:
    class ReadTimeout(Exception):
        pass

    assert isinstance(classify_provider_error(ReadTimeout("x")), LLMTimeout)


class ConnectError(Exception):
    pass


def test_a_transport_shaped_exception_class_name_is_enough() -> None:
    assert isinstance(classify_provider_error(ConnectError("x")), LLMTransientProviderError)


# ---------------------------------------------------------------------------
# Retries (spec 13.2)
# ---------------------------------------------------------------------------


def test_a_transient_failure_is_retried_with_exponential_backoff() -> None:
    attempts: list[int] = []
    sleeps: list[float] = []

    def responder(request: LlmRequest) -> Any:
        attempts.append(1)
        if len(attempts) < 3:
            return api_error(503)
        return deterministic_responder(request)

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    outcome = call(
        client(
            FakeLlm(responder=responder),
            retry_count=2,
            retry_backoff_seconds=2.0,
            sleep=sleep,
        )
    )
    assert outcome.ok
    assert len(attempts) == 3
    assert sleeps == [2.0, 4.0]
    assert outcome.record.attempts == 3


def test_invalid_structured_output_is_never_retried() -> None:
    """Spec 13.2: "do not retry invalid content indefinitely" -- a schema the
    model cannot satisfy will not start satisfying it on attempt three."""
    attempts: list[int] = []

    def responder(request: LlmRequest) -> Any:
        attempts.append(1)
        return "not json"

    outcome = call(client(FakeLlm(responder=responder), retry_count=5))
    assert len(attempts) == 1
    assert outcome.record.attempts == 1


def test_authentication_failure_is_never_retried() -> None:
    attempts: list[int] = []

    def responder(request: LlmRequest) -> Any:
        attempts.append(1)
        return api_error(401)

    call(client(FakeLlm(responder=responder), retry_count=3))
    assert len(attempts) == 1


def test_retries_give_up_and_report_the_last_error() -> None:
    async def sleep(seconds: float) -> None:
        return None

    outcome = call(
        client(
            FakeLlm(responder=lambda request: api_error(429)),
            retry_count=2,
            retry_backoff_seconds=0.1,
            sleep=sleep,
        )
    )
    assert isinstance(outcome.error, LLMRateLimited)
    assert outcome.record.attempts == 3


# ---------------------------------------------------------------------------
# Per-call timeout (incident 2026-07-27)
#
# The whole offline suite could not have caught the original bug: `FakeLlm`
# always answers, so no test ever produced an await that does not return. These
# use a model that deliberately never answers.
# ---------------------------------------------------------------------------


class HangingLlm(BaseLlm):
    """A `BaseLlm` whose call never resolves -- the 2026-07-27 failure mode.

    A network interruption that kills an in-flight HTTPS connection without a
    reset looks exactly like this from the application's side: the await simply
    never returns. `hang_first` lets a test hang some attempts and answer the
    rest, which is how the retry path is exercised.
    """

    model: str = "fake/hanging-model"
    hang_first: int = -1
    """How many attempts hang; -1 hangs forever."""

    _attempts: int = PrivateAttr(default=0)
    _cancelled: int = PrivateAttr(default=0)

    @classmethod
    def supported_models(cls) -> list[str]:
        return []

    @property
    def attempts(self) -> int:
        return self._attempts

    @property
    def cancelled(self) -> int:
        """How many hanging attempts `asyncio.wait_for` actually tore down."""
        return self._cancelled

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False):
        self._attempts += 1
        if self.hang_first < 0 or self._attempts <= self.hang_first:
            try:
                await asyncio.Event().wait()  # never set: the incident, exactly
            except asyncio.CancelledError:
                self._cancelled += 1
                raise
        async for response in FakeLlm().generate_content_async(llm_request, stream=stream):
            yield response


async def _no_sleep(seconds: float) -> None:
    return None


def test_a_call_that_never_returns_is_bounded_by_the_timeout() -> None:
    """Without this the awaits from 2026-07-27 hang forever, and spec 13.2's
    retry logic never fires because it only ever sees calls that return."""
    model = HangingLlm()
    outcome = call(client(model, request_timeout_seconds=0.05))

    assert not outcome.ok
    assert model.attempts == 1


def test_a_timed_out_call_maps_onto_the_retryable_timeout_category() -> None:
    """Spec 13.3's `LLM_TIMEOUT`, which spec 15.3 lists as retryable -- so the
    *existing* retry machinery handles it with no new code path."""
    outcome = call(client(HangingLlm(), request_timeout_seconds=0.05))

    assert isinstance(outcome.error, LLMTimeout)
    assert isinstance(outcome.error, RETRYABLE_ERRORS)
    assert outcome.record.error_code == "LLM_TIMEOUT"


def test_a_timed_out_call_is_retried_per_the_bounded_retry_policy() -> None:
    sleeps: list[float] = []

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    model = HangingLlm()
    outcome = call(
        client(
            model,
            request_timeout_seconds=0.02,
            retry_count=2,
            retry_backoff_seconds=1.0,
            sleep=sleep,
        )
    )

    assert model.attempts == 3, "the timeout is per attempt, not per call"
    assert sleeps == [1.0, 2.0]
    assert outcome.record.attempts == 3
    assert not outcome.ok


def test_a_timed_out_call_is_recorded_as_a_failed_llm_call() -> None:
    """The ordinary refusal path: one `llm_calls`-shaped record, status
    `failed`, latency measured -- no bespoke bookkeeping for timeouts."""
    outcome = call(client(HangingLlm(), request_timeout_seconds=0.05))

    assert outcome.record.status == constants.LLM_CALL_STATUS_FAILED
    assert outcome.record.operation == constants.LLM_OPERATION_CLASSIFICATION
    assert outcome.record.attempts == 1
    assert outcome.record.latency_ms >= 0
    assert outcome.record.input_tokens is None


def test_the_hanging_attempt_is_cancelled_rather_than_left_running() -> None:
    """`asyncio.wait_for` tears the attempt down, so a dead connection does not
    keep occupying one of `summarization_concurrency`'s slots."""
    model = HangingLlm()
    call(client(model, request_timeout_seconds=0.05))
    assert model.cancelled == 1


def test_a_transient_hang_recovers_on_the_retry() -> None:
    model = HangingLlm(hang_first=1)
    outcome = call(
        client(
            model,
            request_timeout_seconds=0.05,
            retry_count=1,
            retry_backoff_seconds=0.0,
            sleep=_no_sleep,
        )
    )
    assert outcome.ok
    assert model.attempts == 2


def test_a_client_is_bounded_by_default() -> None:
    """The incident was a missing default, not a missing feature: a client
    built without saying anything about timeouts still gets one."""
    assert client(FakeLlm()).request_timeout_seconds == DEFAULT_REQUEST_TIMEOUT_SECONDS
    assert DEFAULT_REQUEST_TIMEOUT_SECONDS == 120


def test_the_timeout_can_be_disabled_explicitly() -> None:
    assert client(FakeLlm(), request_timeout_seconds=None).request_timeout_seconds is None
    assert client(FakeLlm(), request_timeout_seconds=0).request_timeout_seconds is None


def test_from_config_wires_the_llm_request_timeout(tmp_path: Path) -> None:
    config = make_llm_config(
        tmp_path,
        llm={
            "provider": "google",
            "classification_model": "gemini-2.5-pro",
            "request_timeout_seconds": 45,
        },
    )
    built = StructuredLlmClient.from_config(
        config, constants.LLM_OPERATION_CLASSIFICATION, model=FakeLlm()
    )
    assert built.request_timeout_seconds == 45.0


# ---------------------------------------------------------------------------
# Spec 16.3: what the client is allowed to log
# ---------------------------------------------------------------------------


def test_no_log_record_carries_the_whole_payload(caplog: pytest.LogCaptureFixture) -> None:
    body = "distinctive-sentence " * 200
    with caplog.at_level(logging.DEBUG, logger="blogbrief.llm.client"):
        call(client(FakeLlm()), payload=f"article_id: a1\n{body}")

    for record in caplog.records:
        assert body not in record.getMessage()
    # The debug breadcrumb is there, just truncated.
    assert any("payload head" in record.getMessage() for record in caplog.records)


def test_a_successful_call_logs_operation_model_and_duration(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Spec 16.2: "LLM operation, batch size, model, duration, and status"."""
    with caplog.at_level(logging.INFO, logger="blogbrief.llm.client"):
        call(client(FakeLlm()))

    message = "\n".join(record.getMessage() for record in caplog.records)
    assert "operation=classification" in message
    assert "articles=2" in message
    assert "duration=" in message


# ---------------------------------------------------------------------------
# FakeLlm itself
# ---------------------------------------------------------------------------


def test_the_deterministic_responder_covers_all_three_schemas() -> None:
    for schema in (ClassificationBatch, ScoredArticleSummary, DailyBrief):
        fake = FakeLlm()
        outcome = call(client(fake), schema=schema)
        assert outcome.ok, schema


def test_the_deterministic_responder_is_stable_across_instances() -> None:
    """A golden report generated with `FakeLlm` has to reproduce exactly, so
    the values may not come from `hash()` or a clock."""
    first = call(client(FakeLlm()))
    second = call(client(FakeLlm()))
    assert first.parsed == second.parsed


def test_the_deterministic_responder_refuses_an_unknown_schema() -> None:
    class Other(ClassificationBatch):
        pass

    request = LlmRequest(model="fake")
    request.set_output_schema(Other)
    with pytest.raises(AssertionError, match="does not know schema"):
        deterministic_responder(request)


def test_a_responder_that_raises_is_reported_as_a_failed_call() -> None:
    """Whatever a provider SDK throws, the client turns it into telemetry plus
    a typed error rather than letting it escape mid-stage."""
    fake = FakeLlm(responder=lambda request: RuntimeError("responder exploded"))
    outcome = call(client(fake))
    assert isinstance(outcome.error, LLMError)
    assert outcome.record.status == constants.LLM_CALL_STATUS_FAILED


def test_scripted_returns_responses_in_order_then_repeats_the_last() -> None:
    fake = FakeLlm.scripted(["not json", '{"scores": []}'])
    first = call(client(fake))
    second = call(client(fake))
    third = call(client(fake))
    assert isinstance(first.error, LLMInvalidStructuredOutput)
    assert second.ok and third.ok


def test_scripted_needs_at_least_one_response() -> None:
    with pytest.raises(ValueError, match="at least one response"):
        FakeLlm.scripted([])


def test_fake_llm_records_every_request() -> None:
    fake = FakeLlm()
    call(client(fake))
    call(client(fake))
    assert fake.call_count == 2
    assert all("article_id: a1" in payload for payload in fake.payloads)


def test_fake_llm_reports_synthetic_usage_metadata() -> None:
    """Present so the `llm_calls` token columns are exercised offline."""
    fake = FakeLlm(prompt_tokens_per_char=1.0)
    outcome = call(client(fake))
    assert outcome.record.input_tokens == len(PAYLOAD) + len("You are a test.")


def test_thinking_tokens_are_counted_as_output() -> None:
    """M0 measured 425 thinking tokens on one trivial gemini-2.5-pro call;
    omitting them would understate a run's cost by a wide margin."""
    response = LlmResponse(
        content=genai_types.Content(
            role="model", parts=[genai_types.Part(text='{"scores": []}')]
        ),
        usage_metadata=genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=100, candidates_token_count=20, thoughts_token_count=400
        ),
    )
    outcome = call(client(FakeLlm(responder=lambda request: response)))
    assert outcome.record.output_tokens == 420


def test_a_response_without_usage_metadata_stores_null_tokens() -> None:
    """Spec 9.2 makes the token columns nullable for exactly this case."""
    response = LlmResponse(
        content=genai_types.Content(
            role="model", parts=[genai_types.Part(text='{"scores": []}')]
        )
    )
    outcome = call(client(FakeLlm(responder=lambda request: response)))
    assert outcome.record.input_tokens is None
    assert outcome.record.output_tokens is None


def test_thought_parts_are_excluded_from_the_parsed_text() -> None:
    response = LlmResponse(
        content=genai_types.Content(
            role="model",
            parts=[
                genai_types.Part(text="I should think about this.", thought=True),
                genai_types.Part(text='{"scores": []}'),
            ],
        )
    )
    outcome = call(client(FakeLlm(responder=lambda request: response)))
    assert outcome.ok


def test_nothing_here_can_reach_a_real_model() -> None:
    """A guard on the guard: `FakeLlm.supported_models()` is empty, so it is
    never registered globally and cannot be resolved from a model string."""
    assert FakeLlm.supported_models() == []
    with pytest.raises(LLMConfigurationError):
        resolve_model(FakeLlm.model_fields["model"].default)
