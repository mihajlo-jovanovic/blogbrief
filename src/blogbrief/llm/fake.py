"""`FakeLlm`: a `BaseLlm` substitute that makes the LLM stages testable offline.

ADK's model seam is a field, not a global: `LlmAgent.model` is typed
`Union[str, BaseLlm]` (`google/adk/agents/llm_agent.py:238`) and
`canonical_model` returns an already-constructed `BaseLlm` unchanged rather
than looking it up in the registry (line 609). So substituting a model needs no
monkeypatching, no HTTP interception, and no environment variables -- just an
instance of this class passed as `model=`. `StructuredLlmClient` accepts the
same object for the same reason.

`FakeLlm` records every `LlmRequest` it is handed, which is how the tests
assert the things that actually matter about a prompt: that the article body
is fenced, that no key or full body reaches a log, that the batch size is
respected, and that the response schema was attached.

It lives in `src/` rather than in `tests/` on purpose. Plan §6 sketches it
under `tests/`, but plan §7's first vertical slice wants "the `SequentialAgent`
run **locally via `cli.py`**" with `FakeLlm` and no provider account, and M6's
two smoke runs want the same. A test double that only `tests/` can import
cannot serve that. Nothing in the deployed path imports this module.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types as genai_types
from pydantic import BaseModel, Field, PrivateAttr

from blogbrief import constants
from blogbrief.schemas import (
    ArticleScore,
    ArticleSummary,
    BriefSection,
    ClassificationBatch,
    DailyBrief,
    ScoredArticleSummary,
)

DEFAULT_MODEL_NAME = "fake/blogbrief-test-model"

_ARTICLE_ID = re.compile(r"^article_id:\s*(\S+)\s*$", re.MULTILINE)
_TITLE_BLOCK = re.compile(r"<<<BLOGBRIEF TITLE >>>\n(.*?)\n<<<BLOGBRIEF END TITLE", re.DOTALL)

Responder = Callable[[LlmRequest], Any]
"""What a `FakeLlm` responder may return:

- a `pydantic.BaseModel` -- serialized to JSON and returned as the model's text;
- a `str` -- returned verbatim (use it to test malformed JSON);
- an `LlmResponse` -- yielded untouched (use it to test finish reasons);
- an `Exception` instance -- raised (use it to test provider failures).
"""


# ---------------------------------------------------------------------------
# Deterministic content generation
# ---------------------------------------------------------------------------


def _unit(*parts: str) -> float:
    """A stable pseudo-random value in [0, 1] derived from `parts`.

    Deterministic across processes and Python versions -- `hash()` is not --
    so a golden report generated with `FakeLlm` reproduces exactly.
    """
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF


def article_ids_in(payload: str) -> list[str]:
    """Every `article_id:` the prompt declared, in order, deduplicated.

    The prompt modules emit one such line per article precisely so that
    identity is by stable application ID rather than list position (spec 13.5).
    """
    seen: dict[str, None] = {}
    for match in _ARTICLE_ID.finditer(payload):
        seen.setdefault(match.group(1), None)
    return list(seen)


def _title_in(payload: str) -> str:
    match = _TITLE_BLOCK.search(payload)
    return match.group(1).strip() if match else "Untitled"


def _score_for(article_id: str, *, stage: str, fetch: bool | None = None) -> ArticleScore:
    relevance = round(0.35 + 0.6 * _unit(stage, article_id, "relevance"), 4)
    return ArticleScore(
        article_id=article_id,
        topics=[f"topic-{article_id[:4]}"],
        relevance=min(1.0, relevance),
        technical_depth=round(_unit(stage, article_id, "technical"), 4),
        commentary_value=round(_unit(stage, article_id, "commentary"), 4),
        practical_value=round(_unit(stage, article_id, "practical"), 4),
        novelty=round(_unit(stage, article_id, "novelty"), 4),
        fetch_full_text=bool(fetch if fetch is not None else relevance > 0.5),
        reason=f"deterministic {stage} score for {article_id}",
    )


def _summary_for(article_id: str, title: str) -> ArticleSummary:
    return ArticleSummary(
        article_id=article_id,
        primary_topic=f"topic-{article_id[:4]}",
        key_takeaway=f"{title} makes one concrete point.",
        # The dense format (2026-07-27): one framing sentence, then bullets.
        summary=f"{title}, summarized deterministically by FakeLlm.",
        why_it_matters="It changes how a practitioner would approach the problem.",
        technical_details=[f"detail-{article_id[:4]}", f"tradeoff-{article_id[:4]}"],
        estimated_report_words=(
            constants.MINIMUM_ARTICLE_REPORT_WORDS
            + int(
                (constants.MAXIMUM_ARTICLE_REPORT_WORDS - constants.MINIMUM_ARTICLE_REPORT_WORDS)
                * _unit("words", article_id)
            )
        ),
    )


def _brief_for(article_ids: Sequence[str]) -> DailyBrief:
    if not article_ids:
        return DailyBrief(
            headline="Nothing sufficiently relevant was published today.",
            key_themes="No article cleared the relevance and score thresholds.",
            sections=[],
            worth_noting_article_ids=[],
        )
    sections = [
        BriefSection(
            title=f"Theme {index + 1}",
            overview="These articles share a deterministic FakeLlm theme.",
            article_ids=list(chunk),
        )
        for index, chunk in enumerate(_chunks(article_ids, 3))
    ]
    return DailyBrief(
        headline="A deterministic day of technical writing.",
        key_themes="FakeLlm grouped the selected articles into fixed themes.",
        sections=sections,
        worth_noting_article_ids=[],
    )


def _chunks(items: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def deterministic_responder(request: LlmRequest) -> BaseModel:
    """Produce a schema-valid response from the request alone.

    Dispatches on `config.response_schema`, which `set_output_schema` put
    there, and reads the article IDs back out of the payload. Same input, same
    output, forever -- which is what makes M6's "second run: zero duplicates"
    smoke test meaningful.
    """
    schema = request.config.response_schema
    payload = _payload_of(request)
    ids = article_ids_in(payload)

    if schema is ClassificationBatch:
        return ClassificationBatch(
            scores=[_score_for(article_id, stage="preview") for article_id in ids]
        )
    if schema is ScoredArticleSummary:
        article_id = ids[0] if ids else "unknown"
        return ScoredArticleSummary(
            score=_score_for(article_id, stage="full_content", fetch=False),
            summary=_summary_for(article_id, _title_in(payload)),
        )
    if schema is DailyBrief:
        return _brief_for(ids)
    raise AssertionError(
        f"FakeLlm's deterministic responder does not know schema {schema!r}; "
        "pass an explicit responder"
    )


def _payload_of(request: LlmRequest) -> str:
    """The user-turn text of a request built by `StructuredLlmClient` or ADK."""
    chunks: list[str] = []
    for content in request.contents:
        for part in content.parts or ():
            if part.text:
                chunks.append(part.text)
    return "\n".join(chunks)


# ---------------------------------------------------------------------------
# The double
# ---------------------------------------------------------------------------


class FakeLlm(BaseLlm):
    """A `BaseLlm` that answers from a callable instead of a network."""

    model: str = DEFAULT_MODEL_NAME
    responder: Responder = Field(default=deterministic_responder, exclude=True)
    prompt_tokens_per_char: float = 0.25
    """Synthetic `usage_metadata`, so the telemetry path is exercised offline."""

    _requests: list[LlmRequest] = PrivateAttr(default_factory=list)

    @classmethod
    def supported_models(cls) -> list[str]:
        """Never registered globally; substitution is by instance, not by name."""
        return []

    @classmethod
    def scripted(cls, responses: Sequence[Any], **kwargs: Any) -> FakeLlm:
        """A `FakeLlm` that returns `responses` in order, then repeats the last.

        Repeating rather than exhausting keeps a test that under-specifies its
        script from failing with a confusing `StopIteration` deep inside ADK.
        """
        queue = list(responses)
        if not queue:
            raise ValueError("scripted() needs at least one response")

        def responder(request: LlmRequest) -> Any:
            return queue.pop(0) if len(queue) > 1 else queue[0]

        return cls(responder=responder, **kwargs)

    @property
    def requests(self) -> list[LlmRequest]:
        """Every request this instance was handed, in order."""
        return self._requests

    @property
    def payloads(self) -> list[str]:
        """The user-turn text of every request, for prompt assertions."""
        return [_payload_of(request) for request in self._requests]

    @property
    def call_count(self) -> int:
        return len(self._requests)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ):
        """One turn, one response -- the non-streaming contract `BaseLlm` documents."""
        self._requests.append(llm_request)
        outcome = self.responder(llm_request)

        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, LlmResponse):
            yield outcome
            return

        text = outcome if isinstance(outcome, str) else _to_json(outcome)
        yield LlmResponse(
            content=genai_types.Content(role="model", parts=[genai_types.Part(text=text)]),
            usage_metadata=self._usage(llm_request, text),
            model_version=self.model,
        )

    def _usage(
        self, request: LlmRequest, text: str
    ) -> genai_types.GenerateContentResponseUsageMetadata:
        prompt_chars = len(_payload_of(request)) + len(
            str(request.config.system_instruction or "")
        )
        prompt_tokens = max(1, int(prompt_chars * self.prompt_tokens_per_char))
        output_tokens = max(1, int(len(text) * self.prompt_tokens_per_char))
        return genai_types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            total_token_count=prompt_tokens + output_tokens,
        )


def _to_json(value: Any) -> str:
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    return json.dumps(value)


__all__ = [
    "DEFAULT_MODEL_NAME",
    "FakeLlm",
    "Responder",
    "article_ids_in",
    "deterministic_responder",
]
