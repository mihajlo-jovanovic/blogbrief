"""Pydantic schemas for the M0 spike agent."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SpikeLlmCheck(BaseModel):
    """Structured output of the M0 spike's LLM stage.

    Proves: OpenAI egress from the runtime, OPENAI_API_KEY availability,
    LiteLlm + ``output_schema`` structured output, and state flow between a
    deterministic ``BaseAgent`` stage and an ``LlmAgent`` stage.
    """

    greeting: str = Field(description="A short greeting from the model.")
    probe_summary: str = Field(
        description="One-sentence summary of the probe results the model was shown."
    )
    probes_all_ok: bool = Field(
        description="True only if every probe in the supplied results reported ok=true."
    )
