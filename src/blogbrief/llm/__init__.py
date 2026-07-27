"""The LLM stages' service layer (spec 11.8, 11.11, 11.14; plan §7 M5).

Layered exactly as M3's `ingestion` and M4's `content` are:

- `client.py` -- the model seam. One structured call in, a validated pydantic
  object plus a telemetry record out. Knows nothing about the database.
- `classification.py`, `summarization.py`, `synthesis.py` -- the
  database-aware orchestrators, one per spec stage. Everything the spec
  actually mandates lives here, so it is testable without an ADK `Runner`.
- `fake.py` -- `FakeLlm`, the `BaseLlm` substitute that makes all of the above
  runnable offline and deterministically.

The ADK stage agents in `sub_agents/` are thin wrappers over these.
"""

from __future__ import annotations

from blogbrief.llm.client import (
    CallOutcome,
    CallRecord,
    StructuredLlmClient,
    model_for,
    resolve_model,
)
from blogbrief.llm.fake import FakeLlm, deterministic_responder

__all__ = [
    "CallOutcome",
    "CallRecord",
    "FakeLlm",
    "StructuredLlmClient",
    "deterministic_responder",
    "model_for",
    "resolve_model",
]
