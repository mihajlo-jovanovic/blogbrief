"""Direct Anthropic API models, for local runs (`llm.provider: anthropic`).

Authentication is the official `anthropic` SDK's default resolution -- export
`ANTHROPIC_API_KEY` and every stage's calls go to the Anthropic API. Built on
ADK's `AnthropicLlm`, which wraps the SDK's `AsyncAnthropic` client, so the
request/response mapping (contents, system instruction, usage metadata) is
ADK's own; this subclass only patches the two places where that mapping and
this pipeline's needs diverge (sampling parameters and structured output).
"""

from __future__ import annotations

from typing import Any

from google.adk.models.anthropic_llm import AnthropicLlm
from pydantic import BaseModel

from blogbrief.errors import LLMConfigurationError

# Constraint keywords Anthropic structured outputs reject (numerical/string/
# array constraints, formats, defaults). The pipeline's schemas enforce these
# with validators instead (`schemas._clamp_unit`, `_trim_bullets`), so
# stripping them here loses nothing.
_UNSUPPORTED_KEYS = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "format",
        "default",
    }
)


class AnthropicDirectLlm(AnthropicLlm):
    """ADK's `AnthropicLlm`, adjusted for this pipeline's request shape."""

    def _build_anthropic_kwargs(
        self,
        llm_request: Any,
        messages: Any,
        tools: Any,
        tool_choice: Any,
        thinking: Any,
    ) -> dict[str, Any]:
        kwargs = super()._build_anthropic_kwargs(
            llm_request, messages, tools, tool_choice, thinking
        )

        # Claude Opus 4.7+ / Sonnet 5 return 400 for sampling parameters; the
        # pipeline's determinism intent stays expressed in the prompts.
        kwargs.pop("temperature", None)
        kwargs.pop("top_p", None)
        kwargs.pop("top_k", None)

        # ADK's `AnthropicLlm` ignores `response_schema` (the field
        # `LlmRequest.set_output_schema` and `LlmAgent.output_schema`
        # populate); map it onto Anthropic structured outputs so all three
        # stages keep schema-constrained JSON.
        schema = llm_request.config.response_schema if llm_request.config else None
        if schema is not None:
            kwargs["output_config"] = {
                "format": {"type": "json_schema", "schema": _output_format_schema(schema)}
            }

        return kwargs


def _output_format_schema(schema: object) -> dict[str, Any]:
    """A `response_schema` value as an Anthropic structured-outputs schema."""
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        raw = schema.model_json_schema()
    elif isinstance(schema, dict):
        raw = schema
    else:
        raise LLMConfigurationError(
            f"the anthropic provider cannot express a response schema of type "
            f"{type(schema).__name__}; use a pydantic model class or a dict schema"
        )
    return _sanitize(raw)


def _sanitize(node: Any) -> Any:
    """Strip unsupported constraint keywords and close every object schema."""
    if isinstance(node, dict):
        cleaned: dict[str, Any] = {}
        for key, value in node.items():
            if key in ("properties", "$defs"):
                # Name -> schema maps: the *names* are not schema keywords, so
                # recurse into the values without filtering the keys.
                cleaned[key] = {name: _sanitize(sub) for name, sub in value.items()}
            elif key in _UNSUPPORTED_KEYS:
                continue
            else:
                cleaned[key] = _sanitize(value)
        if cleaned.get("type") == "object" or "properties" in cleaned:
            cleaned["additionalProperties"] = False
        return cleaned
    if isinstance(node, list):
        return [_sanitize(item) for item in node]
    return node


__all__ = ["AnthropicDirectLlm"]
