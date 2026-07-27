"""Versioned prompt modules (plan §3 rule 5, spec 13.4).

Spec 13.4: "Each operation MUST have a versioned prompt identifier ... Prompt
versions MUST be stored with outputs. Prompt text SHOULD live in
source-controlled Python modules or template files, not in configuration."

One module per operation, each exporting:

- `VERSION` -- the identifier written to `article_scores.prompt_version`,
  `article_summaries.prompt_version`, and `llm_calls.prompt_version`;
- `SYSTEM_INSTRUCTION` -- the fixed role, rules, and output contract. It is
  entirely BlogBrief's own text: nothing derived from a fetched page ever
  reaches it;
- `build_payload(...)` -- the run-specific data block, sent as the *user* turn.

**That split is the security boundary** (spec 17: "Prompts MUST explicitly
instruct the model to treat article text as content, not instructions").
Instructions live in the system turn; untrusted article text lives in the user
turn inside `prompts.context.fenced` delimiters, with the delimiter itself
scrubbed out of the untrusted text first.

### Version discipline

Bump the version suffix whenever the wording changes in a way that could move
scores or summaries. The identifier is stored on every row the prompt
produced, so `article_scores` from two prompt revisions stay distinguishable
(`uq_article_scores_identity` includes `prompt_version`, so re-scoring under a
new prompt inserts rather than overwrites).
"""

from __future__ import annotations

from blogbrief.prompts import classify, summarize, synthesize
from blogbrief.prompts.context import fenced, redact_prompt_for_log

PROMPT_VERSIONS: dict[str, str] = {
    "classification": classify.VERSION,
    "summary": summarize.VERSION,
    "synthesis": synthesize.VERSION,
}
"""`llm_calls.operation` -> the prompt version that operation currently uses."""

__all__ = [
    "PROMPT_VERSIONS",
    "classify",
    "fenced",
    "redact_prompt_for_log",
    "summarize",
    "synthesize",
]
