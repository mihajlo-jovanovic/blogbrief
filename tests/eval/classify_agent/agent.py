"""The agent `adk eval` drives for the classification eval set (plan §5).

### Why this is not `ClassifyPreviewsAgent`

The obvious thing to evaluate is the pipeline's own classify stage. It cannot
be, and the reason is worth stating precisely rather than hand-waving:

1. **`adk eval` scores an agent's final *response*.** It runs the agent through
   a `Runner`, collects the invocation's final response content, and hands that
   to the metrics. `ClassifyPreviewsAgent` is a `BaseAgent` driver (it fans out
   over `classification_batch_size` batches, which a single `LlmAgent` cannot
   do -- see its docstring), and its final response is a one-line count summary
   like "12 article(s) classified". The scores themselves go to
   `article_scores` rows in SQLite. Evaluating the stage object would evaluate
   that sentence.
2. **Its inputs are database rows, not user content.** It reads
   `state["to_classify_ids"]` and loads the previews from SQLite. An eval case
   supplies `user_content`, so driving the real stage would mean shipping a
   seeded database with the eval set and reducing the "eval case" to an id
   list -- at which point the eval set no longer shows a reader what is being
   tested.

So this module is a thin `LlmAgent` that sends **the same request the pipeline
sends**: the production system instruction (`prompts.classify.SYSTEM_INSTRUCTION`,
via `static_instruction`), the production user payload (built by
`prompts.classify.build_prompt` and stored in the eval cases), and the
production `output_schema` (`schemas.ClassificationBatch`). What it does not
carry is the batching, telemetry, and persistence around that call -- which are
covered by unit and integration tests, and are not what an eval is for.

`include_contents='none'` matches plan §3 rule 4, and still admits the current
turn's user content: ADK's contents flow documents that "when
include_contents='none', we want to include: the current user input"
(`flows/llm_flows/contents.py`), which is exactly the eval case's payload.

**This makes live model calls.** It is a human-run command, like the deploy;
the offline suite only checks that the eval set is well-formed and that the
custom metric scores correctly. See `tests/eval/README.md`.
"""

from __future__ import annotations

import os

from google.adk.agents import LlmAgent
from google.genai import types as genai_types

from blogbrief.prompts import classify as classify_prompt
from blogbrief.schemas import ClassificationBatch

MODEL = os.environ.get("BLOGBRIEF_CLASSIFICATION_MODEL", "gemini-2.5-flash")

root_agent = LlmAgent(
    name="classify_eval",
    model=MODEL,
    include_contents="none",
    output_schema=ClassificationBatch,
    output_key="scores",
    static_instruction=classify_prompt.SYSTEM_INSTRUCTION,
    # Temperature 0 for the same reason the pipeline uses it: an eval that
    # scores differently on a rerun measures sampling noise, not the prompt.
    generate_content_config=genai_types.GenerateContentConfig(temperature=0),
)
