"""ADK eval material for the classification stage (plan §5, M7).

Plan §5 asks for "3-5 golden classification cases as an ADK eval set" runnable
with `adk eval`, plus an honest account of "what the tooling does and doesn't
give us". This package is the runnable half; `LEARNINGS.md`'s M7 entry is the
account. `tests/eval/README.md` has the command.

Why it lives in the shipped package rather than beside the eval files:

1. `adk eval` loads a custom metric by **dotted module path**
   (`evaluation/custom_metric_evaluator.py`: `importlib.import_module` on
   `custom_metrics[...].code_config.name`), so the metric has to be importable
   from wherever the command is run. `blogbrief.evaluation.metrics` always is;
   `tests.eval.something` depends on the cwd.
2. The golden payloads are built by the **production** prompt builder
   (`prompts.classify.build_prompt`), so the eval cannot drift into evaluating
   a prompt the pipeline no longer sends. Sharing that code across the
   generator, the committed eval set, and the offline test that compares them
   needs one importable home.
"""

from __future__ import annotations

__all__ = ["golden_cases", "metrics"]
