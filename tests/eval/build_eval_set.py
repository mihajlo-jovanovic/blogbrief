"""Regenerate `classify_agent/classify.evalset.json` from the golden cases.

    uv run python tests/eval/build_eval_set.py

Run this after any change to `prompts/classify.py` or to
`blogbrief.evaluation.golden_cases`. `tests/unit/test_evaluation.py` fails when
the committed file and the generator disagree, so the suite tells you when it
is needed rather than leaving a stale eval set to be discovered by a confusing
`adk eval` result months later.
"""

from __future__ import annotations

from pathlib import Path

from blogbrief.evaluation.golden_cases import write_eval_set

EVAL_SET_PATH = Path(__file__).resolve().parent / "classify_agent" / "classify.evalset.json"


def main() -> None:
    path = write_eval_set(EVAL_SET_PATH)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
