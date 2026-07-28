# ADK eval set — preview classification (plan §5, M7)

Five golden cases for spec 11.8's triage stage, runnable with `adk eval`.

## Run it (makes live Gemini calls — human-run, like the deploy)

```bash
export GOOGLE_GENAI_USE_VERTEXAI=true
export GOOGLE_CLOUD_PROJECT=<project>
export GOOGLE_CLOUD_LOCATION=us-central1
export BLOGBRIEF_CLASSIFICATION_MODEL=gemini-2.5-flash   # what the agent uses

uv run adk eval \
  tests/eval/classify_agent \
  tests/eval/classify_agent/classify.evalset.json \
  --config_file_path tests/eval/classify_agent/test_config.json \
  --print_detailed_results
```

One case at a time:

```bash
uv run adk eval tests/eval/classify_agent \
  "tests/eval/classify_agent/classify.evalset.json:terse-title-in-scope" \
  --config_file_path tests/eval/classify_agent/test_config.json
```

Results are written by `LocalEvalSetResultsManager` into
`tests/eval/.adk/eval_history/`.

## What is here

| File | What it is |
|---|---|
| `classify_agent/agent.py` | A thin `LlmAgent` sending the *production* classify request (same system instruction, same `output_schema`). Not `ClassifyPreviewsAgent` — its docstring explains why at length. |
| `classify_agent/classify.evalset.json` | Generated, do not hand-edit. Five cases; payloads built by `prompts.classify.build_prompt`. |
| `classify_agent/test_config.json` | One criterion: the custom `relevance_bucket_match` metric at threshold 0.8. |
| `build_eval_set.py` | Regenerates the eval set: `uv run python tests/eval/build_eval_set.py`. |
| `blogbrief/evaluation/golden_cases.py` | The cases as data, with the rationale for each. |
| `blogbrief/evaluation/metrics.py` | The custom metric, and why none of ADK's built-ins fit. |

## The offline half

`tests/unit/test_evaluation.py` runs in the ordinary suite and makes no model
call. It checks that the committed eval set still matches the generator (so a
prompt edit cannot silently invalidate the cases), that it validates against
ADK's own `EvalSet` model, and that the metric scores in-band, out-of-band,
renamed-id, and malformed responses the way the docstring claims.
