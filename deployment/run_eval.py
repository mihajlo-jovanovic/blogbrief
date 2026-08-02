"""Runs the classification golden cases through the **managed** Vertex AI Gen AI
Evaluation Service, so the result is visible in the GCP Console (evals phase A).

USER-RUN ONLY. Like `deploy.py`, no agent may execute this script -- it creates
billable GCP resources. The human runs::

    uv run python deployment/run_eval.py --dry-run   # builds everything, creates nothing
    uv run python deployment/run_eval.py             # for real

See `deployment/RUNBOOK.md` §9b for the env vars, §10 for the teardown, and
where to look in the Console afterwards.

### Why this exists alongside `adk eval`

`tests/eval/` already evaluates this exact stage, and it is the *better* eval:
its `relevance_bucket_match` metric (`blogbrief/evaluation/metrics.py`) checks
the thing spec 11.8 actually asks for. But `adk eval` is a local CLI. It writes
results to `tests/eval/.adk/eval_history/`, and `--eval_storage_uri gs://...`
only moves those JSON files into a bucket -- neither produces anything the GCP
Console can show. Console-visible evaluation is a different product: the managed
service, which owns `EvaluationItem` / `EvaluationSet` / `EvaluationRun`
resources and runs inference and metric computation server-side.

So this script is a *second* path over the *same* golden cases, not a
replacement. Both read `blogbrief.evaluation.golden_cases`, so neither can drift
from the production prompt without the other noticing.

### The metric here is not trustworthy, and that is the point

`relevance_bucket_match` **cannot run in the managed service.** ADK loads it by
dotted path with `importlib.import_module` inside the local process; the managed
service computes metrics on Google's side and cannot import this repo. Every
metric in `types.PrebuiltMetric` on 1.162.0 is an LLM-as-judge or rubric metric
-- there is no computation-based `exact_match` among them -- so phase A picks
the least-bad one and accepts that the number is close to meaningless.

`final_response_match_v2` is least-bad only because it is the one prebuilt metric
that *reads the golden response at all*; the reference-free ones
(`GENERAL_QUALITY`, `TEXT_QUALITY`) would be judging the prose quality of a JSON
object of numbers. Its specific failure here is worth stating so nobody reads
the score as quality: the golden response carries **bands**
(`relevance_min`/`relevance_max`, see `golden_cases.golden_reference`) while the
model returns a **value** (`relevance`). A judge comparing those two documents
sees a schema mismatch, not a band check. It may mark a perfectly in-band answer
as non-matching, and it has no way to reward a 0.82 that lands inside [0.7, 1.0].

Phase A therefore proves the plumbing and teaches the Console surface. The score
it produces is not evidence about classification quality -- the local `adk eval`
run remains the honest measurement.

### The phase B route, deliberately not taken here

`types.Metric` has a `remote_custom_function` field, documented as "the
evaluation function for the custom code execution metric. This custom code is
run remotely in the evaluation service." That is the likely way to port
`relevance_bucket_match` properly, and `create_evaluation_metric` would register
it as a reusable `EvaluationMetric` resource. Untried: it needs its own spike,
and phase A is worth having first because it answers whether the Console view
justifies the effort.

### Resource flow

The managed API is not one call. It is:

    per case:  write request JSON to GCS -> create_evaluation_item(REQUEST)
    once:      create_evaluation_set(item resource names)
    once:      create_evaluation_run(dataset=that set, dest=GCS, metrics=[...],
                                     inference_configs={candidate: model})

`create_evaluation_item` takes a `gcs_uri` rather than an inline payload, which
is why the upload comes first. The request payload is built through the SDK's
own pydantic models and dumped with `by_alias=True`: the wire format is
camelCase (`goldenResponse`), and letting the SDK own that is safer than
hand-writing the JSON keys here.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - import-time only for type checkers
    from blogbrief.evaluation.golden_cases import GoldenCase

PROJECT_ENV_VAR = "BLOGBRIEF_GCP_PROJECT"
LOCATION_ENV_VAR = "BLOGBRIEF_GCP_LOCATION"
STATE_BUCKET_ENV_VAR = "BLOGBRIEF_STATE_BUCKET"
STATE_PREFIX_ENV_VAR = "BLOGBRIEF_STATE_PREFIX"
MODEL_ENV_VAR = "BLOGBRIEF_CLASSIFICATION_MODEL"

DEFAULT_LOCATION = "us-central1"
DEFAULT_MODEL = "gemini-2.5-flash"

#: The one prebuilt metric that reads the golden response. See the module
#: docstring for why its score should not be believed.
METRIC_NAME = "final_response_match_v2"

#: Name of the inference candidate in the run. The Console groups results by it,
#: and a run comparing two models would add a second entry here.
CANDIDATE = "classify"

#: Everything this script writes lives under here, inside the state bucket, so
#: eval output never mingles with `blogbrief.db` or the rendered reports.
EVAL_ROOT = "evals"


def run_id(now: dt.datetime | None = None) -> str:
    """A sortable id that distinguishes one invocation's objects from the next.

    UTC and second-resolution: two runs in the same second would collide, which
    is not a scenario a human-run script has.
    """
    moment = now or dt.datetime.now(dt.UTC)
    return moment.strftime("%Y%m%dT%H%M%SZ")


def object_prefix(state_prefix: str, identifier: str) -> str:
    """The bucket-relative prefix owning one run's objects.

    `state_prefix` is the deployment's `BLOGBRIEF_STATE_PREFIX` (often "prod",
    sometimes empty for the bucket root), kept so eval objects sit beside the
    state they evaluate rather than in a parallel hierarchy.
    """
    parts = [part for part in (state_prefix.strip("/"), EVAL_ROOT, identifier) if part]
    return "/".join(parts)


def request_blob_name(state_prefix: str, identifier: str, eval_id: str) -> str:
    """Where one golden case's request JSON is uploaded."""
    return f"{object_prefix(state_prefix, identifier)}/requests/{eval_id}.json"


def results_uri(bucket: str, state_prefix: str, identifier: str) -> str:
    """The `dest=` prefix the service writes evaluation results under."""
    return f"gs://{bucket.removeprefix('gs://')}/{object_prefix(state_prefix, identifier)}/results"


def request_payload(case: GoldenCase, *, config: Any) -> dict[str, Any]:
    """One golden case as an `EvaluationItemRequest`, in wire (camelCase) form.

    The prompt text is built by the **production** prompt builder, exactly as
    `golden_cases.build_eval_set` does for the ADK path -- that shared call is
    what stops the two eval paths from drifting apart or from drifting away from
    what the pipeline actually sends. The system instruction is not included
    here: it belongs to the inference config, not the case.

    The golden response is the band document, which the chosen prebuilt metric
    will misread (module docstring). It is stored faithfully anyway, because it
    is what a correctly-ported phase B metric will need.
    """
    from vertexai._genai import types as vertex_types

    from blogbrief.prompts import classify as classify_prompt

    prompt = classify_prompt.build_prompt(case.previews, config=config)
    reference = _golden_reference_json(case)
    request = vertex_types.EvaluationItemRequest(
        prompt=vertex_types.EvaluationPrompt(text=prompt.payload),
        golden_response=vertex_types.CandidateResponse(
            candidate=CANDIDATE, text=reference
        ),
    )
    return request.model_dump(by_alias=True, exclude_none=True)


def _golden_reference_json(case: GoldenCase) -> str:
    """The expected-scores document, serialized the same way the ADK set does."""
    from blogbrief.evaluation import golden_cases

    return json.dumps(golden_cases.golden_reference(case), indent=2)


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(
            f"{name} is not set. See deployment/RUNBOOK.md §9b for the full list."
        )
    return value


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the classification golden cases through the managed Vertex AI "
            "Gen AI Evaluation Service."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Build and print every payload and resource name, then stop without "
            "contacting GCP. The only way to inspect what would be sent."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    # Heavy imports live here, not at module scope, so the unit tests can import
    # this module and exercise the pure functions above -- the same reason
    # deploy.py does it.
    import vertexai
    from vertexai._genai import types as vertex_types

    from blogbrief.evaluation import golden_cases

    project = _require_env(PROJECT_ENV_VAR)
    location = os.environ.get(LOCATION_ENV_VAR, DEFAULT_LOCATION)
    bucket = _require_env(STATE_BUCKET_ENV_VAR).removeprefix("gs://")
    state_prefix = os.environ.get(STATE_PREFIX_ENV_VAR, "").strip()
    model = os.environ.get(MODEL_ENV_VAR, DEFAULT_MODEL)

    identifier = run_id()
    config = golden_cases.eval_config()
    cases = golden_cases.GOLDEN_CASES
    destination = results_uri(bucket, state_prefix, identifier)

    print(f"project={project} location={location} model={model}")
    print(f"cases={len(cases)} metric={METRIC_NAME}")
    print(f"results -> {destination}")
    print()

    payloads = [
        (case.eval_id, request_blob_name(state_prefix, identifier, case.eval_id),
         request_payload(case, config=config))
        for case in cases
    ]

    if args.dry_run:
        for eval_id, blob_name, payload in payloads:
            print(f"--- {eval_id} -> gs://{bucket}/{blob_name}")
            print(json.dumps(payload, indent=2))
            print()
        print("Dry run: nothing was uploaded and no GCP resources were created.")
        return

    import google.cloud.storage as gcs

    storage_client = gcs.Client(project=project)
    storage_bucket = storage_client.bucket(bucket)
    client = vertexai.Client(project=project, location=location)

    item_names: list[str] = []
    for eval_id, blob_name, payload in payloads:
        storage_bucket.blob(blob_name).upload_from_string(
            json.dumps(payload, indent=2), content_type="application/json"
        )
        item = client.evals.create_evaluation_item(
            evaluation_item_type=vertex_types.EvaluationItemType.REQUEST,
            gcs_uri=f"gs://{bucket}/{blob_name}",
            display_name=f"{golden_cases.EVAL_SET_ID}:{eval_id}",
        )
        if item.name is None:
            raise SystemExit(f"Vertex returned an EvaluationItem with no name for {eval_id}.")
        item_names.append(item.name)
        print(f"item  {eval_id:<24} {item.name}")

    evaluation_set = client.evals.create_evaluation_set(
        evaluation_items=item_names,
        display_name=f"{golden_cases.EVAL_SET_NAME} ({identifier})",
    )
    print(f"set   {evaluation_set.name}")

    evaluation_run = client.evals.create_evaluation_run(
        dataset=vertex_types.EvaluationRunDataSource(
            evaluation_set=evaluation_set.name
        ),
        dest=destination,
        metrics=[vertex_types.EvaluationRunMetric(metric=METRIC_NAME)],
        display_name=f"blogbrief-classify-{identifier}",
        inference_configs={
            CANDIDATE: vertex_types.EvaluationRunInferenceConfig(model=model)
        },
        labels={"project": "blogbrief", "stage": "classify", "phase": "a"},
    )
    print(f"run   {evaluation_run.name}")
    print()
    print(
        "The run is asynchronous. Poll it with "
        "`client.evals.get_evaluation_run(name=...)`, or find it in the Cloud "
        "Console under Vertex AI -> Evaluation. Results land at "
        f"{destination}."
    )
    print("Remember the teardown in RUNBOOK.md §10: these resources persist.")


if __name__ == "__main__":
    main()
