# BlogBrief Deployment Runbook (M7)

Everything in this file is **run by you** (the human). The agents that built
this milestone are under a hard constraint never to run `gcloud`, `gsutil`,
`bq`, or any script that creates, modifies, or deletes GCP resources —
including `deploy.py`. The commands below have therefore been **written but
never executed**; treat the first pass through as a verification run, and
amend this file and `LEARNINGS.md` with whatever it teaches you.

For the M0 spike (which validated the mechanisms this builds on — bundled
binary exec, GCS round-trip, tracing, Gemini on Vertex) see
`deployment/m0_spike/RUNBOOK.md`. Its §3–§4 IAM steps are still the reference
for finding and granting the Agent Engine service agent, and its "Uncertainty
flag" about the service-agent email still applies.

Run every command from the repo root unless noted otherwise.

---

## 0. Shell variables

```bash
export PROJECT=your-project-id
export LOCATION=us-central1
export STAGING_BUCKET=blogbrief-staging      # build tarballs
export STATE_BUCKET=blogbrief-state          # SQLite state + rendered reports

# Read by deployment/deploy.py
export BLOGBRIEF_GCP_PROJECT="${PROJECT}"
export BLOGBRIEF_GCP_LOCATION="${LOCATION}"
export BLOGBRIEF_STAGING_BUCKET="${STAGING_BUCKET}"
export BLOGBRIEF_STATE_BUCKET="${STATE_BUCKET}"
export BLOGBRIEF_STATE_PREFIX=prod           # optional; omit for the bucket root

# Forwarded onto the engine, because config/sources.yaml refers to them as ${VAR}
export BLOGBRIEF_CLASSIFICATION_MODEL=gemini-2.5-flash
export BLOGBRIEF_SUMMARIZATION_MODEL=gemini-2.5-pro
export BLOGBRIEF_SYNTHESIS_MODEL=gemini-2.5-pro
```

## 1. Build the linux/amd64 BlogWatcher binary

```bash
./deployment/build_blogwatcher.sh
ls -l deployment/bin/blogwatcher-linux-amd64
```

`deploy.py` refuses to run without it. The exec bit does not survive the
`extra_packages` tarball, so the entrypoint restores it at container start
(`blogbrief_deployment/entrypoint.py::resolve_binary`) — M0's finding, reused.

## 2. Create the buckets

```bash
gcloud storage buckets create "gs://${STAGING_BUCKET}" --project="${PROJECT}" --location="${LOCATION}"
gcloud storage buckets create "gs://${STATE_BUCKET}"   --project="${PROJECT}" --location="${LOCATION}"
```

Consider object versioning on the state bucket — it is the only copy of the
run history, and versioning turns a bad push into an undo:

```bash
gcloud storage buckets update "gs://${STATE_BUCKET}" --versioning
```

## 3. Grant the Agent Engine service agent access to the state bucket

```bash
export PROJECT_NUMBER=$(gcloud projects describe "${PROJECT}" --format='value(projectNumber)')
export SERVICE_AGENT="service-${PROJECT_NUMBER}@gcp-sa-aiplatform-re.iam.gserviceaccount.com"

gcloud storage buckets add-iam-policy-binding "gs://${STATE_BUCKET}" \
  --member="serviceAccount:${SERVICE_AGENT}" \
  --role="roles/storage.objectAdmin"

gcloud projects add-iam-policy-binding "${PROJECT}" \
  --member="serviceAccount:${SERVICE_AGENT}" \
  --role="roles/aiplatform.user"
```

`objectAdmin` rather than `objectCreator`: `PushStateAgent` uploads a temp
object, copies it over the final name, and **deletes** the temp (plan §4.2's
atomic-ish upload), so it needs delete as well as write. `aiplatform.user` is
what lets the runtime call Gemini on Vertex with its own ADC — no API key, no
Secret Manager (plan §2).

## 4. Check the configuration the deploy will bundle

```bash
uv run blogbrief validate
```

`deploy.py` stages `config/sources.yaml` into the package as
`blogbrief_deployment/sources.yaml`. Everything in it ships as-is except
`paths.*` and `gcs.*`, which the entrypoint replaces from env vars. Point at a
different file with `BLOGBRIEF_CONFIG=/path/to/other.yaml`.

## 5. Deploy

```bash
uv run python deployment/deploy.py
```

Prints the staged package path, then the created engine's resource name:

```
projects/<PROJECT_NUMBER>/locations/us-central1/reasoningEngines/<ENGINE_ID>
```

```bash
export ENGINE=projects/${PROJECT_NUMBER}/locations/${LOCATION}/reasoningEngines/<ENGINE_ID>
```

Deploys take several minutes (the container installs `REQUIREMENTS` from
scratch). What it bundles, and why, is in `deploy.py`'s module docstring.

## 6. Trigger one run by hand before scheduling it

```bash
uv run python - <<'PY'
import os, vertexai
from vertexai import agent_engines
vertexai.init(project=os.environ["PROJECT"], location=os.environ["LOCATION"])
engine = agent_engines.get(os.environ["ENGINE"])
for event in engine.stream_query(user_id="scheduler", message="Produce today's briefing."):
    print(event)
PY
```

Then check, in order:

```bash
# The state objects exist and are today's
gcloud storage ls -l "gs://${STATE_BUCKET}/${BLOGBRIEF_STATE_PREFIX:-}/state/"
gcloud storage ls -l "gs://${STATE_BUCKET}/${BLOGBRIEF_STATE_PREFIX:-}/reports/"

# No temporary object was left behind (a stray *.uploading means a push died
# between the copy and the delete — harmless, but worth knowing)
gcloud storage ls "gs://${STATE_BUCKET}/**/*.uploading" || echo "clean"

# Read the report the run produced
gcloud storage cat "gs://${STATE_BUCKET}/${BLOGBRIEF_STATE_PREFIX:-}/reports/$(date -u +%F).md"

# Stage spans in Cloud Trace (AdkApp was created with enable_tracing=True)
gcloud logging read \
  'resource.type="aiplatform.googleapis.com/ReasoningEngine" severity>=WARNING' \
  --project="${PROJECT}" --limit=50 --freshness=1h
```

The **second** manual run is the one that matters: it proves the pull half.
Cross-run dedup (spec 11.5, 15.4) only works if `PullStateAgent` found
yesterday's database, so a second run on the same day should discover nothing
new and report zero duplicates — the same property
`tests/integration/test_root_agent_smoke.py` asserts locally.

## 7. Schedule it daily

Cloud Scheduler calls the Agent Engine `:query` endpoint with OAuth:

```bash
gcloud services enable cloudscheduler.googleapis.com --project="${PROJECT}"

gcloud iam service-accounts create blogbrief-scheduler \
  --project="${PROJECT}" \
  --display-name="Invokes the BlogBrief Agent Engine daily"

export SCHEDULER_SA="blogbrief-scheduler@${PROJECT}.iam.gserviceaccount.com"

gcloud projects add-iam-policy-binding "${PROJECT}" \
  --member="serviceAccount:${SCHEDULER_SA}" \
  --role="roles/aiplatform.user"

gcloud scheduler jobs create http blogbrief-daily \
  --project="${PROJECT}" \
  --location="${LOCATION}" \
  --schedule="0 10 * * *" \
  --time-zone="Etc/UTC" \
  --uri="https://${LOCATION}-aiplatform.googleapis.com/v1/${ENGINE}:streamQuery" \
  --http-method=POST \
  --headers="Content-Type=application/json" \
  --message-body='{"class_method":"stream_query","input":{"user_id":"scheduler","message":"Produce today'"'"'s briefing."}}' \
  --oauth-service-account-email="${SCHEDULER_SA}" \
  --attempt-deadline=1800s \
  --max-retry-attempts=0
```

Notes on the flags that are not obvious:

- **`:streamQuery`, not `:query`, and `stream_query`, not `async_stream_query`.**
  `AdkApp` registers no pipeline method under the sync mode — `:query` serves
  only `get_session`/`list_sessions`/`create_session`/`delete_session`. Posting
  any query method there returns HTTP 400 `INVALID_ARGUMENT` without running a
  line of our code. Both streaming methods are reachable at `:streamQuery`;
  `stream_query` is the SDK default and the one the manual runs in §6 use, so
  scheduling it means the scheduled path and the hand-tested path are the same
  path. `deploy.py` holds these as `SCHEDULER_CLASS_METHOD`/`SCHEDULER_ENDPOINT`
  and prints the full target URI after a successful create; a unit test pins
  them against `AdkApp.register_operations()` and against this file.
- `--max-retry-attempts=0`. Exactly one run writes per day — that assumption
  is what makes GCS-synced SQLite safe (plan §4.2). A retry racing a run still
  in flight would have two containers pushing over each other.
- `--attempt-deadline=1800s` is Scheduler's ceiling on the HTTP call, not Agent
  Engine's on the invocation. Scheduler holds the connection for the whole
  streamed response, so this has to cover the entire run, not just its start.
- `0 10 * * *` in `Etc/UTC` is 06:00 US Eastern in summer (05:00 in winter —
  the job does not follow daylight time). The report date comes from "today in
  UTC" inside the container, so keep the time zone `Etc/UTC` and the hour well
  clear of midnight UTC; otherwise the cron date and the report filename can
  disagree.

Trigger it once immediately rather than waiting for the next fire:

```bash
gcloud scheduler jobs run blogbrief-daily --project="${PROJECT}" --location="${LOCATION}"
```

**`jobs run` exiting 0 does not mean the run happened.** It reports that the
trigger was accepted, not that the target answered 2xx — a 400 from Agent Engine
looks identical at the shell. Verify against the attempt record and the
artifacts:

```bash
# Empty `status:` means the target returned 2xx. `code: 3` is INVALID_ARGUMENT.
gcloud scheduler jobs describe blogbrief-daily \
  --project="${PROJECT}" --location="${LOCATION}" \
  --format="yaml(state,schedule,timeZone,lastAttemptTime,status,httpTarget.uri)"

# The HTTP status Scheduler saw, with the failing URL
gcloud logging read \
  'resource.type="cloud_scheduler_job" resource.labels.job_id="blogbrief-daily"' \
  --project="${PROJECT}" --limit=10 --freshness=12h

# The proof: state and report objects stamped after the trigger
gcloud storage ls -l "gs://${STATE_BUCKET}/${BLOGBRIEF_STATE_PREFIX:-}/state/"
gcloud storage ls -l "gs://${STATE_BUCKET}/${BLOGBRIEF_STATE_PREFIX:-}/reports/"
```

## 8. Run the classification eval set (optional, makes live model calls)

The same five golden cases can be run two ways. They read the same
`blogbrief.evaluation.golden_cases` module, so neither path can drift from the
production prompt without the other noticing. **§8a is the honest measurement;
§8b is the one you can see in the Console.**

### 8a. Locally, with `adk eval`

```bash
export GOOGLE_GENAI_USE_VERTEXAI=true
export GOOGLE_CLOUD_PROJECT="${PROJECT}"
export GOOGLE_CLOUD_LOCATION="${LOCATION}"

uv run adk eval \
  tests/eval/classify_agent \
  tests/eval/classify_agent/classify.evalset.json \
  --config_file_path tests/eval/classify_agent/test_config.json \
  --print_detailed_results
```

Five golden preview cases scored by a custom metric. `tests/eval/README.md`
explains what it does and does not cover; `blogbrief/evaluation/metrics.py`
explains why none of ADK's built-in metrics fit a stage whose output is JSON
numbers.

Results land in `tests/eval/.adk/eval_history/`. Nothing here reaches the
Console — `adk eval` is a local CLI, and its `--eval_storage_uri gs://...` only
moves those same JSON files into a bucket.

### 8b. On GCP, with the managed Gen AI Evaluation Service

Creates `EvaluationItem` / `EvaluationSet` / `EvaluationRun` resources, which
*are* Console-visible. Needs the dev dependency group (`pandas`, `tqdm` — see
the comment in `pyproject.toml` for why the documented
`google-cloud-aiplatform[evaluation]` extra is not usable here):

```bash
uv sync

export BLOGBRIEF_GCP_PROJECT="${PROJECT}"
export BLOGBRIEF_GCP_LOCATION="${LOCATION}"
export BLOGBRIEF_STATE_BUCKET="${STATE_BUCKET}"
export BLOGBRIEF_STATE_PREFIX=prod           # optional; omit for the bucket root
export BLOGBRIEF_CLASSIFICATION_MODEL=gemini-2.5-flash

# Inspect every payload and object name, create nothing:
uv run python deployment/run_eval.py --dry-run

# For real:
uv run python deployment/run_eval.py
```

What it creates, per invocation:

| Resource | Count | Where |
|---|---|---|
| Request JSON objects | 5 | `gs://${STATE_BUCKET}/${PREFIX}/evals/<run-id>/requests/` |
| `EvaluationItem` (REQUEST) | 5 | Vertex AI, region `${LOCATION}` |
| `EvaluationSet` | 1 | Vertex AI |
| `EvaluationRun` | 1 | Vertex AI |
| Result objects | — | `gs://${STATE_BUCKET}/${PREFIX}/evals/<run-id>/results/` |

The run is **asynchronous** — the script returns as soon as it is created. It
performs inference against `${BLOGBRIEF_CLASSIFICATION_MODEL}` on all five cases
and then judges the output, so it makes live billed model calls twice over.
Find it in the Console under **Vertex AI → Evaluation**, or poll it:

```bash
uv run python - <<'PY'
import os, vertexai
client = vertexai.Client(project=os.environ["PROJECT"], location=os.environ["LOCATION"])
run = client.evals.get_evaluation_run(name=os.environ["EVAL_RUN"])   # printed by run_eval.py
print(run.state if hasattr(run, "state") else run)
PY
```

**Do not trust the score.** The metric is `final_response_match_v2`, an
LLM-as-judge, chosen only because it is the one prebuilt metric on 1.162.0 that
reads the golden response at all. The golden response carries *bands*
(`relevance_min`/`relevance_max`) while the model returns a *value*
(`relevance`), so the judge is comparing mismatched schemas — it can mark an
in-band answer as wrong and cannot reward a 0.82 that lands inside [0.7, 1.0].
The real metric, `relevance_bucket_match`, cannot run server-side; §8a remains
the measurement. `deployment/run_eval.py`'s module docstring covers this in
full, including the `Metric.remote_custom_function` route for porting it
properly.

## 9. Teardown

```bash
# The engine (stops all cost)
uv run python - <<'PY'
import os, vertexai
from vertexai import agent_engines
vertexai.init(project=os.environ["PROJECT"], location=os.environ["LOCATION"])
agent_engines.get(os.environ["ENGINE"]).delete(force=True)
PY

gcloud scheduler jobs delete blogbrief-daily --project="${PROJECT}" --location="${LOCATION}"

# Keep the state bucket unless you mean to lose the run history
gcloud storage rm -r "gs://${STAGING_BUCKET}/**"
# gcloud storage buckets delete "gs://${STATE_BUCKET}"   # destroys all state
```

Evaluation resources from §8b persist and accumulate — each run leaves five
items, a set, and a run behind. List and delete them:

```bash
uv run python - <<'PY'
import os, vertexai
client = vertexai.Client(project=os.environ["PROJECT"], location=os.environ["LOCATION"])
# Inspect before deleting: the SDK surface for listing/deleting eval resources
# has NOT been exercised, so confirm the method names against
# .venv/lib/python3.12/site-packages/vertexai/_genai/evals.py first.
print([m for m in dir(client.evals) if "list" in m or "delete" in m])
PY
```

Their GCS side is ordinary objects:

```bash
gcloud storage rm -r "gs://${STATE_BUCKET}/prod/evals/**"   # eval requests + results only
```

Check for orphaned engines from earlier deploys:

```bash
uv run python - <<'PY'
import os, vertexai
from vertexai import agent_engines
vertexai.init(project=os.environ["PROJECT"], location=os.environ["LOCATION"])
for engine in agent_engines.list():
    print(engine.resource_name, engine.display_name)
PY
```

---

## Open questions this runbook has not answered

These are the things the first real deploy is *for*. Amend `LEARNINGS.md`'s M7
entry with the answers.

1. **Does a multi-minute invocation survive?** M0 only proved a ~6s one streams
   cleanly (plan §8). A full run fetches and summarizes for minutes.
2. **Does the whole agent tree cloudpickle?** `agent_engines.create` serializes
   the `AdkApp`, and the pipeline's stages hold an `IngestionDependencies`
   carrying a SQLAlchemy `sessionmaker`. Nothing local can prove this; a
   failure here appears at deploy time, not at runtime, and the fallback is to
   make the session factory lazy (a callable that builds the engine on first
   use) so no engine object is ever serialized.
3. **Is `/tmp` big enough?** `BLOGBRIEF_DATA_DIR` holds both databases plus every
   fetched article body. Set it elsewhere if the container offers more.
4. **Idle cost.** Plan §8 wants a Billing check after the first scheduled week.
