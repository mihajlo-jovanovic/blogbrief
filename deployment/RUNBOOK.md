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
  --schedule="0 6 * * *" \
  --time-zone="Etc/UTC" \
  --uri="https://${LOCATION}-aiplatform.googleapis.com/v1/${ENGINE}:query" \
  --http-method=POST \
  --headers="Content-Type=application/json" \
  --message-body='{"class_method":"async_stream_query","input":{"user_id":"scheduler","message":"Produce today'"'"'s briefing."}}' \
  --oauth-service-account-email="${SCHEDULER_SA}" \
  --attempt-deadline=1800s \
  --max-retry-attempts=0
```

Notes on the flags that are not obvious:

- `--max-retry-attempts=0`. Exactly one run writes per day — that assumption
  is what makes GCS-synced SQLite safe (plan §4.2). A retry racing a run still
  in flight would have two containers pushing over each other.
- `--attempt-deadline=1800s` is Scheduler's ceiling on the HTTP call, not Agent
  Engine's on the invocation. A full run is minutes; plan §8 lists the actual
  multi-minute invocation limit as still-unverified, and this is where it will
  show up first.
- The report date comes from "today in UTC" inside the container, so the cron
  time zone and the report filename agree only if the schedule is UTC.

Trigger it once immediately rather than waiting for 06:00:

```bash
gcloud scheduler jobs run blogbrief-daily --project="${PROJECT}" --location="${LOCATION}"
gcloud scheduler jobs describe blogbrief-daily --project="${PROJECT}" --location="${LOCATION}"
```

## 8. Run the classification eval set (optional, makes live model calls)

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
