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

## 8. Alert when a run stops producing reports

Set this up before you stop watching the bucket every morning. Skipping it is
how the 2026-07-30 failure went a full day unnoticed.

### Why the artifact is the only signal

The Agent Engine endpoint returns **`200 OK` before the pipeline runs a line**.
Cloud Scheduler's job status therefore reports on the HTTP handshake and
nothing else: on 2026-07-30 the job dispatched on time, got its 200, recorded
the usual empty `status: {}` — and the run died 1.3 seconds later with
`MigrationError: database disk image is malformed`. Every dashboard said green.
No report was written.

That is the same lesson as the §7 scheduler note, one layer deeper: *a
component reporting success means that component did its part.* Scheduler
placed the call. It has no opinion on what happened after. The only fact that
implies the whole pipeline ran — pulled state, scanned, classified, summarized,
selected, rendered, pushed — is **a new object under `reports/`**. That is what
this alert watches, and it is deliberately the last artifact in the sequence
rather than a heartbeat somewhere in the middle.

### 8a. Enable Cloud Storage Data Access audit logs

Object creations are Data Access log entries, which are **off by default** and
billed. Nothing downstream works without them.

```bash
gcloud projects get-iam-policy "${PROJECT}" --format=json > /tmp/blogbrief-iam.json
```

Merge an `auditConfigs` block into that file (there may already be one — add
the service, do not replace the list):

```json
{
  "auditConfigs": [
    {
      "service": "storage.googleapis.com",
      "auditLogConfigs": [{ "logType": "DATA_WRITE" }]
    }
  ]
}
```

```bash
gcloud projects set-iam-policy "${PROJECT}" /tmp/blogbrief-iam.json
```

`DATA_WRITE` only. `DATA_READ` on a bucket the pipeline downloads two databases
from every day is volume you would be paying to ignore.

### 8b. A log-based metric counting report writes

```bash
gcloud logging metrics create blogbrief_report_written \
  --project="${PROJECT}" \
  --description="One count per object written under the BlogBrief reports/ prefix." \
  --log-filter='resource.type="gcs_bucket"
    resource.labels.bucket_name="'"${STATE_BUCKET}"'"
    protoPayload.methodName="storage.objects.create"
    protoPayload.resourceName:"/objects/'"${BLOGBRIEF_STATE_PREFIX:+${BLOGBRIEF_STATE_PREFIX}/}"'reports/"'
```

Notes on the parts that are not obvious:

- **`protoPayload.resourceName:` (colon, not `=`).** Colon is "has substring".
  The full value is
  `projects/_/buckets/<bucket>/objects/prod/reports/2026-07-30.md`, so an
  equality match would need the filename, which changes daily. The leading
  `/objects/` anchors the substring to the object path and keeps it from
  matching a bucket that merely happens to be named `…reports…`.
- **The prefix is interpolated, including its trailing slash**, so the same
  command works whether or not `BLOGBRIEF_STATE_PREFIX` is set. Without the
  prefix in the filter, a stray object anywhere in the bucket would look like a
  successful run.
- **`storage.objects.create`, not `…update`.** `PushStateAgent` writes each
  report once, to a new name; the two databases are overwritten and must not
  count — they are pushed even by a run that produced nothing to report.

### 8c. A notification channel

```bash
export ALERT_EMAIL=you@example.com

export CHANNEL=$(gcloud alpha monitoring channels create \
  --project="${PROJECT}" \
  --display-name="BlogBrief alerts" \
  --type=email \
  --channel-labels="email_address=${ALERT_EMAIL}" \
  --format='value(name)')

echo "[${CHANNEL}]"   # [projects/<PROJECT>/notificationChannels/<CHANNEL_ID>]
```

**Check that in brackets, on one line.** `$(…)` captures everything gcloud
writes to stdout, and gcloud rebuilds its own Python virtualenv on stdout the
first time a component needs it — which on 2026-08-01 put sixteen lines of
`pip` output in front of the channel name and broke §8d. It is a one-time
bootstrap, so re-running the command usually returns the name alone. Either
way, do not paste a `${CHANNEL}` you have not looked at.

Listing is the more reliable source, since `create` was also observed ignoring
`--format`. Use it to recover the name, or to pick an existing channel:

```bash
gcloud alpha monitoring channels list --project="${PROJECT}" \
  --format='table(name,type,displayName,labels.email_address,verificationStatus)'

# then set it literally -- nothing to capture, nothing to go wrong
export CHANNEL=projects/<PROJECT>/notificationChannels/<CHANNEL_ID>
```

A blank `verificationStatus` means the channel has not been confirmed and may
not deliver. Rather than chasing it, let §8d's expected first alert be the test:
it fires within a couple of hours of policy creation, and its arrival proves the
channel end to end. Silence is the signal to go verify.

### 8d. The alert policy

The policy is committed at `deployment/alert_policy_report_freshness.json` — it
is the actual definition, not an illustration, and a unit test pins its 26-hour
window and this file together. Its only placeholder is the notification
channel, which cannot be known before §8c:

```bash
jq --arg ch "${CHANNEL}" '.notificationChannels = [$ch]' \
  deployment/alert_policy_report_freshness.json > /tmp/blogbrief-alert-policy.json

jq '.notificationChannels' /tmp/blogbrief-alert-policy.json   # one element, the channel

gcloud alpha monitoring policies create \
  --project="${PROJECT}" \
  --policy-from-file=/tmp/blogbrief-alert-policy.json
```

`jq`, not `sed`. The obvious `sed "s|…PROJECT_ID…|${CHANNEL}|"` fails on macOS
with `unescaped newline inside substitute pattern` the moment `${CHANNEL}` holds
anything multi-line — which §8c's `$(…)` capture readily produces (see the
warning there). `jq` sets the field structurally, so a malformed variable
produces visibly wrong JSON rather than a broken `sed` expression, and the
`--arg` form cannot be broken by quoting at all.

Notes on the fields that are not obvious:

- **26 hours is `alignmentPeriod: 86400s` plus `duration: 7200s`, not one
  93600s window.** Alerting conditions cap the alignment period at 24 hours, so
  the condition asks "were there zero report writes in the last 24 hours?" and
  then requires that to hold for 2 more hours before firing. The 2 hours are
  also the grace a slow run needs: the job fires at 10:00 UTC and a cold-cache
  bootstrap run is the one workload whose duration nobody has measured.
- **`evaluationMissingData: EVALUATION_MISSING_DATA_ACTIVE` is the whole
  policy.** A log-based counter metric writes no points when nothing matches,
  so the failure this alert exists to catch is precisely the case where the
  time series *stops existing*. The default behaviour for missing data is to
  leave the condition unevaluated — which would make the policy silent for
  exactly as long as BlogBrief was, and for the same reason. It also means the
  policy fires once shortly after you create it, before the metric has ever
  seen a report; that first alert is correct and you should let it close on its
  own after the next successful run.
- **`autoClose: 604800s`.** An incident closes a week after the condition
  clears rather than the 30-minute default, so a still-broken pipeline does not
  quietly stop paging while you are looking at something else.
- **`comparison: COMPARISON_LT` against `thresholdValue: 1`**, rather than
  `EQ 0`: with `ALIGN_SUM` over a delta metric the aligned value is a count,
  and "fewer than one" survives an aligner change that "exactly zero" would
  not.

Confirm it exists and is enabled:

```bash
gcloud alpha monitoring policies list --project="${PROJECT}" \
  --format='table(displayName,enabled,conditions[0].conditionThreshold.duration)'
```

Test it end to end by deleting nothing and waiting, or force it by pointing the
metric at a prefix nothing writes to — do **not** test it by deleting a report
object, since deletion is not what the metric counts and you would learn
nothing while losing a day's briefing.

## 9. Run the classification eval set (optional, makes live model calls)

The same five golden cases can be run two ways. They read the same
`blogbrief.evaluation.golden_cases` module, so neither path can drift from the
production prompt without the other noticing. **§9a is the honest measurement;
§9b is the one you can see in the Console.**

### 9a. Locally, with `adk eval`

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

### 9b. On GCP, with the managed Gen AI Evaluation Service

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
The real metric, `relevance_bucket_match`, cannot run server-side; §9a remains
the measurement. `deployment/run_eval.py`'s module docstring covers this in
full, including the `Metric.remote_custom_function` route for porting it
properly.

## 10. Teardown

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

Evaluation resources from §9b persist and accumulate — each run leaves five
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
   fetched article body. Set it elsewhere if the container offers more. *Still
   open — but it was the wrong question about `/tmp`.* The risk this list
   anticipated was capacity. What actually took production down on
   **2026-07-30** was **persistence**: Agent Engine reuses warm containers, so
   `/tmp/blogbrief/` is not empty at the start of a run. `PullStateAgent`
   overwrote `blogbrief.db` and left the previous run's `blogbrief.db-wal` and
   `-shm` beside it; SQLite checks the shared-memory index against the database
   header when it opens, and alembic's first `PRAGMA table_info` on that
   mismatch raised `database disk image is malformed`. The run died 1.3 seconds
   in, having returned HTTP 200. The databases in GCS were never corrupt
   (`PRAGMA integrity_check` said `ok` on both). Fixed by deleting the
   destination and both sidecars before every download, and again after every
   push — see `state_sync.py`'s module docstring and LEARNINGS' M7 entry.
   Treat `/tmp` as **shared mutable state between runs**, not as scratch space:
   anything a run leaves there, the next run inherits.
4. **Idle cost.** Plan §8 wants a Billing check after the first scheduled week.
5. **How long does the alert in §8 actually take to fire?** The 26-hour window
   is arithmetic, not a measurement — nobody has watched an incident open. The
   next unattended failure is what proves it, and the first (correct) alert
   right after setup only proves the channel works.
