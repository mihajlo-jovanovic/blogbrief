# M0 Spike Runbook

Everything in this file is **run by you** (the human). The M0 agent that
built this spike is under a hard constraint never to run `gcloud`, `gsutil`,
`bq`, or any script that creates/modifies/deletes GCP resources, including
`deploy.py` itself.

Project: `your-project-id` (substitute your own) · Region: `us-central1`.
Run every command from the repo root unless noted otherwise.

---

## 0. One-time env vars for this shell

```bash
export PROJECT=your-project-id
export LOCATION=us-central1
export STAGING_BUCKET=blogbrief-m0-staging     # choose your own bucket name if this collides
export STATE_BUCKET=blogbrief-m0-state         # choose your own bucket name if this collides
```

## 1. Create the GCS buckets (staging + state)

```bash
gcloud storage buckets create "gs://${STAGING_BUCKET}" --project="${PROJECT}" --location="${LOCATION}"
gcloud storage buckets create "gs://${STATE_BUCKET}" --project="${PROJECT}" --location="${LOCATION}"
```
One-line explanation: `staging` is where `agent_engines.create` uploads the
build tarball; `state` is what the `gcs_roundtrip` probe uploads/downloads
against (`BLOGBRIEF_STATE_BUCKET`).

## 2. Create the OpenAI API key secret (never via shell history)

```bash
printf '%s' "$OPENAI_API_KEY" | gcloud secrets create openai-api-key \
  --project="${PROJECT}" \
  --replication-policy="automatic" \
  --data-file=-
```
One-line explanation: pipes the key from an env var you've already exported
in this shell (or paste it into a subshell) straight into Secret Manager via
stdin (`--data-file=-`), so the key value itself never appears as a literal
argument or lands in `.bash_history`. If the secret already exists, use
`gcloud secrets versions add openai-api-key --data-file=-` instead.

## 3. Find the Agent Engine (Reasoning Engine) service agent

```bash
export PROJECT_NUMBER=$(gcloud projects describe "${PROJECT}" --format='value(projectNumber)')
echo "service-${PROJECT_NUMBER}@gcp-sa-aiplatform-re.iam.gserviceaccount.com"
```
One-line explanation: Agent Engine deployments run as a Google-managed
per-project service agent; this derives its email from the project number.

**Uncertainty flag:** the `gcp-sa-aiplatform-re` service-agent naming
pattern is what current Vertex AI Agent Engine documentation describes, but
it was not verified against this project (verifying would require running
`gcloud` against the live project, which this task's agent could not do).
Confirm the exact email — e.g. via **IAM & Admin → check the "Google-managed
service accounts" list after your first `agent_engines.create()` call, or
via `gcloud iam service-accounts list --project="${PROJECT}" --filter="email~aiplatform-re"`**
— before trusting the grants below.

## 4. Grant the service agent access to the secret and the state bucket

```bash
export AE_SA="service-${PROJECT_NUMBER}@gcp-sa-aiplatform-re.iam.gserviceaccount.com"

gcloud secrets add-iam-policy-binding openai-api-key \
  --project="${PROJECT}" \
  --member="serviceAccount:${AE_SA}" \
  --role="roles/secretmanager.secretAccessor"

gcloud storage buckets add-iam-policy-binding "gs://${STATE_BUCKET}" \
  --member="serviceAccount:${AE_SA}" \
  --role="roles/storage.objectAdmin"
```
One-line explanation: the deployed agent reads `OPENAI_API_KEY` from Secret
Manager at container start (via the `SecretRef` env var mechanism — see §
"Secret mechanism" below) and needs `objectAdmin` on the state bucket to
upload/download the probe's roundtrip object.

## 5. Deploy the spike

```bash
export BLOGBRIEF_GCP_PROJECT="${PROJECT}"
export BLOGBRIEF_GCP_LOCATION="${LOCATION}"
export BLOGBRIEF_STAGING_BUCKET="${STAGING_BUCKET}"
export BLOGBRIEF_STATE_BUCKET="${STATE_BUCKET}"
uv run python deployment/m0_spike/deploy.py
```
One-line explanation: stages the linux/amd64 BlogWatcher binary into the
`spike_agent` package, then calls `vertexai.agent_engines.create(...)` with
tracing enabled; prints the created engine's resource name
(`projects/.../locations/.../reasoningEngines/...`) — copy it for the next
step.

## 6. Query it

```bash
uv run python deployment/m0_spike/query.py projects/<num>/locations/us-central1/reasoningEngines/<id>
```
One-line explanation: creates a session, sends "run probes", streams events
as they arrive with per-event wall-clock timestamps, and prints the final
probe JSON and `llm_check` structured output.

## 7. Find the trace spans

Console → **Trace → Trace Explorer**, filter by
`resource.labels.reasoning_engine_id = "<id>"` (or just browse by recent
timestamp), project `your-project-id`. Expect one trace per
invocation with child spans for the `SequentialAgent`, `probe_agent`, and
`llm_check_agent` stages (`AdkApp(enable_tracing=True)`).

## 8. Tear down

```bash
uv run python -c "
import vertexai
from vertexai import agent_engines
vertexai.init(project='${PROJECT}', location='${LOCATION}')
agent_engines.get('projects/<num>/locations/us-central1/reasoningEngines/<id>').delete(force=True)
"
```
(Or delete via Console → Vertex AI → Agent Engine.) One-line explanation:
`force=True` also deletes any sessions created against it. Also delete the
two GCS buckets and the `openai-api-key` secret if you don't want them
lingering:

```bash
gcloud storage rm -r "gs://${STAGING_BUCKET}"
gcloud storage rm -r "gs://${STATE_BUCKET}"
gcloud secrets delete openai-api-key --project="${PROJECT}"
```

---

## Secret mechanism (verified, not a fallback)

`vertexai.agent_engines.create(..., env_vars={...})` accepts
`Dict[str, Union[str, google.cloud.aiplatform_v1.types.SecretRef]]`
(confirmed in the installed `google-cloud-aiplatform==1.162.0`:
`google/cloud/aiplatform_v1/types/env_var.py` defines
`SecretRef(secret: str, version: str)`). `deploy.py` passes
`OPENAI_API_KEY` as a `SecretRef(secret="openai-api-key", version="latest")`
— the deployed container resolves it from Secret Manager at start, the raw
key never appears in the deploy script, in `requirements`, or in the
Console's "environment variables" display as plaintext. No plain-env
fallback was needed; 1.162.0 has real Secret Manager support here.

---

## Expected results — probe -> friction mapping

| Probe | IMPLEMENTATION_PLAN §4 friction | Pass means | Fail means |
|---|---|---|---|
| `binary_exec` | (1) BlogWatcher subprocess — "highest unknown" | `blogs` runs, `add m0test ...` exits 0, second `blogs` lists `m0test` (`blog_present_after_add: true`); binary was found via the `spike_agent/bin/` staged copy (lookup order #2 in `agent.py::_locate_blogwatcher_binary`) | Binary missing/not executable (chmod restore failed), or `add` didn't persist — triggers the decided fallback: swap in the `feedparser`-based Python scanner behind the same adapter interface for M2+, drop the Go binary from the Engine bundle entirely |
| `gcs_roundtrip` | (2) Persistence: GCS-synced SQLite | `hashes_match: true`, both elapsed times reasonable (low hundreds of ms for a small file) | `skipped: unset` means `BLOGBRIEF_STATE_BUCKET` wasn't passed as an env var (check `deploy.py`'s `env_vars` and the IAM grant in step 4); any other failure (403, timeout) blocks `PullStateAgent`/`PushStateAgent` in M7 and needs the IAM/network issue root-caused first |
| `env_and_runtime` + overall invocation latency (`timing`) | (3) Duration/fan-out vs Agent Engine request-timeout | `timing.detail.total_wall_clock_ms` for this tiny spike is a lower bound only — the real signal is whether `query.py`'s per-event streamed wall-clock timestamps (step 6) show the connection surviving end-to-end without a mid-stream timeout; also confirms `/tmp` is writable and CPU/mem are as expected for the default instance size | A timeout or truncated stream here, even for a trivial probe agent, would be a strong signal that a multi-minute real pipeline run needs the resumable `PullState...PushState` seam from day one, not as a later optimization |
| `llm_check` (the `llm_agent` stage, not a "probe" dict entry but the second `SequentialAgent` step) | (4) OpenAI egress + Secret Manager key | `llm_check.probes_all_ok` reflects the probe results faithfully, `greeting`/`probe_summary` are non-empty text — proves egress to `api.openai.com` from the Agent Engine container, `OPENAI_API_KEY` resolved correctly from the `SecretRef`, and `LiteLlm` + `output_schema` structured output works end to end | Any LLM-stage error in the trace/logs (auth error -> secret grant issue; connection error -> egress/networking issue; schema validation error -> `output_schema` or prompt issue) |
| trace spans (step 7) | Observability, promoted goal (plan §5) | Spans for `SequentialAgent` / `probe_agent` / `llm_check_agent` appear in Cloud Trace shortly after the invocation | No spans -> `enable_tracing=True` isn't reaching Cloud Trace; check the `telemetry.googleapis.com` API is enabled (see the `_TELEMETRY_API_DISABLED_WARNING` check in the installed SDK) |

---

## Open questions

1. **Agent Engine service-agent email** (§3 above) — the
   `service-<PROJECT_NUMBER>@gcp-sa-aiplatform-re.iam.gserviceaccount.com`
   pattern is unverified against this project; confirm it before trusting
   the IAM grants in step 4, since a wrong principal there means the
   deployed agent silently can't read the secret or the bucket.
2. **`extra_packages` tar layout at runtime.** `deploy.py` stages the
   linux/amd64 binary *inside* `spike_agent/bin/` before bundling
   specifically so the probe doesn't depend on knowing how Agent Engine lays
   out the extracted tarball relative to the container's cwd. If the first
   deploy's `binary_exec` probe instead finds the binary via lookup order
   #3 (the `deployment/bin/...`-relative fallback) that tells us something
   about the actual extraction layout worth writing into `LEARNINGS.md`.
3. **Realistic-duration timeout behavior (friction 3).** This spike's own
   invocation is too fast to exercise Agent Engine's actual request/stream
   timeout ceiling. `query.py` reports wall-clock per event, which is a
   start, but a real answer needs a follow-up spike (or an M3+ milestone)
   that deliberately runs a multi-minute step (e.g. a sleep or a bulk fetch
   loop) inside a `BaseAgent` and observes whether the stream is cut off.
4. **`requirements` completeness.** `deploy.py`'s `REQUIREMENTS` list pins
   the packages `spike_agent` imports directly plus the
   `opentelemetry-resourcedetector-gcp` workaround from `pyproject.toml`. It
   does *not* enumerate every transitive dependency (e.g. `google-genai`,
   `google-cloud-aiplatform`'s own sub-extras) the way `uv.lock` does for
   local dev — Agent Engine's build resolves the rest via pip. If the build
   fails on a transitive conflict, capture the exact error in
   `LEARNINGS.md`; it may mean the requirements list needs to be more
   exhaustive (e.g. pip-compiled from `uv export`) rather than hand-picked.
5. **`opentelemetry-resourcedetector-gcp==1.12.0a0` pre-release pin.** Still
   the only workaround for the yanked `1.13.0`/broken dependency chain
   noted in `pyproject.toml`, as of when this was written. Re-check whether
   a stable release has landed before M7's production deploy — a
   pre-release pin isn't something to carry indefinitely.
6. **Secret version pinning.** `deploy.py` defaults to
   `BLOGBRIEF_OPENAI_SECRET_VERSION=latest`. Fine for a spike; for M7's
   scheduled daily run, decide whether to pin an explicit version number
   instead so a mid-day secret rotation can't change behavior under a
   running invocation.
