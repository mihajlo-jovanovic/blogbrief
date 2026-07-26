# LEARNINGS

One entry per milestone (IMPLEMENTATION_PLAN §2 "Learning capture"). Newest first.

## M3 — Candidate ingestion (2026-07-25, COMPLETE)

Built the ingestion service layer (`src/blogbrief/ingestion/`) and the first two ADK stages
(`src/blogbrief/sub_agents/`): `BlogWatcherScanAgent` (spec 11.3) and `CandidateDiscoveryAgent`
(spec 11.4–11.5), plus the minimal `runs` lifecycle both need. Suite went 139 → 213 tests.

### BlogWatcher's real timestamp formats (measured, not guessed)

M2 deliberately left `published_date`/`discovered_date` as raw strings. Rather than guess, the
pinned binary was pointed at a **localhost** feed fixture (`python -m http.server` + a two-item
RSS file) and its database inspected — no internet involved. Result:

| Column | Example | Shape |
|---|---|---|
| `published_date` | `2026-07-20T09:30:00Z` | RFC 3339, UTC, from the feed |
| `discovered_date` | `2026-07-25T21:01:15.348016-04:00` | RFC 3339, **machine-local offset**, microseconds |
| `last_scanned` | `2026-07-25T21:01:15.348418-04:00` | same |

So both columns are timezone-aware and `datetime.fromisoformat` handles them directly. Two
things worth remembering:

- The binary embeds `mmcdole/gofeed`'s date parser (a ~90-format list is visible in `strings`),
  so feed-side date weirdness is normalized *before* it reaches SQLite. BlogBrief never sees
  raw feed dates.
- The driver is `modernc.org/sqlite` v1.38.2 (pure Go, `CGO_ENABLED=0`). Its default write
  format for a bound `time.Time` is **`time.Time.String()`** —
  `2026-07-25 21:01:15.34 -0400 EDT m=+0.0042`, monotonic suffix and all — unless the DSN sets
  `_time_format=sqlite`. v0.0.3 formats its own strings so we get clean RFC 3339, but a future
  build binding a `time.Time` directly would silently switch formats. The parser therefore also
  accepts that shape, SQLite's `CURRENT_TIMESTAMP` (`2026-07-25 21:01:15`, naive), bare dates,
  RFC 2822, and epoch ints. Unparseable → `None` + warning, plus a plausibility window
  ([1990, 2200)) so a mis-parsed epoch can't poison the backfill comparison.

### `fileConfig` in `alembic/env.py` was silently killing application logging

`logging.config.fileConfig` defaults to `disable_existing_loggers=True`. Since
`db.migrations.upgrade_to_head` runs Alembic **in-process** (spec 11.1 step 6), every
`blogbrief.*` logger created before it — i.e. all of them, they are module-level — was being
disabled for the rest of the process. Nothing caught it until an M3 test asserted on a warning
and only failed when a migration-using test ran first. Fixed with
`fileConfig(..., disable_existing_loggers=False)` and pinned by
`tests/unit/test_db_migrations.py`. Lesson: in-process Alembic is not side-effect-free.

### ADK 2.5.0 notes (re-verified against the installed package)

- `BaseAgent` is a pydantic model with `extra='forbid'`, so injected collaborators cannot be
  assigned as plain attributes. `PrivateAttr()` + assignment after `super().__init__()` works
  cleanly and keeps the declared field set (and ADK's own serialization of the agent) untouched.
  `arbitrary_types_allowed=True` is already set on `BaseAgent.model_config`, but declaring a
  field typed as a `Protocol` is still a bad idea — the private-attribute route sidesteps it.
- `InMemoryRunner` + `create_session(..., state={...})` is enough to drive a stage end-to-end;
  **initial session state is visible to the first sub-agent**, which is how `run_id` gets in.
- Exceptions raised inside `_run_async_impl` propagate out of `Runner.run_async` unchanged —
  no wrapping — so a run-level failure (spec 11.3) can be both recorded and re-raised.
- Blocking work (`subprocess`, SQLAlchemy) goes through `asyncio.to_thread`; the stages are
  otherwise fully synchronous.
- `SequentialAgent` still only emits a `DeprecationWarning` (plan §3); the tests compose the two
  stages with it, the real `root_agent` remains M6.

### Judgement calls the spec leaves open

1. **A re-upsert never regresses an article's state**, and `--force` does not change that
   (`ingestion/persistence.py`). Spec 11.5 says "upsert keyed by canonical URL" without saying
   what happens to a row that has already moved past `discovered`. Rewriting `status` would
   discard fetched/summarized work, so an existing row keeps `status`, `first_seen_run_id`,
   `discovered_at`, and every content column; only descriptive fields (title, publication date,
   BlogWatcher row id, owning source) are refreshed, and a *lost* publication date never erases
   a stored one. `--force`'s only documented meaning (spec 11.4) is to keep already-known
   articles as candidates; reprocessing then follows from the ID list carried in session state,
   so nothing needs a status reset.
2. **"Discovered during the current run"** (spec 11.4) is implemented as
   `discovered_date >= scan_started_at`, with the scan stage publishing
   `state["scan_started_at"]`. A direct caller that passes `scan_started_at=None` gets the
   permissive reading (every undated article counts).
3. **The `enabled` check applies to later runs only**, exactly as spec 11.4 words it — the
   first-run criteria list omits it. In practice reconciliation (spec 8.4) removes disabled
   sources from BlogWatcher anyway, so the case only arises from stale rows.
4. **`--since` restricts both first and later runs.** The spec states the rule under "Later
   runs" but phrases it as a property of the flag; applying it to a first run only ever narrows
   a backfill, which is what the flag is for.
5. **Scan process timeout is derived**, since spec 7.2 has no field for it:
   `request_timeout_seconds × ceil(enabled_sources / blogwatcher_workers) × 2`.
6. **`runs.config_hash`** hashes the *whole* effective config (`ingestion/runs.effective_config_hash`),
   unlike `sync.source_config_hash` which covers one source's ingestion fields. Editorial weight
   changes therefore show up in the run record.
7. **Candidate ordering is newest-first** (publication date, else discovery date; BlogWatcher id
   as tie-break) so two runs over identical data produce identical ID lists.

### Deferred

- `runs` finalization on the success path, the process lock, and the rest of spec 11.1 belong to
  M6's `blogbrief run`; M3's stages only ever finalize a run as **failed**.
- The multi-minute Agent Engine invocation test (plan §8) still hasn't been run — M3's stages are
  fast against fakes, and the real long pole is M4's fetching.

## M0 — ADK/GCP spike (2026-07-25, COMPLETE — all four frictions GO)

Final engine ran in us-central1 (us-east5 is physically closest to the owner but Agent Engine
only supports us-central1 / us-east4 / us-west1 in the US). Verdicts against plan §4:

| Friction | Verdict | Evidence |
|---|---|---|
| (1) BlogWatcher subprocess | **GO** | Bundled linux/amd64 binary at `/code/spike_agent/bin/` ran in 21–174ms; exec-bit restore worked; `add` persisted to SQLite (`blog_present_after_add: true`). Python fallback not needed. |
| (2) GCS-synced SQLite | **GO** | Upload 149–164ms / download ~50ms for 20KB, SHA-256 match both runs. |
| (3) Runtime env / duration | **GO (lower bound)** | 8 vCPU / 4GB / writable `/tmp`; trivial invocation ~6s end-to-end streamed without truncation. Multi-minute behavior still unproven — deliberate long-run test deferred to M3+. |
| (4) LLM stage | **GO** | Final config: `gemini-2.5-pro` via bare model string + `GOOGLE_GENAI_USE_VERTEXAI=true`, ADC auth, **no key, no extra IAM grant needed** (the `-re` service agent called Gemini out of the box). Structured output (`output_schema` + `output_key`) validated: 1899 in / 49 out / 425 thinking tokens, `probes_all_ok: true` written to session state. The earlier OpenAI/LiteLLM path also validated egress + SecretRef before being retired. |

### Model availability learnings

- **Gemini 3.x is not visible to this project** (`gemini-3.1-pro`, `gemini-3-pro` → 404 in both
  us-central1 and global endpoints, tested 2026-07-25) while `gemini-2.5-pro` works in both.
  Likely staged rollout / Model Garden terms acceptance. Model is env-var-switchable
  (`BLOGBRIEF_SPIKE_MODEL`); revisit before M7.
- **Consumer subscriptions never fund server-side model calls.** Neither the owner's Codex
  (ChatGPT) subscription nor Gemini Pro subscription applies to API/Vertex usage — both cover
  consumer surfaces only. Codex subscription OAuth for headless servers is explicitly
  unsupported (API keys are OpenAI's documented path for automation). Hence the hybrid decision:
  Gemini-on-Vertex (per-token, ~$0.50–1.00/day at BlogBrief volume) deployed; Codex local-only.

### Client/streaming learnings

- **`AgentEngine.stream_query` is broken with this SDK pairing**: the runtime streams
  newline-delimited JSON objects; `google-api-core`'s REST-streaming parser demands a JSON
  array → `ValueError: Can only parse array of JSON objects, instead got {` even on successful
  runs. Fix: call `:streamQuery` REST directly and parse NDJSON (now in `query.py`); the same
  opaque client error also masks real server-side failures — always check Cloud Logging.

### Deploy & ops learnings (three failed deploys, each instructive)

1. **Secrets need TWO service agents granted `secretmanager.secretAccessor`.**
   `agent_engines.create(..., env_vars={"KEY": SecretRef(...)})` validates secret access at
   deploy time using the **primary** Vertex AI service agent
   (`service-<num>@gcp-sa-aiplatform.iam.gserviceaccount.com`), while the **runtime** identity is
   the Reasoning Engine service agent (`service-<num>@gcp-sa-aiplatform-re.iam...`). Granting only
   the `-re` agent fails the deploy.
2. **The secret-access error message lies about the cause.** "Grant the runtime service account
   the roles/secretmanager.secretAccessor role" is also what you get when the secret simply has
   **no enabled version** (ours had only a destroyed v1 after an empty-env-var `printf` mishap).
   Check `gcloud secrets versions list` before touching IAM.
3. **Service agents never appear in `gcloud iam service-accounts list`** (they live in a
   Google-managed tenant project). `gcloud beta services identity create
   --service=aiplatform.googleapis.com` provisions them (the `-re` agent accepted IAM bindings
   immediately after, before any engine existed).
4. **`extra_packages` paths become tar arcnames literally.** Absolute paths extract to
   `/code/Users/...` in the container → `ModuleNotFoundError` on unpickle. Pass paths relative to
   the deploy script's cwd, and the top-level entry must equal the importable package name
   (`os.chdir(pkg_parent); extra_packages=["spike_agent"]`). Extraction root `/code` is on
   `sys.path`. Staging data files (the blogwatcher binary) *inside* the package dir means one
   entry ships everything.
5. **Server-side agent exceptions surface client-side as an opaque
   `ValueError: Can only parse array of JSON objects`** from `stream_query` — the stream returns
   an error object the REST parser can't handle. The real traceback is only in Cloud Logging
   (`gcloud logging read 'resource.labels.reasoning_engine_id="<id>"'`).
6. **`SecretRef` env vars resolve at container start, not per-request** — rotating a secret
   version doesn't reach a running container until restart.
7. Deploy takes ~5–10 min; failed creates can leave dead engines behind — sweep at teardown
   (three dead engines were left pending cleanup).

### Friction verdicts (plan §4)

### Cost note

All M0 deploys + queries cost well under $0.25 total; Agent Engine bills on vCPU/GiB-hours of
actual use, Gemini per token (~$0.003 per spike query). Estimated production run rate
$0.40–0.75/day on gemini-2.5-pro, halvable by moving classification to Flash.
