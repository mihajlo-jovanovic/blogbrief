# LEARNINGS

One entry per milestone (IMPLEMENTATION_PLAN §2 "Learning capture"). Newest first.

## M4 — Content pipeline (2026-07-26, COMPLETE)

Built the content-acquisition layer (`src/blogbrief/content/`: `urlguard`, `fetcher`, `feeds`,
`completeness`, `extractor`, `acquisition`) and the third ADK stage,
`FetchExtractAgent` (spec 11.6–11.10). Suite went 213 → 420 tests.

The layering mirrors M3's: five pure modules (no database, no clock, no network beyond an
injected transport), one database-aware orchestrator (`acquisition.acquire_content`), and a thin
stage agent over it. No new dependencies — `httpx`, `trafilatura`, `feedparser`, and
`beautifulsoup4` were all already direct entries in `pyproject.toml` (checked `uv tree` first per
spec §5.3).

### The SSRF guard has to own redirect following

`httpx`'s `follow_redirects=True` resolves the chain *inside the transport*, where no application
code sees the intermediate URLs. A public-looking blog URL that 302s to
`http://169.254.169.254/latest/meta-data/` would then be fetched with the guard none the wiser —
and that endpoint is the actual prize in an SSRF attack. So `ArticleFetcher` runs with
`follow_redirects=False` and walks the chain itself, calling `validate_url` on **every hop**
(`content/fetcher.py::_fetch_once`). `httpx.URL.join(location)` resolves relative `Location`
headers; `response.request.url` is the reliable base inside a `stream()` context.

Name resolution is a `Resolver` protocol (`content/urlguard.py`) rather than a direct
`socket.getaddrinfo` call, which is what lets the whole guard — including "hostname resolves to
127.0.0.1" and "one of three A records is private" — be tested with a dictionary. The entire test
suite was re-run with `socket.getaddrinfo`, `socket.create_connection`, and `socket.socket.connect`
monkeypatched to raise: **420/420 still pass**, so nothing in the repo performs DNS or opens a
connection.

Two address-classification traps found while writing the tests:

- **RFC 5737's TEST-NET ranges are `is_private` in Python.** `192.0.2.0/24`, `198.51.100.0/24`,
  and `203.0.113.0/24` — the documentation-reserved addresses one instinctively reaches for in a
  test — are all inside `ipaddress`'s private set, so the guard correctly rejects them and the
  first draft of the tests failed. The fixtures now use a genuinely routable literal (nothing ever
  connects to it).
- **IPv6 can smuggle IPv4.** `::ffff:127.0.0.1` (v4-mapped) and `2002:7f00:1::` (6to4) both route
  to loopback but pass a naive `IPv6Address.is_loopback` check. `_unwrap` handles both via
  `ipv4_mapped` / `sixtofour` before classifying.

### Trafilatura 2.1.0 notes

- `output_format="markdown"` needs `include_formatting=True` to actually emit `#` headings and
  blank-line paragraph separation. Without it the Markdown and plain-text outputs are identical.
- **Short documents come out with no separators at all.** A ~2-paragraph page extracts as
  `"Real TitleFirst paragraph…"` — title and body concatenated, no newline. Long enough documents
  are fine. Not worth working around (such pages fail the 100-word floor anyway), but it means
  extraction fixtures must be realistically sized or they test the wrong code path.
- It returns `None` for pages it declines *and* raises on some malformed input, so both are caught
  and treated as "no content" — a third-party parser must not fail a run (spec 15.2).
- The fixture page (`tests/fixtures/content/fallback.html`) that was meant to force the Beautiful
  Soup path is extracted happily by Trafilatura. The fallback is therefore tested by monkeypatching
  `trafilatura.extract` to return `None` / raise, which is the honest way to test "if Trafilatura
  fails".

### feedparser 6.0.12 notes

- **`content:encoded` is mirrored into `entry.summary`** when the item has no `<description>`. Read
  naively, every full-content RSS item appears to have an excerpt identical to its body. `feeds.py`
  drops the excerpt when it duplicates the content.
- **`bozo` is not a failure signal.** It is set for any markup feedparser had to repair, including
  a stray `&` in a description, and such feeds still yield perfectly good entries. It is treated as
  an error only when zero entries came out.
- Atom entries often have no `link` key at all, only `links[]` with `rel="alternate"`; both shapes
  are handled.

### Judgement calls the spec leaves open

1. **`processing.maximum_response_bytes` already exists** (spec 7.2), so no new constant was
   invented for the size cap. The cap is applied to **decoded** bytes while streaming, which is
   what actually reaches memory — a gzip bomb is stopped at the same limit as an uncompressed one.
   An advertised `Content-Length` over the cap is refused before the body is read.
2. **Redirect limit = 5** (`constants.MAX_REDIRECTS`). Spec 11.9 says "limited redirects" with no
   field; five covers http→https, apex→www, and a slug rename with room to spare.
3. **`allow_private_networks` waives private *and loopback*, never link-local.** Spec 11.9 lists
   loopback/link-local/private as three bullets and attaches the flag only to "private ranges", but
   the flag's whole purpose is local operation — against a `python -m http.server` fixture, i.e. a
   loopback address. Link-local stays refused under any flag: `169.254.169.254` is the cloud
   metadata endpoint and no blog is served from there.
4. **Error codes encode retryability**, so spec 15.3 is expressed once. `HttpStatusError.for_status`
   returns `TransientHttpStatusError` (`FETCH_HTTP_TRANSIENT`, `retryable=True`) for 429/500/502/
   503/504 and the plain class (`FETCH_HTTP_STATUS`) otherwise. The same `retryable` flag drives
   the in-fetch retry loop *and* spec 15.4's cross-run resumption, which reads it back off
   `articles.last_error_code` via `constants.RETRYABLE_ERROR_CODES`. **DNS failure is not
   retryable** — spec 15.3 does not list it, and a host that stopped resolving is usually a dead
   blog.
5. **`MAX_FETCH_ATTEMPTS = 5`.** Spec 15.4 says retryable failures "MAY resume" without bounding
   how often; without a ceiling a permanently timing-out URL is re-fetched every day forever.
6. **The 100-word floor is applied before the character cap.** Spec 11.10 lists both but not their
   order. `llm.maximum_article_characters` is a prompt-budget knob; lowering it to 500 must not
   start failing articles that extracted 3000 words perfectly well. The floor therefore measures
   what extraction *yielded*; the cap then trims what is stored.
7. **`content_hash` is of the stored (post-truncation, normalized) text**, so a stored hash always
   reproduces from the stored content. Normalization is NFC + `\n` endings + no trailing spaces +
   at most one blank line; leading indentation survives because it is meaningful in Markdown.
8. **Feed-complete articles get `extracted_content` filled from the feed body** (strategy `feed`),
   so M5 reads one column regardless of where the text came from. They keep `fetch_attempts = 0`,
   since no webpage was fetched.
9. **Feed bodies are stored as plain text, not HTML.** Everything downstream is an LLM prompt and
   spec 17 calls fetched text untrusted, so markup is stripped at the boundary.
10. **Spec 11.10's `<100 words unless complete feed content` exemption is structurally
    unreachable** in the current flow — a feed-complete article never reaches the extractor. It is
    implemented and unit-tested on `extract_article` anyway, as a safety net for a caller that
    disables the feed short circuit.
11. **Spec 11.6's "unless every candidate becomes unprocessable"** is implemented as: work was
    attempted and *nothing* reached `fetched` → `ContentPipelineError`, run marked failed. It is a
    constructor flag (`fail_when_all_unprocessable`) so a caller can opt out.
12. **Permanent redirects replace the canonical URL** (spec 10's SHOULD), but only when every hop
    was 301/308 and no other row already owns the destination — `articles.canonical_url` is unique
    and two candidates collapsing onto one URL must not abort a run.

### Interim input wiring (the M5 seam)

Plan §3 puts the preliminary-classification `LlmAgent` (spec 11.8) *between*
`CandidateDiscoveryAgent` and `FetchExtractAgent`. That agent is M5's, so nothing currently moves
an article out of `discovered`. The stage therefore:

- reads `state["to_classify_ids"]` (M3's output) and **unions** it with spec 15.4's carry-overs —
  `fetch_pending` rows and retryable `failed` rows — rather than intersecting. The ID list is
  "this run's new candidates", not a filter on unfinished work;
- defaults to `acquisition.INTERIM_ELIGIBLE_STATES`, which includes `discovered`.

**What M5 changes:** construct the agent with
`eligible_states=acquisition.CLASSIFIED_ELIGIBLE_STATES` (which drops `discovered`) and insert the
classify stage ahead of it. Nothing else in the stage moves — the eligible set is a constructor
argument precisely so this is a one-line change. There is an integration test pinning both
behaviours.

### Other decisions

- **`IngestionDependencies` was left untouched.** The HTTP/DNS seams live inside `ArticleFetcher`,
  and the agent takes `fetcher=` as a constructor argument (built from config per invocation and
  closed afterwards when not injected). Adding a fetcher field to the frozen deps dataclass would
  have given it a resource with a lifetime, which it has no way to manage.
- **Concurrency is a `ThreadPoolExecutor` bounded by `processing.fetch_concurrency`**, used for
  feed fetches and for article fetches. Extraction and every database write happen serially on the
  calling thread, so one `Session` is only ever touched by one thread. `_Pending` snapshots
  `fetch_url`/`source_id` off the ORM row before fan-out so a worker thread cannot trigger a lazy
  load.
- Writing to a stage-level `redact_secrets` was unnecessary — M1's helper already matches
  `token=`/`api_key=`-shaped query parameters, which is exactly spec 16.3's "query parameter values
  SHOULD be redacted when they appear token-like". It is applied to every logged URL and to
  `articles.last_error_message` before storage.

### Deferred

- Article summarization and the `llm_calls` telemetry rows are M5; this stage stops at `fetched`.
- The multi-minute Agent Engine invocation test (plan §8) is **still** unrun. M4 was supposed to be
  the long pole, but against `MockTransport` the whole stage completes in milliseconds; it needs a
  deliberate slow-stage deploy, not a real fetch.
- Connection pinning to the validated IP (closing the guard's TOCTOU window between resolution and
  connect) is out of MVP scope and noted in `urlguard`'s module docstring.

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
