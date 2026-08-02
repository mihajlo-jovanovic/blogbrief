# LEARNINGS

One entry per milestone (IMPLEMENTATION_PLAN §2 "Learning capture"). Newest first.

## M7 — Deploy, harden, eval (2026-07-27/28, **COMPLETE — DEPLOYED AND SCHEDULED**)

> Deployed to Agent Engine 2026-07-28 (engine created, two verification runs, Cloud Scheduler
> firing daily at 10:00 UTC = 06:00 US Eastern). The deploy took three attempts, and the
> scheduler took two more after that; all four failures and what they generalize to are in
> "The deploy shakedown" and "The scheduler that reported success and did nothing" below.
> Still open after deploy: the idle-cost billing check (§8 of the plan) and the optional
> live eval-set run.
>
> **Correction (2026-07-28, later).** An earlier version of this entry claimed the scheduled
> path was "proven by a manual `jobs run`". It was not — that `jobs run` returned 400 and this
> entry recorded it as a pass. The claim is retracted, not softened; what proves the scheduled
> path is below.
>
> **Outage (2026-07-30).** The 10:00 UTC run crashed 1.3s in on a reused warm container and
> Scheduler recorded it as a success. Three fixes: clear the SQLite sidecars on pull, make the
> deployed run's own logs reach Cloud Logging at all, and alert on the report artifact rather
> than on anything's HTTP status. See "Third production incident", "The bug nobody could see",
> and "Alerting: HTTP 200 is not a health check" below.

### The deploy shakedown (2026-07-28): one lesson, applied twice

Both deploy failures were the same mistake wearing different clothes: **nothing you do at
packaging time reaches the container except what survives pickling.** The entrypoint module was
designed to do machine-specific resolution at container start — but the container never imports
the entrypoint; it *unpickles* an agent that was built on the laptop. Everything the entrypoint
resolved (binary path, exec-bit chmod) was therefore resolved on the wrong machine and frozen
into the bundle.

1. **`agent_engines.create` died in `clone()`'s `copy.deepcopy`** — before upload, before any
   cloud resource: `TypeError: cannot pickle 'module' object`, from the `sessionmaker` bound to
   an `Engine` inside every stage's `IngestionDependencies`. Exactly the flagged risk, one layer
   earlier than predicted (deepcopy, not cloudpickle). Fix: the written-down fallback,
   `LazySessionFactory` — the *path* travels, the engine is built in the process that uses it.
   Copies and pickles deliberately carry only the path. The CLI still passes its own engine and
   is untouched.
2. **The first successful create then failed at the scan stage in the container**: the pickled
   config held `/Users/mihajlo/.../blogwatcher-linux-amd64`. (The state paths survived only by
   luck — they resolve under `/tmp`, which exists everywhere.) Fix at the one resolution point
   that provably runs in the container: `BlogWatcherClient._resolve_binary` honors a
   `BLOGBRIEF_BW_BINARY` env override at first use and restores the tar-stripped exec bit
   itself; `deploy.py` ships that env var pointing into `/code` (the extraction root, read out
   of the failure's own traceback). A set-but-wrong override fails loudly rather than falling
   back to a laptop path.

Diagnosis-to-fix loop for both: reproduce locally (`copy.deepcopy` + `cloudpickle.dumps` of the
entrypoint's agent — now a regression test that walks the deploy's exact serialization
sequence), fix, 911-test suite green, redeploy. Delete the dead engine before re-creating, or it
idles at cost.

### What the two verification runs proved (2026-07-28, both PASS)

- **Run 1** (~91s, eleven stages): pulled the seeded DBs, exec'd the bundled binary (768
  articles scanned in 2.0s), 6 new candidates → 3 summarized, selected **12 articles from 69
  candidates filling 1400/1400 words** — the densified format's first full-size outing — and
  pushed both DBs + report, no stray `*.uploading` objects.
- **Run 2** (~50s): pulled the state run 1 pushed (`already_known` went 123 → 129, exactly the
  6 run 1 inserted), discovered nothing, made **zero classify/summarize calls** — the only
  model spend on a quiet day is one synthesis call (~$0.03) — and re-selected the identical 12
  articles for the same-day rebuild. Cross-run dedup through GCS, the same-day re-selection
  semantics, and the atomic push all held in production.
- Synthesis regrouped the same 12 articles differently across the two runs (4 sections vs 3 +
  one worth-noting): section composition is nondeterministic even at fixed selection. Content
  identical; worth knowing before diffing two same-day reports.
- Incremental runs are ~1–2 minutes end to end, nowhere near any invocation limit; plan §8's
  multi-minute question is answered for the steady state (a cold-cache bootstrap run in the
  cloud remains untested — seeding the state bucket from the laptop avoided it, which also
  carried the dedup history over).

Suite went **801 → 883 tests** (801 was `main` after M6), all offline, no new dependencies —
`google-cloud-storage` had been in `pyproject.toml` since M0 and was finally used. Three deployed-
only stages (`PullStateAgent`, `SyncSourcesAgent`, `PushStateAgent`), a timeout on the last
unbounded LLM call, a deployment package, and an ADK eval set.

### The scheduler that reported success and did nothing (2026-07-28)

The first scheduled fire, 10:00:03Z, produced no report. Cloud Scheduler's own logs had the
whole story: `AttemptFinished`, `httpRequest.status: 400`, `status: INVALID_ARGUMENT`, against
`.../reasoningEngines/<id>:query`. The job posted `class_method: "async_stream_query"` to the
`:query` endpoint. `AdkApp.register_operations()` says why that can never work:

```
'':             ['get_session', 'list_sessions', 'create_session', 'delete_session']
'stream':       ['stream_query']
'async_stream': ['async_stream_query', 'streaming_agent_run_with_events']
```

`:query` (`QueryReasoningEngine`) dispatches only the `''` mode — session CRUD, and **no query
method at all** on `AdkApp`. Both streaming methods route through `StreamQueryReasoningEngine`
(`_agent_engines.py`'s `_wrap_stream_query_operation` and `_wrap_async_stream_query_operation`
call the same client method), i.e. `:streamQuery`. The named method was real; the address was
wrong. Google rejected the request at its front door, so nothing of ours ran and nothing was
billed — the cheapest possible failure, and the least visible.

Two things made it survive to production, and neither was the wrong endpoint:

1. **The verification path was not the scheduled path.** §6 hand-verified with Python
   `engine.stream_query(...)` — `:streamQuery`, the working address — while §7 scheduled
   `:query`. Two runs passed, twice, and proved nothing about the thing that would actually run
   daily. *Verify the invocation route you are going to ship, not an equivalent-looking one.*
2. **`gcloud scheduler jobs run` exits 0 when the target returns 400.** It reports that the
   trigger was accepted. The 03:20:17Z force-run failed with the identical 400 as the scheduled
   fire seven hours later, and this file recorded it as a pass. *A component reporting success
   means that component did its part.* Cloud Scheduler correctly said "I placed the call"; it
   has no opinion on whether anyone answered. This is the M7 packaging lesson in a second
   costume — the honest check is the artifact (a report object with a fresh timestamp), never
   the exit code of whatever requested it.

Fixed by pointing the job at `:streamQuery` with `class_method: stream_query`, which also makes
the scheduled path and the §6 hand-tested path the same path. The constants now live in
`deploy.py` (`SCHEDULER_CLASS_METHOD`, `SCHEDULER_ENDPOINT`), which prints the full target URI
after a create, and three tests pin them: against `AdkApp.register_operations()`, against the
URI shape, and against the `--uri=`/`class_method` lines in `RUNBOOK.md` — the runbook being
where the drift actually lived, since a job defined only in prose has nothing to check it.

### The best decision: local mode is *absence*, not a runtime `if`

The obvious shape for `PullStateAgent` is "check whether GCS is configured, and return early if
not". I built it the other way: `build_root_agent` reads `deps.config.gcs.enabled` and, when it is
false, **never constructs the objects at all**. So the local pipeline is byte-for-byte M6's eight
stages, `google.cloud.storage` is never imported on a laptop, and no local run can be broken by a
bug in code it does not contain. `SyncSourcesAgent` is gated the same way, on a constructor flag
(`build_root_agent(sync_sources=False)`) rather than on configuration, because the question it
answers is not "where does state live" but "did something already reconcile before I started".

That gating is also what makes the assembly assertions worth writing:
`tests/unit/test_agent_assembly.py` checks the *stage name list* for four configurations, which is
a stronger and much cheaper statement than driving a `Runner` would have been.

### The storage seam, and why the fake records call order

`StorageClient` is a five-method protocol (`exists`/`download`/`upload`/`copy`/`delete`);
`GcsStorageClient` imports `google.cloud.storage` inside its constructor and is built lazily on
first use, so assembling the pipeline never looks for credentials. Same seam as
`build_root_agent(fetcher=...)`, and it makes the test fake twenty lines.

The part worth copying elsewhere: the fake records **every call in order**, not just the resulting
bytes. Plan §4.2's atomicity claim is entirely about *when* the final object name is written —
upload to `<name>.uploading`, server-side copy onto `<name>`, delete the temp — and a fake that
only exposed final state could not distinguish a safe upload from an unsafe one. The test that
matters asserts the literal three-call sequence, and its sibling asserts that a fake failing
mid-upload leaves the *previous* object's bytes intact.

Two smaller judgement calls inside push:

- **A failed temp-delete does not fail the run.** The object is already in place at that point; a
  stray `*.uploading` is tomorrow's overwrite. A failed upload or copy does raise.
- **WAL sidecars are checkpointed, best-effort.** SQLAlchemy leaves `blogbrief.db-wal` next to the
  database, so uploading only the `.db` would ship a file missing the day's committed writes. Each
  upload is preceded by `PRAGMA wal_checkpoint(TRUNCATE)` on a short-lived `sqlite3` connection.
  Best-effort because the alternative is failing a run that has already written its report — a
  database in journal mode, or one that is locked, returns `False` and the upload proceeds. There
  is a test that writes into a WAL, pushes, and reads the row back out of the uploaded bytes.

### "Does the local CLI sync twice?" — and the bigger thing that question uncovered

The stated worry was double reconciliation. It turned out to be the small half. Making
`SyncSourcesAgent` correct meant asking what *else* `cli.py` does that a deployed run has nobody to
do, and the answer was two more of spec 11.1's preconditions:

- **Migrations (step 6).** On a first deploy `PullStateAgent` finds no object, so there is no
  schema at all. The stage runs `upgrade_to_head` (idempotent) when `ensure_schema=True`.
- **The `runs` row (step 7).** Every stage resolves itself through `state["run_id"]`, which locally
  is seeded into the ADK session before the first event. Cloud Scheduler sends a bare query with no
  state, so without this the deployed pipeline would raise on its very first stage. The agent
  creates the row *only when session state has none* and publishes the id in its `state_delta`;
  a CLI-driven run still produces exactly one `runs` row, and there is a test for each direction.

I nearly shipped this milestone with a deployed pipeline that could not have run at all. The
double-sync question is what made me look.

Reconciliation itself moved out of `cli.py` into `ingestion/sources.py` (`build_sync_plan` /
`apply_sync_plan` / `reconcile_sources`), so the CLI and the stage perform the identical two writes
in spec 11.2's identical order rather than two implementations that agree today.

### The synthesis timeout: three routes, and the one that is not in the docs

The known gap from M6's incident entry: `llm.request_timeout_seconds` bounds classification and
summarization because those go through `StructuredLlmClient`, but synthesis is a real `LlmAgent` —
ADK makes the call and nothing of ours wraps the await. Checked against the installed packages
rather than from memory, and the memory would have been wrong:

1. **`Gemini(http_options=...)` does not exist in ADK 2.5.0.** `google/adk/models/google_llm.py`
   declares `model`, `client_kwargs`, `base_url`, `speech_config`, `use_interactions_api`, and
   `retry_options` — no `http_options`. The class docstring says so outright: "To set
   `google.genai.Client` options ADK doesn't expose as fields directly (location, project,
   credentials, http_options, etc.), subclass `Gemini` and override the `api_client` property."
2. **`Gemini(client_kwargs={"http_options": ...})` works and clobbers.** `Gemini.api_client` builds
   `HttpOptions(headers=self._tracking_headers(), retry_options=..., base_url=...)` and then does
   `kwargs.update(self.client_kwargs)` — passing `http_options` there replaces the whole object,
   dropping ADK's tracking headers and resolved base URL. It is also model-specific, so it would
   not apply to a `FakeLlm` and could not be asserted structurally in an offline test.
3. **`GenerateContentConfig.http_options` — used.** ADK copies the agent's
   `generate_content_config` onto the outgoing `LlmRequest` and then *adds to* whatever
   `http_options` it finds ("if not llm_request.config.http_options: ... = types.HttpOptions()",
   then sets `.headers` and `.api_version` on it), so our value survives and the tracking headers
   are still merged. `google-genai`'s `models.generate_content` passes `config.http_options` down
   as the per-request options, `patch_http_options` layers them over the client's, and the result
   becomes the httpx/aiohttp timeout. `LlmAgent.validate_generate_content_config` rejects only
   `tools`, `system_instruction`, and `response_schema`; `http_options` is fine.

**The fact worth remembering: `HttpOptions.timeout` is in milliseconds.** `google/genai/types.py`
says "Timeout for the request in milliseconds" and `get_timeout_in_seconds` divides by 1000, while
`llm.request_timeout_seconds` is seconds. A `120` passed straight through would have been a
0.12-second timeout — a change that "works" locally with a `FakeLlm` and fails every live call. The
conversion is why `_generate_config` is a documented function rather than one more constructor
argument.

### The eval set: built, but honest about what it evaluates

Plan §5 asked for 3–5 golden classification cases runnable with `adk eval`. Built — five cases in
`tests/eval/classify_agent/` — with two deviations that are the actual finding.

**It cannot drive `ClassifyPreviewsAgent`.** `adk eval` runs an agent through a `Runner` and scores
its final *response*. Our classify stage is a `BaseAgent` driver (it fans out over batches, which a
single `LlmAgent` cannot), its final response is the sentence "N article(s) classified", and the
scores themselves go to `article_scores` rows in SQLite. Its inputs are database rows addressed by
`state["to_classify_ids"]`, not user content. Evaluating the stage object would evaluate that
sentence. So the eval agent is a thin `LlmAgent` sending the *same request* — production system
instruction, production payload built by `prompts.classify.build_prompt`, production
`output_schema` — with the batching, telemetry, and persistence left out. An offline test asserts
the committed payloads still match what the production prompt builder produces, so the eval cannot
quietly drift into testing a prompt the pipeline no longer sends.

**None of ADK 2.5.0's built-in metrics fit.** `tool_trajectory_avg_score` scores 1.0
unconditionally for a stage that calls no tools — it would pass a model returning nonsense.
`response_match_score` is ROUGE-1 over text, and against JSON most of the overlapping tokens are
the schema's own key names, so a response with every score inverted still scores high: confidently
wrong is worse than useless. `final_response_match_v2` and the rubric metrics are LLM-as-judge,
which adds a second model call, a judge to calibrate, and nondeterminism, to decide whether 0.82
lies between 0.7 and 1.0. So there is a custom metric (`blogbrief.evaluation.metrics`, loaded by
ADK via `importlib.import_module` on a dotted path, which is why it lives in the shipped package):
it scores the fraction of previews whose relevance lands inside its golden band, and fails an
invocation outright when the returned `article_id`s differ from the input's — spec 11.8's output
contract, and the failure batching actually produces.

Expectations are **bands, not numbers**. A model that scores an obviously in-scope deep technical
post 0.82 and one that scores it 0.91 are both right. Encoding a point value would have produced an
eval that fails on model upgrades for no reason, which is how eval sets get deleted.

Running it needs a live model, so it is a human command like the deploy. The offline suite checks
that the eval set matches the generator, validates against ADK's own `EvalSet` model, and that the
metric scores in-band, out-of-band, renamed-id, and malformed responses correctly.

### Smaller things

1. **`gcs.bucket` is `str | None`, deliberately unlike `llm.*_model`.** Those three tolerate an
   unresolved `${VAR}` and fail later at the first provider call. A bucket cannot: an unresolved
   placeholder would silently mean "local mode", and a deployed run that quietly skips its state
   sync loses a day of dedup history without failing anything. So it is a hard configuration error,
   and `gcs.prefix` without `gcs.bucket` is too.
2. **`sub_agents/base.py` grew a free `stage_event` function.** The two state-sync stages are not
   `IngestionStageAgent`s — that base's `_activate_run` reads a `runs` row out of the application
   database, and `PullStateAgent` runs *before* that database has been downloaded — but they still
   emit the same kind of event. The method now delegates to the function.
3. **`import google.cloud.storage as x`, not `from google.cloud import storage`.** `google.cloud`
   is a namespace package and mypy rejects the attribute form on it. Both are equally lazy.
4. **Alembic has to be bundled.** `db.migrations.find_alembic_config` walks up from
   `blogbrief/db/` looking for a directory holding both `alembic.ini` and `alembic/`, so the
   staging tree puts them at its root — which becomes `/code` in the container. A test walks the
   staged tree the same way `find_alembic_config` does and asserts it terminates at the root, which
   is as close to proving it as anything local can get.
5. **`deploy.py`'s heavy imports live inside `main()`.** `import vertexai` is slow and needs
   nothing at import time, and moving it in is what lets `tests/unit/test_deployment.py` import the
   module and exercise `stage_package` and `engine_env_vars` directly.

### Second production incident: the all-unprocessable guard misfired (2026-07-27)

The first incremental run after the clean-DB bootstrap died with
`CONTENT_PIPELINE_ALL_UNPROCESSABLE` — while 62 summarized articles sat ready for selection.
Discovery had (correctly) admitted only 2 genuinely-new articles, both classified irrelevant, so
the only fetch work left was the retry queue: a comments page that extracts below the word floor
and a blog with a local TLS trust problem. Both failed again, `all_unprocessable` was literally
true, and spec 11.6's escalation killed the run before rank/select.

The guard conflated "every attempt failed" with "the pipeline is broken". The run's own log
contained the disproof: the HN feed fetch succeeded, and the comments page *was* fetched (it
failed at extraction). The narrowed predicate, `AcquisitionResult.looks_systemic`, escalates only
when nothing on the network worked at all — no feed fetched, no webpage body retrieved. A fetched
feed or a fetched-but-unextractable page is proof the network path is fine, which makes the
failures article-specific, and article-specific failures are charged to the articles (their
`fetch_attempts` ceiling retires them), never to the run. The lesson generalizes: an
abort-everything guard needs a *systemic* signal, not a vacuous universal quantifier — "all N
failed" is weak evidence when N is 2 and strong only when the failures share a cause the stage
can actually observe.

### Third production incident: the container that was not empty (2026-07-30)

The first unattended scheduled run to hit a *reused* container died 1.3 seconds in:

```
blogbrief.errors.MigrationError: failed to migrate application database
/tmp/blogbrief/blogbrief.db: (sqlite3.DatabaseError) database disk image is malformed
```

— from `sync_sources.py` → `db/migrations.py`, at alembic's very first
`PRAGMA main.table_info("alembic_version")`. Both objects in GCS were fine: `PRAGMA
integrity_check` returned `ok` on each. The corruption existed only inside the container, and
only for the 1.3 seconds it took to find it.

Agent Engine **reuses warm containers**, so `/tmp/blogbrief/` still held the previous run's
`blogbrief.db-wal` and `blogbrief.db-shm`. `PullStateAgent._pull` downloaded onto
`blogbrief.db` and touched neither sidecar. A WAL-mode SQLite database is three files that are
only valid as a set — the `-shm` file indexes the `-wal` file, and both are cross-checked
against the `.db` header on open — so replacing exactly one of the three is not a state SQLite
repairs. It is the literal definition of a malformed image.

The push side had been right about this since M7: `checkpoint_wal` folds the WAL back in before
upload, and the module docstring explained why at length. **The reasoning was written down for
one direction and never applied to the other.** A symmetric operation documented asymmetrically
is a bug with a paper trail.

Fixed in three places, in descending order of how much each matters:

1. **`_pull` clears the destination and both sidecars before every download** — and does it
   *unconditionally*, including on the missing-object branch. That branch's docstring already
   promised the pipeline would "start from a fresh local database"; on a warm container that
   promise was false, and a run would have silently adopted a database nobody pulled and pushed
   it back as if it were state. Both databases need it: BlogWatcher is a separate Go process
   with its own WAL.
2. **`_push` removes the sidecars again after a successful upload**, so a container this run
   leaves warm is not already carrying the trap. Defence in depth, not the guarantee — the pull
   cannot assume the run before it was well-behaved, or was even this code. Safe only because
   the push is genuinely last: deleting a `-shm` out from under a live writer would be a real
   hazard.
3. **Alerting**, below, because none of this would have been noticed for another day.

The generalizable lesson, and it is not about SQLite: **an ephemeral runtime is only ephemeral
between deployments, not between invocations.** `/tmp` is shared mutable state that outlives a
run, so every run has to *establish* its preconditions rather than assume them. The M7 runbook
had already asked a question about `/tmp` — "is it big enough?" — which is what makes this
worth writing down: the container risk had been thought about, and the wrong property was
picked. Capacity is the obvious one. Persistence is the one that pages you.

### The bug nobody could see, which is the more expensive one (2026-07-30)

The whole of BlogBrief's output in that incident's logs was **uncaught tracebacks on stderr**.
`_logger.info("pulled %s -> %s (%d bytes)", ...)` — the one line that would have shown the pull
stage doing anything — was never emitted anywhere. Alembic's INFO lines *were* there, and that
red herring cost real time: they appear only because `alembic.ini` ships its own console
handler, so their presence says nothing about application logging working.

The cause is M7's packaging lesson for the third time. `configure_logging` is called by
`blogbrief <command>`; the deployed container has no command. It **unpickles the agent object
and never imports `deployment/entrypoint.py`**, so there was no place a startup hook could
have been put — and nobody noticed the absence, because absence of logs looks exactly like
absence of trouble.

`logging_config.ensure_logging_configured()` now configures at first *use*, from
`PullStateAgent._run_async_impl` (the first line of BlogBrief code a deployed run executes) and
from `IngestionStageAgent._activate_run` (which already bound the run ID to a logging context
that, it turns out, drained nowhere). Three properties make it safe to call from several
places: it is idempotent on "does the `blogbrief` logger have a handler", it yields to
`configure_logging` so `--verbose` survives, and it touches that one logger only — never the
root, so alembic's `fileConfig` and SQLAlchemy are left alone. `BLOGBRIEF_LOG_LEVEL` is the
level dial, forwarded by `deploy.py` when set, because there is no `--verbose` in Agent Engine
and turning on DEBUG for one bad morning should not need a redeploy.

Worth stating plainly: **this had been broken since the first deploy and was found only by an
unrelated outage.** Nothing tests for silence. The regression test that exists now asserts the
pull stage leaves the `blogbrief` logger with a handler — a weak-looking assertion that fails
loudly against every version of this code before 2026-07-30.

### Alerting: HTTP 200 is not a health check (2026-07-30)

Cloud Scheduler recorded the crashed run as a success — empty `status: {}`, the same as every
good day. It was not wrong. The Agent Engine endpoint answers `200 OK` *before* the pipeline
runs, so the 200 describes a handshake and nothing else. This is the M7 scheduler lesson
("a component reporting success means that component did its part") arriving a second time
from a different direction, which is roughly how one learns that it is a rule rather than an
anecdote.

The only trustworthy signal is the artifact: **a fresh object under `reports/`**. It is the
last thing the pipeline produces, so it implies every stage before it ran. RUNBOOK §8 now sets
up a Cloud Monitoring policy that fires when nothing lands there for 26 hours, built from GCS
Data Access audit logs → a log-based counter metric → an alert policy committed at
`deployment/alert_policy_report_freshness.json`.

Two non-obvious things in it, both of which would have made it as silent as the outage:

- **`evaluationMissingData: EVALUATION_MISSING_DATA_ACTIVE`.** A log-based counter writes no
  points when nothing matches, so "no report was written" *is* "the time series stopped
  existing" — and the default for missing data is to leave the condition unevaluated. An alert
  that goes quiet exactly when its subject does is worse than no alert, because it also reads
  as reassurance.
- **26 hours is 24h of alignment plus a 2h `duration`**, since alerting conditions cap the
  alignment period at 24 hours. Documenting "26 hours" while configuring one 24-hour field is
  precisely the kind of drift that a policy living half in prose and half in a file produces —
  so the policy is a committed file and a unit test pins the two halves and the runbook
  together, the same treatment the scheduler job got after it drifted.

### Still pending after the deploy

The deploy itself, both verification runs, and the scheduler are done (see "The deploy
shakedown", "What the two verification runs proved", and "The scheduler that reported success
and did nothing" above; the cloudpickle question that
used to live here is answered — it failed, and the lazy-session-factory fallback is now the
implementation). Remaining:

- **Agent Engine idle cost**: check Billing 24–48h after the deploy (Vertex AI SKUs,
  "Reasoning Engine"), and again after the first scheduled week. The one cost unknown left.
- The first unattended 10:00 UTC scheduled run, and its report in the bucket the next morning.
  The corrected job has been proven by a manual `jobs run` (empty `status`, fresh GCS objects);
  what is still unproven is an unattended fire on a day with a real backlog of new articles —
  which is also the first honest test of the 1800s attempt deadline against a cold workload.
- The live eval-set run (runbook §9, optional, makes real model calls).
- Gemini 3.x availability (plan §8, periodic re-check).
- **The report-freshness alert (runbook §8) is written but not created.** Audit logs, the
  log-based metric, the notification channel, and the policy are all `gcloud` commands nobody
  has run. Until they are, the 2026-07-30 failure mode — a crashed run that every dashboard
  calls green — is still undetected for as long as nobody opens the bucket.
- **The warm-container fix is unverified in production.** It is covered by unit tests and by
  reasoning about SQLite's file format, but the condition it repairs only occurs on a reused
  container, which is not something a deploy can be asked for. The next few scheduled runs are
  the verification.

## M6 — Selection, report, and assembly (2026-07-27, COMPLETE)

Built spec 11.13's deterministic selector, the `RankSelectAgent` and `RenderReportAgent` stages,
`agent.py`'s assembled `root_agent`, and the real `blogbrief run`. Suite went **645 → 752 tests**
(645 was the count on `main` after M5 and its real-Gemini follow-up), all offline: re-ran the whole
thing with `socket.getaddrinfo`, `socket.create_connection`, and `socket.socket.connect`
monkeypatched to raise — **752/752 still pass**. No new dependencies; `jinja2` and `filelock` had
been in `pyproject.toml` since M1 and were finally used.

**Plan §7's first vertical slice is met.** `uv run blogbrief run` drives the whole
`SequentialAgent` locally and writes `reports/YYYY-MM-DD.md`, and
`tests/integration/test_root_agent_smoke.py` runs the same pipeline twice against local fixtures
with `FakeLlm`: the second run discovers, fetches, and summarizes nothing, makes no classification
or summary call, and leaves **zero duplicate rows** — one report for the date, each article in it
once.

### The layering that paid off, and the one place it did not

Three modules where a lesser split would have been one: `scoring/selector.py` (pure — plain
`Candidate` records in, `Selection` out), `scoring/selection.py` (the SQLite pass that builds those
records), `sub_agents/rank_select.py` (bookkeeping). Spec 11.13's closing line — "The selector MUST
be fully unit tested without LLM calls" — is why, and it bought 33 unit tests that need no database,
no clock, and no `Runner`, including shuffle-the-input determinism checks that would be painful to
write any other way.

The one place the house pattern did *not* fit: rendering needed a **new `report/` package**, which
plan §6's layout sketch does not list (it names rendering only inside plan §3's `RenderReportAgent`
row). A Jinja2 template has to live somewhere that ships with the wheel; `report/templates/
daily_brief.md.jinja` does, verified by building the wheel and listing its contents.

### ADK 2.5.0 notes

1. **`SequentialAgent`'s `DeprecationWarning` is suppressed at exactly one construction site.**
   `agent._sequential_agent` wraps the call in `warnings.catch_warnings()` with a message-scoped
   filter. Plan §3 already decided to keep `SequentialAgent` (its own deprecation text says
   `Workflow` "cannot yet be used as an LlmAgent sub-agent", and this sequence has one), so the
   suppression records a decision rather than hiding a problem. Observable effect: the M6 smoke
   tests emit no such warning while M5's tests, which construct `SequentialAgent` directly, still
   do — which is the right asymmetry, because those are *tests* asserting ADK behaviour.
2. **`Runner.__init__` is keyword-only with a required `session_service`**, and gained
   `auto_create_session: bool = False` in 2.5.0. `blogbrief run` builds `Runner` +
   `InMemorySessionService` explicitly rather than using `InMemoryRunner`, because the session has
   to be created *with initial state* (`{run_id, force, since}`) before the first event — that
   seeding is the entire link between spec 11.1 step 7 and every stage's `_activate_run`.
3. **`module.root_agent` is built lazily through PEP 562 `__getattr__`.** Agent Engine locates the
   entrypoint by attribute access, but building it eagerly would make *importing* `blogbrief.agent`
   require a valid `config/sources.yaml` with three model names in it — which would break every
   test that imports the module. `__getattr__` gives both: `import blogbrief.agent` is free of side
   effects, `from blogbrief.agent import root_agent` returns a fully assembled pipeline.

### What surprised me

1. **`FakeLlm` is deterministic per *article id*, and article ids are `uuid4`.** The first version of
   the determinism test ran two pipelines over two independent databases and compared the reports.
   It failed, correctly: the ids differ, so `FakeLlm`'s SHA-256-derived dimensions differ, so the
   ranking and the word allocations differ. The determinism claim has to be scoped to *identical
   article ids* — which the golden test pins byte-for-byte (fixed ids, fixed date) and the smoke
   test pins as "same articles ⇒ same decisions". Worth remembering before writing any future
   "deterministic" assertion against this pipeline.
2. **The same uuid4 problem makes editorial *thresholds* unusable in the smoke test.** `FakeLlm`'s
   relevance is uniform-ish over `[0.35, 0.95]`, so a threshold anywhere in that range would make
   the smoke test's coverage depend on which uuid the database handed out — three articles at the
   default `fetch_full_text_threshold=0.40` gives roughly a one-in-four chance of a flake. The
   smoke config opens the thresholds to `0.0` and leaves threshold behaviour to the unit tests,
   with a comment saying so.
3. **Spec 12's footer needs Markdown hard line breaks.** The five count lines are separate lines in
   the spec's example, but without two trailing spaces on each Markdown collapses them into one
   paragraph. The template emits them and a test asserts every line but the last carries them —
   invisible in a diff, load-bearing in a renderer.
4. **Parsing the brief had to move inside the stage's `try`.** `RenderReportAgent` originally
   validated `state["brief"]` before entering the block that calls `_fail_run`, so an invalid brief
   raised the right error and left a `running` row behind forever. Caught by the test that asserts
   the run is `failed` afterwards, not by the one that asserts the raise.

### Judgement calls the spec/plan leave open

1. **`final_score` is recomputed at selection time, not read from `article_scores`.** The stored
   column records what the formula produced when the score was written; ranking recomputes it from
   the stored dimensions under the weights in force *now* (`scoring.formula.compute_final_score`).
   So retuning `editorial.technical_weight` retunes tomorrow's report without rewriting a single
   row, which is what plan §1's "application code computes `final_score`, ranks, and selects" reads
   like from the ranking side. Deviation worth naming: the stored `final_score` and the ranking can
   disagree after a config change. There is an integration test that flips the editorial split and
   watches the winner change.
2. **The candidate pool is every `summarized` article, not this run's `summary_ids`.** Spec 15.4:
   "`summarized` articles MAY be selected without repeating summarization". So a run that
   summarized three articles and then crashed before rendering has those three picked up tomorrow.
   `state["summary_ids"]` is read for logging only, which is a deliberate departure from how every
   other stage treats its input key.
3. **`reported` is the entire cross-run dedup mechanism, and three layers have to agree.**
   Discovery skips known canonical URLs, the content stage's `CLASSIFIED_ELIGIBLE_STATES` excludes
   `reported`, and the selector's pool excludes it too — but only for reports *earlier* than the
   one being generated, see "The same-day rerun defect" below. `--force` reopens only the last of
   those (`FORCED_ELIGIBLE_STATES`). The smoke test asserts all three at once by running the
   pipeline twice and checking that nothing was re-fetched or re-summarized.
4. **The word budget is split, once, in one function.** `editorial.report_word_budget` covers the
   whole report body, but the synthesis prompt was already telling the model to stay within
   `max(80, budget // 4)` words of connective prose. That expression is now
   `scoring.selector.connective_word_reserve`, imported by `prompts/synthesize.py`, and the
   selector spends `budget - reserve` on articles. A unit test asserts the two halves sum to the
   configured budget, so they cannot drift.
5. **`estimated_report_words` is clamped to 40–200 before it costs anything.** Spec 11.11's schema
   *describes* that range in a field description and nothing enforces it. One article claiming 5,000
   words would otherwise consume the entire budget by itself.
6. **The top-ranked eligible article is always selected, whatever it claims to cost.** Spec 11.16
   reserves the empty report for "no articles qualified"; one over-long estimate is not that.
7. **The fill pass continues past an article that does not fit.** Spec 11.13 says to *fill* the
   budget, so a 200-word article that overflows does not end the pass while a 50-word one behind it
   would still fit. Deterministic either way; this one wastes less of the budget.
8. **The diversity pass changes which articles appear, never their order.** The selected set is
   re-sorted into spec 11.13's rank order at the end, so a low-scored article pulled in for source
   diversity still appears where its score puts it.
9. **A selected article the brief never mentioned is still reported**, as a "Worth noting" mention
   in rank order. M5's `require_valid_brief` already logs "the renderer will place them"; the
   alternative — dropping it — would make the rendered report disagree with `report_items`.
10. **The empty report's statement is application text, not model text.** Spec 11.16 wants "a
    statement that no sufficiently relevant updates were found"; `render.EMPTY_STATEMENT` says
    exactly that, every time, instead of depending on what synthesis wrote for a day with nothing
    in it. The empty report skips "Key themes" entirely and renders only what spec 11.16 lists:
    date, statement, counts.
11. **`reports.word_count` counts the content, not the rendered file.** The file contains the
    reading time, which is derived from the word count — counting the output would be circular.
    Headings, links, and the footer are chrome and are not counted.
12. **The renderer finalizes the run.** Spec 11.15 step 6 says so, and the ordering matters for M7:
    `PushStateAgent` uploads the SQLite files *after* this stage, so the run must already be closed
    out when it does. It is a constructor flag (`finalize_run`) for a caller that would rather close
    the run itself.
13. **A rerun on the same date replaces the `reports` row, not just the file.** `reports` has no
    unique constraint on `report_date` (spec 9.2), so the replacement is explicit — otherwise a
    day's reruns would accumulate rows behind a single file.
14. **`--dry-run` mutates nothing at all, including the `runs` row.** Discovery needs a `sources`
    upsert and a run row to compute a candidate count; both are created inside a transaction that
    is then **rolled back**. Spec 9.2's `dry_run` run status therefore stays unused — "without
    state mutation" (spec 14.3) has to mean nothing survives the command if the printed number is
    to be worth anything. The trade: the count is against whatever BlogWatcher already knows, since
    a dry run does not scan.
15. **`run` resolves the BlogWatcher binary eagerly.** Binary resolution is lazy everywhere else so
    that `sync --dry-run` works on a machine without it (spec 8.4). Spec 11.1 step 4 says a run must
    "verify that the BlogWatcher executable is available", and doing it up front means a missing
    binary fails before a `runs` row exists rather than three stages in.
16. **Spec 11.1's order has one unavoidable inversion.** Step 1 is the lock and step 2 is
    configuration validation, but `paths.lock_file` is *in* the configuration. Config is loaded
    first; everything else follows the spec's order.

### The same-day rerun defect (found on real data, 2026-07-27)

Two specs pulled against each other and status-based dedup lost. A second run on the same day
excluded the morning report's four articles as `reported` (spec 15.4), picked ranks **#5–8**, and
then replaced the morning report with them (spec 11.15) — the day silently demoted itself, and the
top four became **orphans**: `reported`, but in no `report_items` row after the replacement deleted
them, so excluded from every future report as well. The fix moves the question from status to
membership: an article is already-reported when it appears in a report dated *earlier* than the one
being generated (a correlated `NOT EXISTS` in `scoring.selection.load_candidates`), which lets the
replaced report's members contest their places again and heals existing orphans. `RankSelectAgent`
now takes the same `report_date` `RenderReportAgent` does, and `build_root_agent` hands both the
same value — two stages disagreeing about the date would reintroduce the bug.

### Deferred

- **`SyncSourcesAgent` (plan §3) is not in `root_agent`.** Spec 11.2's reconciliation runs in
  `cli.py` before the pipeline starts, sharing `_reconcile_sources` with `blogbrief sync`. A
  deployed run has no CLI in front of it, so M7 needs this stage ahead of `BlogWatcherScanAgent`;
  until then the deployed path is "sync from the CLI, then run". This is the one plan §3 stage M6
  did not build, and it is called out in `agent.py` next to the two `PullState`/`PushState` seams.
- **`PullStateAgent` / `PushStateAgent` are M7's**, as planned. `agent.py` marks both insertion
  points with comments; nothing between them changes when they land.
- **No Alembic migration was needed.** `reports` and `report_items` were both in M1's initial
  schema, and nothing in M6 added a column. Confirmed by running the whole suite against a
  migrated scratch database.
- **The report is written before its rows are committed**, which is the order spec 11.15 gives
  (render/rename, then persist). The write is atomic, so the worst case is a report file with no
  `reports` row; a rerun on the same date replaces both. Making the two genuinely transactional
  would need a two-phase write and is not worth it for a daily batch.
- **Selection has no per-source cap.** Spec 11.13 names a *minimum* number of distinct sources and
  a maximum per topic, but nothing bounds how much of one report a single prolific blog can be.
  Not a problem at 5–10 sources; revisit if one source starts dominating.
- **`--verbose` does not yet add "selection diagnostics" to stdout** (spec 14.3 lists them). They
  are all in the logs at INFO — selection counts, exclusion reasons, the word budget — so the
  information exists; it is the routing that is missing.

### Real-model verification (prepared, NOT run)

Nothing in this milestone calls a model, so there is no new script to run. What is worth doing by
hand before M7 is one **real end-to-end run against Gemini on Vertex** — the first time the report
will be rendered from prose a real model wrote, and the first time `--dry-run`'s candidate count
will be measured against a real BlogWatcher database:

```bash
# One-time, if not already done
gcloud auth application-default login
export GOOGLE_GENAI_USE_VERTEXAI=true
export GOOGLE_CLOUD_PROJECT=<your-project>
export GOOGLE_CLOUD_LOCATION=us-central1

# 1. Preconditions and the candidate count, with no model call and no writes
uv run blogbrief validate
uv run blogbrief run --dry-run --verbose

# 2. The real thing (expect multi-minute; M5 measured 16-22s per gemini-2.5-pro call)
uv run blogbrief run --verbose
cat reports/$(date -u +%F).md

# 3. The M6 claim: run it again and confirm the second report is empty
uv run blogbrief run --verbose
```

Two things to watch, both carried over from M5's measurements: classification should be pointed at
`gemini-2.5-flash` (`llm.classification_model`) because 25 sequential batches of `pro` is ~9
minutes on its own; and the whole run's wall time is the input to plan §8's still-open Agent Engine
invocation-timeout question.

### Incident: the first real run hung forever mid-summarization (2026-07-27, FIXED)

The run above was made, and it never finished. Suite went **752 → 780 tests**.

**What happened.** `uv run blogbrief run` against real Gemini on Vertex started at 12:54 local.
Classification (4 flash batches) and fetching (76 fetches) completed normally. Summarization of 62
articles ran at ~9 articles/min — calls of 15–25s each on `gemini-2.5-pro` at
`summarization_concurrency: 3` — until **13:02:01, when all three concurrent slots went silent at
the same instant**. No completions, no errors, no retries, for 35+ minutes, until it was killed by
hand.

**Root cause.** A network-level interruption killed the three in-flight HTTPS connections *without
a reset*. Nothing ever came back on those sockets, and `llm/client.py` set **no per-call timeout**,
so all three `await`s simply never returned. Spec 13.2's retry policy was irrelevant: it only ever
sees a call that *returns*, and these did not. Simultaneity across exactly the three busy slots is
the tell — one hung call is a provider problem, three at one instant is the transport underneath
all of them.

**Aggravating factor.** The summarization stage wrote everything to SQLite at stage end, so its
single commit was all-or-nothing. The kill therefore also destroyed roughly **20 completed
summaries and every `llm_calls` row for them** — eight minutes of paid model output, and the
telemetry that would have made the timeline easier to reconstruct.

**Fix 1 — a per-attempt ceiling (`llm.request_timeout_seconds`, default 120s).**
`StructuredLlmClient` wraps the model call in `asyncio.wait_for`. The default is set against
measurement, not intuition: real summary calls ran 15–25s (largest 25s at 12.7k input tokens), so
120s is ~5x the observed worst case and fires only on something genuinely stuck. Deliberately a
*new* knob rather than a reuse of `processing.request_timeout_seconds` (30s), which bounds an
article HTTP fetch — a 25s model call would trip it constantly. Expiry maps onto spec 13.3's
existing `LLM_TIMEOUT`, which is already in `RETRYABLE_ERRORS`, so the timeout needs **no new code
path at all**: it retries per spec 13.2 and, once the budget is spent, lands in `llm_calls` as a
failed call exactly like a refusal. `wait_for` also *cancels* the dead attempt, so an abandoned
connection stops occupying one of the three concurrency slots.

**Fix 2 — durable progress.** `summarization.py` now commits each article's summary, score, state
transition, and `llm_calls` row as that article's call returns; `classification.py` commits per
batch. The concurrency question this raises is real — bounded coroutines share one `Session`, and
`Session` is not reentrant. What makes it safe is not luck: **the persist step contains no
`await`**, so between a call returning and its `commit()` finishing, asyncio cannot schedule
another task. That is the "single writer draining a results queue" design with the queue elided
because the drain is synchronous, and it is stated as an invariant in the module docstring —
anyone adding an `await` inside `_persist_one` must reintroduce a real queue. Both session
factories already use `expire_on_commit=False`, so committing mid-pass does not expire the other
pending rows. Reported ids are still built by iterating the input order, so a concurrent stage
stays deterministic. `asyncio.gather` moved to `return_exceptions=True` with a re-raise pass, so a
database failure in one writer cannot propagate while sibling writers are still mid-write against
a session the caller is about to roll back.

**The `created_at` anomaly: a real bug, but not the suspected one.** All four classification
`llm_calls` rows shared a byte-identical `created_at` of `16:54:29.526608` despite each call
taking ~20s. It was **not** a column default evaluated at definition time — `db/models.py` gives
`created_at` no default at all, and `record_llm_call` takes the value from its caller. It was the
orchestrators: each computed `timestamp = _naive(now)` once at stage start and passed that same
value to every row it wrote. `16:54:29.526608 UTC` is 12:54:29 local — the moment the classify
stage began, stamped onto rows that finished at 12:54:49, 12:55:09, and so on. `latency_ms` was
always correct, so nothing was unrecoverable, but "when did this call happen" was unanswerable.
Both stages now read a clock per call/batch (injectable as `clock=` so tests stay deterministic),
which is a change per-call commits would have made obvious anyway.

**The generalizable lesson: an offline suite cannot catch a missing timeout, because `FakeLlm`
always answers.** 752 tests, every one of them green, and not one produced an `await` that does
not return — the failure mode was structurally invisible. The new tests use a `HangingLlm` that
awaits an `asyncio.Event` nobody sets, which is precisely what a killed-without-reset connection
looks like from the application's side. The same blind spot applies to any test double: a double
that always answers cannot exercise the code that runs when nothing answers. Both fixes were
confirmed by disabling them and watching the new tests fail — the durability tests fail with 6
assertion errors, and the timeout tests hang the suite until the runner kills it, which is the
incident reproduced in miniature.

**Still open, deliberately.** The synthesis stage is a real `LlmAgent` (spec 13.5: one call per
report) and so does not go through `StructuredLlmClient` — it has no timeout. One hung synthesis
call would hang a run the same way, though the blast radius is one call rather than three slots.
Bounding it means reaching into the Gemini client's `http_options`, which is not something this
offline suite can verify; it is the natural next piece of work here.

### Incident: a listing card rendered as an article heading (2026-07-27, FIXED)

The same first real report shipped one polluted heading, and the pollution was in the *data*, not
the renderer. `reports/2026-07-27.md` line 13 read `### FeaturedHow we contain Claude across
productsAs agents grow more capable, ...` — a 241-character badge + headline + teaser run-on with no
delimiters, because BlogWatcher discovers the Anthropic Engineering source by **scraping**
(`scrape_selector: a[href^="/engineering/"]`) rather than from a feed, so the "title" it reports is
the visible text of the whole listing-page card. A read-only survey of both databases found this to
be the only such row — 1 of 107 in `blogbrief.db`, 1 of 738 in `blogwatcher.db`, no embedded
newlines, no untrimmed or double-spaced titles anywhere, and the longest genuine title 121
characters — which matches the diagnosis exactly: 22 of 23 sources have a feed, and only the
scraped one is affected. BlogWatcher is a pinned external binary, so the repair is two applications
of one pure function, `content.titles.sanitize_title` (control characters to spaces, whitespace
collapsed, capped at `constants.MAX_ARTICLE_TITLE_CHARS = 160` on a word boundary with a visible
ellipsis): `ingestion.persistence` sanitizes every write to `articles.title`, and
`report.render.load_report_articles` sanitizes again on the way out, so rows stored before the fix
render acceptably with no data migration — and a re-upsert of an affected article now repairs the
stored row as an ordinary descriptive-field refresh. The cap is chosen against the data (30% above
the longest real title) rather than picked round, and the sanitizer deliberately does **not** try to
recover the real headline from the card: the only signal is the invisible `productsAs` casing
boundary, and a heuristic for that would corrupt legitimate titles like "eBPF for iOS" while making
the pollution harder to notice. Suite went **780 → 799 tests**, and the two golden report fixtures
are unchanged byte-for-byte — which is the property that matters, since a sanitizer that alters a
clean title is a worse defect than the one it fixes. Left alone deliberately: the three prompt
builders read `articles.title` straight from the row, so an already-stored polluted title still
reaches a model as fenced untrusted data (harmless, and self-correcting once the row is refreshed),
and `reports/2026-07-27.md` keeps its bad heading as the historical artifact it is.

### Editorial rework: freshness gate and the dense format (2026-07-27)

Two product notes from reading the first live reports (IMPLEMENTATION_PLAN §8), both about *what
the report is* rather than about a defect. They ship together because they pull against each other:
one shrinks the pool, the other needs a bigger one.

**1. "A month-old article must not surface, however good its score."** Ingestion has always been
bounded, but selection was not — the pool is every `summarized` article no earlier report claimed,
which accumulates across days with nothing to age it out, and `published_at` was only spec 11.13's
third tie-breaker. New knob `editorial.max_article_age_days` (default **7**, matching
`processing.initial_backfill_days`), applied in the *pure* selector so it is unit-testable:
`selector.is_stale` compares the candidate's date against `report_date - max_article_age_days`,
inclusive at the boundary, and a stale candidate is excluded under a new `stale` reason that lands
in spec 16.2's counts. Three decisions worth naming:

- **The article's date is `published_at`, falling back to `discovered_at`, and only then stale.**
  Without the fallback an undated feed's items would be immortal, which is the exact failure the
  gate exists for; with it, "we have no idea when this is from" still loses to "this is from today".
- **`report_date` is threaded in, not read from a clock.** `select_articles(..., report_date=None)`
  leaves the gate off, because the selector owns no clock and inventing a "today" inside a pure
  function would make it untestable and wrong on a backfill. `scoring.selection` already had the
  parameter — it is the same anchor the same-day-rerun rule uses.
- **`stale` is checked after "no summary" and before the score thresholds.** Both of the first two
  are facts about the article; the thresholds are judgements about it, and a log that says "stale"
  is more useful than one that says "scored 0.41".

The rank-select integration harness pins `max_article_age_days: 3650`. Its fixtures are dated at a
fixed `NAIVE_NOW` while the agent defaults to the real "today", so a live default would have turned
every test in the module into one that expires; the gate gets its own fixture with both ends pinned.

**2. "4 articles is too small of a set ... less verbose prose and more dense information. I can
always read up on any specific articles for details."** The last run had 46 candidates clear every
quality gate and die on a 900-word budget. Retuned so capacity is deliberate rather than emergent:

| | before | after |
|---|---|---|
| `editorial.report_word_budget` | 900 | **1600** |
| `editorial.maximum_articles` | 10 | **15** |
| `editorial.maximum_articles_per_topic` | 4 | **5** |
| `editorial.minimum_distinct_sources` | 2 | **3** |
| `MINIMUM/MAXIMUM_ARTICLE_REPORT_WORDS` | 40 / 200 | **30 / 120** |
| `CONNECTIVE_WORDS_DIVISOR` | 4 | **8** |

That is 1400 words of article budget at ~95 words an entry: the cap binds first, which is what the
feedback asked for. **No new `maximum_articles_per_report` field was added** — `maximum_articles`
already *is* that knob, and a synonym would have been two ways to say one thing plus a migration for
every existing `sources.yaml` under `extra="forbid"`. The connective reserve went from a quarter to
an eighth for the same reason the entries got shorter: 400 words of editorial voice in a report
whose point is density is 400 words taken from articles that would otherwise fit.

**Entry format.** A linked `###` heading, one framing sentence, then 2–4 bullets — no
`**Why it matters:**` paragraph, no `**Technical details:**` subheading, no `[Read the original]`
line (with fifteen entries that was two lines of chrome apiece, and the reader has to reach the
heading anyway). `report.render.ReportArticle.bullets` composes them: `technical_details` first,
`why_it_matters` always last. Putting the consequence in the list rather than beside it is what
removes the repetitive paragraph *and* guarantees a commentary piece with no hard facts still
renders as an entry instead of a naked heading.

**Field names survived a format change that made two of them slightly inapt.** `summary` is now one
sentence and `technical_details` are bullets, but `article_summaries` stores each field in a column
of the same name, so renaming would have cost an Alembic migration for zero behavioural gain. The
contracts changed in the prompts and the `Field` descriptions; the columns did not.

**Both prompts bumped, and that is the point of prompt versioning.** `article-summary-v1 → v2`
(one-sentence `summary`, bullet-length `why_it_matters`, 2–3 dense `technical_details`, new word
band) and `daily-synthesis-v1 → v2` (tighter `key_themes` and overviews, three-to-five sections
instead of pairs, an explicit rule against previewing the bullets underneath). `prompt_version` on
`article_summaries` and `llm_calls` is what keeps v1 rows — long prose, roomy word estimates —
legible as a different contract rather than as noise.

**`estimated_report_words`: bumped at the source *and* clamped downstream, not rescaled.** The
number means "words this article deserves in the digest", and the digest changed, so the honest fix
is to ask for the new band (30–120) in `article-summary-v2` — free, since that prompt was being
rewritten anyway. Rescaling in `allocated_words_for` was the alternative and is worse: it would have
left the prompt lying to the model and put a magic conversion factor in the budget arithmetic. The
stored v1 rows are handled by lowering `MAXIMUM_ARTICLE_REPORT_WORDS` to 120, which they clamp into
automatically — a v1 summary claiming 200 words now costs one dense entry's worth of budget instead
of two, with no migration and no rescale.

**One real bug found on the way through.** `Report.word_count` counted *every* field of every
article, but an article renders either as a full entry or as a "Worth noting" one-liner, never both.
At four articles that was noise; at fifteen it is a visible minute of lie in the "approximately N
minutes" subtitle. Split into `ReportArticle.entry_words` / `mention_words`, counted by placement.

The golden fixture grew from three articles to six across two sections, because a three-article
golden cannot show whether a dense format survives repetition — which is the only thing that matters
about it. Suite **786 → 808 passing** (15 skipped, unchanged), ruff clean, mypy unchanged.

**Still to verify: this has not run against a real model.** Both prompt versions are new, and the
whole change is a judgement about how the output *reads* — exactly the thing `FakeLlm` cannot tell
us. The first real run under the new format needs the same review the first M6 report got: read the
file, ask whether it reads well, and expect the bullets in particular to need a prompt pass.

## M5 — ADK LLM stages (2026-07-26, COMPLETE)

Built the three LLM stages (spec 11.8 classification, 11.11 full-content score + summary, 11.14
daily synthesis), the wire schemas, the versioned prompts, the `llm_calls` telemetry, and `FakeLlm`.
Suite went 438 → 634 tests, all offline: re-ran the whole thing with `socket.getaddrinfo`,
`socket.create_connection`, and `socket.socket.connect` monkeypatched to raise — **634/634 still
pass**, so nothing in the repo makes a model call.

Layered like M3 and M4: one model seam (`llm/client.py`), three database-aware orchestrators
(`llm/classification.py`, `llm/summarization.py`, `llm/synthesis.py`), thin stage agents over them.
No new dependencies — `google-adk` and `pydantic` were already there, and the LLM error categories
(spec 13.3) had been modelled in `errors.py` since M1.

### ADK 2.5.0: five things checked against the installed source, not assumed

1. **Model substitution is by *instance*, not by registry or monkeypatch.** `LlmAgent.model` is
   `Union[str, BaseLlm]` (`agents/llm_agent.py:238`) and `canonical_model` returns an
   already-constructed `BaseLlm` unchanged (line 609) instead of consulting `LLMRegistry`. So
   `FakeLlm(BaseLlm)` passed as `model=` is the entire test-double mechanism: no HTTP interception,
   no env vars, no patching. `FakeLlm.supported_models()` returns `[]` so it can never be resolved
   *from* a model string — the fake cannot leak into a real run, and a real model string can't
   accidentally get a fake.

2. **An `InstructionProvider` callable sets `bypass_state_injection=True`.**
   `canonical_instruction` returns `(text, bypass)` and the flag is `True` for any non-`str`
   instruction (`agents/llm_agent.py:696`), which makes `instructions.py` skip
   `inject_session_state`. **This is a security property, not a convenience.** A plain-string
   instruction gets `{placeholder}` expansion applied to it — so a template string carrying article
   text would have any `{...}` a blog post happened to contain expanded (or blow up) as a state
   key. The synthesis stage therefore uses a provider callable, and the two driven stages build
   their requests by hand and never go through instruction templating at all. M0's note that
   "no `InstructionProvider` callable is needed for `{state_key}` substitution" is true and
   exactly backwards from what this milestone needs.

3. **`static_instruction` + `instruction` together give you a system/user split for free.** When
   both are set, `_build_instructions` appends the static half to `system_instruction` and the
   dynamic half as a **user `Content`** (`flows/llm_flows/instructions.py`). That is precisely the
   shape spec 17 wants — BlogBrief's rules in the instruction channel, untrusted article text in a
   data turn — and it means the `LlmAgent` stage and the hand-built `StructuredLlmClient` requests
   are the same shape. Confirmed on a live request: system was
   `'SYSTEM PART\n\nYou are an agent. Your internal name is "synth".'`, contents were
   `[user: 'DYNAMIC PART']`.

4. **`include_contents='none'` does *not* mean "no prior transcript".** Plan §3 rule 4 says it is
   set "so earlier stages' transcripts don't leak into later prompts". Measured, it does less:
   `_get_current_turn_contents` anchors the "current turn" on the latest user event **or another
   agent's reply**, so the immediately preceding sibling agent's event arrives as a second user turn
   reading `"For context:" / "[chatty] said: SECRET-PRIOR-STAGE-TEXT"`. (Curiously the *user's* own
   trigger message was dropped, because the sibling's event is the later anchor.) This is harmless
   in BlogBrief only because every stage's event text is a count summary — and
   `test_include_contents_none_still_admits_the_previous_stages_event_text` now fails if a stage
   ever puts a title, URL, or body in its event text. **Generalizable: `include_contents='none'`
   isolates *turns*, not *siblings*.**

5. **`output_key` receives a `dict`, not the Pydantic object.** `LlmAgent._save_output_to_state`
   runs `validate_schema(...)`, which is `schema.model_validate_json(text).model_dump(exclude_none=True)`
   (`utils/_schema_utils.py:122`). So `state["brief"]` is JSON-safe by construction — good for the
   deployed session store — but M6's renderer must `DailyBrief.model_validate(state["brief"])`
   rather than expect a model. Also: `after_model_callback` fires **before** `output_key` is
   written, which is what makes it the right place to enforce spec 11.14's rejection — an invalid
   brief never reaches session state.

Bonus: `after_model_callback` is the **only** hook that sees `usage_metadata`, so it is where the
synthesis stage's `llm_calls` row is written (`before_model_callback` starts the stopwatch, keyed by
`invocation_id` so overlapping invocations can't cross telemetry).

### The classify stage is a `BaseAgent` driver, not the plan's bare `LlmAgent`

Plan §3 sketches `classify_agent = LlmAgent(output_schema=ClassificationBatch, output_key="scores")`
"batched ≤ `classification_batch_size`". Those two requirements are in tension: a `SequentialAgent`
runs each sub-agent exactly once, so a bare `LlmAgent` gets exactly **one** model call, and spec
18's 250-candidate burst at a batch size of 10 needs 25. Plan §3 rule 1 already resolved the
identical problem for summarization, so classification follows it.

**The alternative was tried and rejected.** Keep the `LlmAgent`, run it once per batch from a
driver, and pass each batch through session state (`state["classify_batch_ids"]`) so the agent's
`InstructionProvider` reads that batch out of SQLite. It *works* — but only because the `Runner`
happens to apply an event's `state_delta` before pulling the next event out of the driver's async
generator. Making 25 model calls depend on the framework's event-loop ordering is a bad trade for a
stage whose observable behaviour is identical either way. The plan's *intent* is fully preserved:
Pydantic `output_schema` via ADK's own `LlmRequest.set_output_schema`, prompts versioned, IDs in
state, and a driven request that carries **no prior contents at all** — strictly stronger than
`include_contents='none'` (see finding 4).

Synthesis stayed a real `LlmAgent`, because spec 13.5 makes it one call per report, which is exactly
what a `SequentialAgent` sub-agent is. So the milestone still exercises `output_schema`,
`output_key`, `include_contents`, `static_instruction`, `InstructionProvider`, and both model
callbacks for real.

### Judgement calls the spec/plan leave open

1. **`ScoredArticleSummary` is the per-article `output_schema`, not `ArticleSummary`.** Spec 11.11
   requires the full-content pass to return "a validated score **and** summary", and spec 13.1's
   provider interface names the pair `ScoredArticleSummary`. One call returning both also sends the
   body once instead of twice, which matters at 50k characters per article.
2. **`scoring/formula.py` (spec 11.12) landed in M5, ahead of its M6 milestone.**
   `article_scores.final_score` is `NOT NULL`, so a score row cannot be written without it. The
   options were a placeholder `0.0` (dishonest data in a table M6 then ranks on) or the six-line
   formula now. `scoring/selector.py` (spec 11.13) is still M6's.
3. **Dimensions are clamped, not rejected.** `schemas.UnitInterval` is
   `Annotated[float, BeforeValidator(clamp)]`. Spec 11.12 mandates clamping; failing a whole batch
   of ten because one number came back `1.05` would be strictly worse. Non-numeric values still
   raise, so genuinely broken output is not swallowed. Clamping is applied twice on purpose — at the
   wire boundary and again in `ScoreDimensions.__post_init__` — so the formula is safe for a caller
   replaying dimension values straight out of the database.
4. **`llm.provider` became a label, not a dispatch key.** `constants.SUPPORTED_LLM_PROVIDERS` gained
   `google` (plan §2's provider decision supersedes spec 2.2's OpenAI-only); `openai` stays valid,
   since retiring it would invalidate every existing `sources.yaml` and `LiteLlm` still reaches it.
   Which implementation runs is decided entirely by the model *string* through `LLMRegistry`. The
   field's only job is `article_scores.provider` / `article_summaries.provider` /
   `llm_calls.provider` (spec 9.2).
5. **The model's echoed `article_id` is overwritten with ours.** Spec 13.5 makes identity the
   application's business. Trusting the echo would write a summary onto another article's row — or,
   given the foreign key, abort the run. A classification score for an ID we never sent is dropped
   with a warning; an article the model silently omitted stays `discovered` so the next run retries
   it rather than losing it.
6. **Escalation policy differs per stage, deliberately.** Classification escalates when *every*
   batch failed (the LLM analogue of spec 11.6's last clause) — no classification means nothing to
   fetch. Summarization does **not** escalate by default: spec 11.16 makes "no articles qualified" a
   *successful* run that still produces a report, and a day on which every summary was refused is
   indistinguishable from that downstream. Both are constructor flags, following M4's precedent.
7. **Retries cover only spec 13.3's transient categories.** `LLM_RATE_LIMITED`, `LLM_TIMEOUT`,
   `LLM_TRANSIENT_PROVIDER_ERROR`. `LLM_INVALID_STRUCTURED_OUTPUT` is deliberately absent — spec
   13.2 says "do not retry invalid content indefinitely", and a schema the model cannot satisfy will
   not start satisfying it on attempt three. Nor is `LLM_AUTHENTICATION_FAILED`.
8. **Spec 11.8's "complete feed content skips classification" is a near-dead path** in the plan's
   ordering. Plan §3 runs discovery → classify → fetch, but spec 11.6's feed lookup (which is what
   sets `feed_content_complete`) lives *inside* `FetchExtractAgent`, after classification. So on a
   first pass the column is always NULL. Implemented and tested anyway, because it becomes live on
   a re-run of an article whose feed content an earlier run already stored.
9. **A `fetched` article with no stored body is marked `failed`, not sent.** Sending an empty
   prompt to a model would burn a call and produce a hallucinated summary; the row is a bug
   upstream and says so (`CONTENT_EXTRACTION_EMPTY`).
10. **`FakeLlm` lives in `src/blogbrief/llm/fake.py`, not `tests/`.** Plan §6's layout sketch puts
    it under `tests/`, but plan §7's first vertical slice wants the pipeline "run **locally via
    `cli.py`**" with `FakeLlm` and no provider account, and M6's two smoke runs want the same. A
    double only `tests/` can import cannot serve that. Its default responder is deterministic
    across processes (SHA-256 of the article ID, never `hash()`, never a clock), which is what will
    make M6's golden report reproduce.
11. **Prompt payloads are fenced with a scrubbed sentinel.** Untrusted text goes inside
    `<<<BLOGBRIEF <LABEL> >>> ... <<<BLOGBRIEF END <LABEL> >>>`, and any fence-shaped string inside
    the untrusted text is replaced with `[removed]` first — so a hostile page cannot close its own
    fence and continue as if it were BlogBrief speaking. Tested with a real injection payload.

### Redaction (spec 16.3) needed one non-obvious fix

**Pydantic's default `ValidationError` rendering includes the offending input.** For these schemas
that input is model output derived from an article body, so a naive
`raise LLMInvalidStructuredOutput(str(exc))` would have put article-derived text into a log at
WARNING level. `client._first_error` extracts location + message only. There is a test that feeds a
distinctive sentence through a schema violation and asserts it does not appear in the error message.

Everything else was already covered: `prompts.context.redact_prompt_for_log` (hard truncate, then
M1's `redact_secrets`) is the only sanctioned path from a prompt to a log record, and it is used at
DEBUG only. `llm_calls` has no column that could hold a prompt, and there is a test asserting that.

### Deferred

- **`RankSelectAgent` and `state["selected_ids"]` are M6's.** The synthesis stage already *prefers*
  `state["selected_ids"]` and falls back to `state["summary_ids"]`; when the selector lands, the key
  it writes is already the preferred one and the stage does not change. The fallback is the seam.
- **`root_agent` assembly is M6's.** With the classify stage in place, `FetchExtractAgent` is
  constructed with `input_key=state_keys.TO_FETCH_IDS` and
  `eligible_states=acquisition.CLASSIFIED_ELIGIBLE_STATES`; both are constructor arguments and both
  have integration tests pinning the before and after behaviour.
- **No Alembic migration was needed.** `article_scores`, `article_summaries`, and `llm_calls` were
  all in M1's initial schema; verified no drift by migrating a scratch database to head and
  diffing every table against `Base.metadata`.
- **Classification batches run sequentially.** 25 batches × a few seconds is inside spec 18's
  10-minute budget, and it keeps one `Session` on one coroutine. If a real 250-candidate burst turns
  out to be the long pole, bounding it with a semaphore is the same three lines summarization uses.
- **Summarization failures are unbounded across runs.** A `fetched` article whose summary keeps
  being refused is retried every day forever — the `fetch_attempts` ceiling M4 added has no
  summarization counterpart, and spec 9.2 has no column for one. Acceptable at this scale; revisit
  if it shows up in `llm_calls`.
- **No real-Gemini call has been made yet.** `deployment/verify_llm_stages.py` exercises all three
  stages against a live model against a scratch database; it is written but unrun (three calls,
  about a cent). ~~Still unrun~~ — run 2026-07-27, see below. The still-open multi-minute Agent
  Engine invocation test (plan §8) remains untouched — M5's stages complete in milliseconds against
  `FakeLlm`.

### Real-Gemini verification (2026-07-27, PASS)

`deployment/verify_llm_stages.py --verbose` against `gemini-2.5-pro` on Vertex (ADC, local run):
all three stages produced schema-valid structured output on the first attempt — including the
nested `DailyBrief` — with id validation clean (`unknown_ids=() duplicate_ids=() missing_ids=()`),
no retries, and sensible `final_score` values (0.9475 / 0.8875) computed from the returned
dimensions. Fencing held: no Markdown in the plain-text fields, no instruction-following from the
fenced blocks, and the DEBUG payload-head log line exposed only the editorial preamble (spec 16.3).

- **The summarizer is body-driven, not title-driven.** The script deliberately gives the second
  article a mismatched title over the same body; the model summarized the body and ignored the
  title. Correct behaviour — but downstream, synthesis then narrated the duplicate pair as "two
  teams share their experiences", inventing a second team. Real deduplicated inputs shouldn't
  produce this shape; remember it when writing M6's golden synthesis cases.
- **Latency is the operative number: 16–22s per `gemini-2.5-pro` call.** Classification took 21.6s
  for a single 2-article batch — a 250-candidate burst is 25 sequential batches, ~9 minutes on
  classification alone. Summarization concurrency works as built (two calls overlapped, both ~18s).
  Two consequences: (a) classify should run on `gemini-2.5-flash` (config already supports
  per-stage models) with pro kept for summarize/synthesize; (b) a realistic full run is now
  clearly multi-minute, so plan §8's Agent Engine invocation-timeout test at M7 is a real
  question, not a formality — the `PullState`/`PushState` resumability seam is the fallback.

## Live smoke test against real blogs (2026-07-26, pre-M5)

Pointing the M2–M4 pipeline at a real source list for the first time found six problems in an
afternoon that 420 tests against fixtures had not. Four needed code — three deliberate,
documented deviations from spec 11.4 plus an ordering bug — and two were configuration. They are
all the same lesson: **the spec's rules were written for a static, well-behaved set of sources
whose feeds only ever grow forward, and real ones are neither.**

It took four live iterations to get candidate discovery right (1b, 2, 2b, 2c below), each one
falsifying the previous fix's reasoning against real data. That sequence is kept in full rather
than collapsed into the final rules, because the wrong turns are the instructive part — and
because each iteration was found only by running the thing, never by a test.

### 1. A permanent redirect made 105 articles look brand new (code fix)

`steipete.me` 301s `/posts/foo/` → `/posts/foo`. Run N ingests the article under the canonical
URL derived from BlogWatcher's stored URL (`/posts/foo/`); M4's fetcher follows the permanent
redirect and, per spec 10 ("redirect targets SHOULD replace the initial canonical URL"),
rewrites `articles.canonical_url` to `/posts/foo`. Run N+1's discovery asks "is this canonical
URL already present in BlogBrief?" against `articles.canonical_url` alone — and BlogWatcher is
still reporting `/posts/foo/`, which no longer matches anything. **Every article of that source
was re-inserted.** Confirmed in the dev DB: 105 duplicate pairs, identical titles, both slash
variants, different `first_seen_run_id`.

The two spec clauses are individually reasonable and jointly broken: spec 10 moves the key that
spec 11.4 looks up. The fix is a set union in `discovery._load_known_canonical_urls` — an
article is "already present" if the incoming canonical URL matches a stored `canonical_url`
**or** the canonicalized form of a stored `original_url` — the pre-redirect URL as ingested, and
therefore the stable join key back to what BlogWatcher reports. No schema change, no data repair
(the dev DB was wiped), `--force` unaffected. Values that fail canonicalization are skipped —
they could never match. (The "`acquisition` never rewrites it" part of this was wishful thinking
at the time; see 1b.)

Generalizable: **when one component is allowed to rewrite an identifier, every lookup on that
identifier needs the pre-rewrite form too.** A uniqueness constraint on the new value does not
help; nothing ever tried to insert a colliding row.

### 1b. ...which only works if `original_url` is actually immutable (code fix)

The next live run still produced one duplicate:
`http://engineering.block.xyz/blog/buzz`. Run 1 ingested it, M4's fetch followed the http→https
permanent redirect, and `_adopt_redirect_target` executed **two** assignments —
`row.canonical_url = canonical` *and* `row.original_url = result.final_url`. Both halves of fix
1's union were now the https form, BlogWatcher went on reporting http forever, and the union
matched nothing.

The invariant, now stated at all three sites (`content.acquisition._adopt_redirect_target`,
`ingestion.persistence` — its docstring, its insert, and `_REFRESHABLE`, from which
`original_url` is removed — and `discovery._load_known_canonical_urls`):

> **`articles.original_url` is immutable provenance: the URL exactly as first ingested from
> BlogWatcher. Nothing may rewrite it, or the known-set union loses the BlogWatcher-side key.**

The only remaining write is the INSERT in `persist_candidates`. Consequence, accepted: refetching
an article that permanently redirected re-traverses the redirect, because `acquisition` fetches
`row.original_url`. One extra hop per fetch, and the right trade.

What makes this the most instructive of the six: **fix 1 and spec 10's canonical replacement were
each individually correct and jointly wrong.** The bug was not in either piece of code but in an
invariant neither one stated — and fix 1's own unit tests passed throughout, because they
constructed rows with a differing `original_url` directly instead of letting M4 produce one. The
integration test now adopts the redirect by calling `_adopt_redirect_target` itself rather than
hand-editing the row, so it pins the *coupling* rather than the assumption; re-adding the deleted
line fails it, and the acquisition unit test, immediately.

### 2. Adding a source flooded the next run with its whole archive (code fix)

Spec 11.4 scopes the `initial_backfill_days` window (and the null-date "discovered during this
run" rule, and `unknown_date_limit_per_source`) to the **first successful run**; later runs admit
any not-yet-known article regardless of age. That is only correct if the source list never grows.
Adding `marc-brooker.com` after the first run made its entire full-history RSS feed "not yet
known", and the next run ingested **162 articles reaching back to ~2008**. Today that is wasted
fetches; from M5 on it is 162 LLM calls.

Fix (`discovery._applies_backfill_window`): a **newly-seen source** — one with no row at all in
`articles` when the pass began — is treated exactly like a first-run source and gets the same
bounded backfill. Sources with history were left on the spec's incremental rule — which turned
out to be the residual half of the bug, see 2b. The set is computed once per pass, so a source
cannot stop being new halfway through its own batch, and the later-run `enabled` filter still
applies to new sources — they are still later-run articles.

Two consequences worth knowing:

- A source whose articles are *all* outside the window stays "new" indefinitely, so the window
  keeps being enforced for it. That is the desired reading of "no history".
- `--force` does not bypass the window (it never did on a first run either); its one documented
  meaning is re-admitting already-known articles.

The three backfill skip reasons are shared with the first-run path rather than duplicated — the
rule applied is literally the same one, and `DiscoveryOutcome.new_source_ids` already records
which sources it was applied to (it is in the discovery log line).

### 2b. ...and established sources needed a bound too (code fix)

The newly-seen-source fix was re-tested against real data on fresh databases and only got
two-thirds of the way there:

| | scanned | admitted | skipped |
|---|---|---|---|
| Run 1 (first run) | 662 | 53 | 609 `outside_backfill_window` |
| Run 2 | — | **160** | 52 `already_known`, 450 `outside_backfill_window` |

The 450 were correct (sources that had still landed nothing stayed "new"). The 160 were the same
flood wearing a different hat: **any source that landed even one article in run 1 became
established**, and spec 11.4's later-run rule for an established source is unbounded — "admit any
canonical URL not already present". So the rest of each established source's archive poured in on
run 2 (~50 older posts from one, ~100 from another).

The mistake in the first fix was reading "established" as "trustworthy". It isn't: it just means
*something* got through once. The rule now (`discovery._incremental_reason`) admits an article
from an established source iff

- it was **published** within the backfill window, **or**
- BlogWatcher **discovered** it at or after `R` = **`completed_at`** of the most recent succeeded
  run (see 2c — the first attempt used `started_at` and was wrong).

Neither clause works alone, which is the interesting part:

- The **window alone** would silently drop real articles whenever the pipeline was down longer
  than `initial_backfill_days`. The late scan that follows an outage finds genuinely new posts
  that are by then "old", and `discovered_at >= R` is exactly the signal that they are new *to
  us* rather than new *to the world*.
- **Discovered-since-`R` alone** cannot flood — anything BlogWatcher saw before `R` was visible to
  a run that succeeded, so it already had its chance — but it can't stand alone either, because a
  source whose rows predate `R` for benign reasons (a re-add, a BlogWatcher re-scan) would lose
  its recent posts.

Undated articles get the `R` clause only (previously they were admitted unconditionally — the
same hole), and the `unknown_date_limit_per_source` cap deliberately does **not** apply to
established sources: it is a device for bounding a *first* sighting, and `R` already bounds them.
New reason constant `not_recent`, distinct from `outside_backfill_window` because the rule is
genuinely a different one.

Generalizable: **"have we seen this before?" and "is this new?" are different questions.** Spec
11.4 answers the second with the first, which works only until the corpus behind a source can
grow backwards. Every incremental pipeline over a third-party index needs a *time* boundary, not
just an identity set.

### 2c. `R` is the previous run's completion, not its start (code fix)

2b shipped with `R = started_at`, reasoned defensively: an article discovered while the previous
run was mid-flight "may or may not have been in that run's snapshot", so take the earlier, safer
boundary. The next live re-test falsified it outright — run 1 window-rejected 609 of 687, and run
2 then admitted **182** from established sources with **zero** `not_recent` skips.

The reason is embarrassingly structural: **a run's scan starts after the run starts.** So on the
normal bootstrap — a first BlogBrief run against a fresh BlogWatcher database — *every* article
is discovered after `started_at`, and `discovered_at >= R` re-admits on run 2 the entire backlog
the window had just rejected. Not a wipe artifact; the standard first-two-runs path.

The defensive reasoning was also just wrong, and the argument for `completed_at` is exact:

1. Spec 11.3 runs the scan subprocess **to exit** before spec 11.4 reads BlogWatcher, so
   everything that scan discovered *was* in that run's own discovery pass.
2. That subprocess is BlogWatcher's only writer during a run, and spec 11.1's exclusive process
   lock forbids a concurrent run.

So nothing new can appear between a run's read and its completion, and `discovered_at >
completed_at(X)` **exactly** characterizes "never offered to a successful run". Documented at the
query site (`runs.last_successful_run_completed_at`) together with the single-writer assumption it
depends on and the one acknowledged gap: a `blogwatcher scan` run *by hand* concurrently with a
BlogBrief run can land articles after that run's read but before it completes, and those are
skipped. Acceptable — spec 8 makes BlogBrief the scan owner — and a manual scan *between* runs is
handled correctly (discovered after `completed_at` → admitted). Both sides are now unit tests.

Generalizable, and the actual lesson of this whole entry: **when a boundary encodes "has anything
already looked at this?", derive it from when the looking finished, not from when the looker
started** — and be suspicious of a "conservative" choice that was never checked against the
bootstrap case. Choosing the earlier timestamp *felt* safe; it disabled the check entirely.

### 3. The undated cap was keeping the oldest articles (code fix)

`_apply_unknown_date_limit` sorted `(discovered_at, blogwatcher_article_id)` descending — a
composite key that looks obviously right and is exactly wrong at the tie-break. BlogWatcher v0.0.3
stamps **one `time.Now()` per blog scan** and inserts that scan's articles in page/feed order,
which is newest-first. So an all-undated batch arrives with a *single* shared `discovered_at`, the
id is the only ordering left, and **the lowest id is the newest post**. Descending id therefore
kept precisely the wrong end: verified against a real 25-article scraped index
(anthropic.com/engineering), where a cap of 3 would have kept three 2024-era posts from the bottom
of the page and dropped everything current.

Fixed as two stable sorts (`sort(by id)` then `sort(by date, reverse=True)`) rather than a
composite key that would have to negate one component; the same treatment is applied to the final
candidate ordering so the two agree. This matters most for **scrape-only sources**, which never
get a publication date at all (below) and are governed entirely by this cap.

### 4. HTTP 406 from a default user agent (config only)

`blog.rinesi.com` returns **406 Not Acceptable** to BlogWatcher's default UA — a WAF/CDN
fingerprint check, not a rate limit, so retries would never have helped. Fixed with a per-source
`user_agent` in configuration; the field already existed end to end (spec 7.2 → BlogWatcher's
`articles.user_agent`), so no code changed. Worth remembering that a *content-negotiation* status
code is how some CDNs say "bot".

### 5. Feeds that exist but are not advertised (config only)

Three sources had a working feed at a conventional path (`/feed`, `/rss.xml`, `/index.xml`) that
autodiscovery missed because the HTML never linked it with `<link rel="alternate">`. Fixed with an
explicit per-source `feed_url`. Also no code change — but it means "no feed found" from
autodiscovery is a weak signal, and the config escape hatch is load-bearing rather than
decorative.

### BlogWatcher v0.0.3 scraper semantics (for future scrape-only sources)

Verified against pinned commit `60a413a`'s source. `--scrape-selector` is goquery/cascadia CSS
evaluated on the blog URL only (one request; it never follows into article pages). If the matched
node isn't an `<a>` it takes `.Find("a").First()` (a descendant), so useful selectors are the
anchor itself or a container wrapping it. Title = trimmed anchor text (fallback: `title` attr,
then container text) — there is no sub-element selection, so dates/labels/deks inside the anchor
concatenate into the title (recoverable later via a trailing-date regex if desired). Scraped
articles **never** get a publication date (`ScrapedArticle.PublishedDate` is never assigned), so
scrape-only sources are governed entirely by `unknown_date_limit_per_source` — which is what makes
the tiebreak fix above matter. RSS auto-discovery runs before the scraper whenever `feed_url` is
empty and permanently fails for feedless sites, so each scan of a scrape-only source costs two
GETs. No User-Agent is sent unless `--user-agent` is given (`Go-http-client/1.1`). There is no
`update` command — changing a selector means remove+add, which BlogBrief's sync already handles as
a replacement. First working example: `anthropic-engineering` with
`scrape_selector: 'a[href^="/engineering/"]'`, 25 articles, rescan-stable.

### Testing note

The code fixes are covered in `tests/unit/test_ingestion_discovery.py` (15 new cases, including
the exact redirect shape and the exact scrape-batch shape from real data),
`tests/unit/test_ingestion_persistence.py` (2, for the provenance invariant) and one end-to-end
case in `tests/integration/test_ingestion_agents.py`. Six existing tests changed, every one of
them asserting behavior these fixes deliberately replace — including
`test_a_permanent_redirect_replaces_the_canonical_url`, which asserted the very rewrite that
caused 1b and is now named `..._only`. The unit harness now pins
the previous run's `started_at` **and** `completed_at` explicitly rather than letting the wall
clock supply them: after 2b/2c every later-run decision is measured against `completed_at`, a
boundary in the real present made every fixture dated in the test's past meaningless, and the
five-minute gap between the two is what makes "discovered while the previous run was in flight"
expressible at all. The second-run integration test now seeds an article discovered by the *first
run's own scan*, which is precisely the shape that falsified 2b.

Suite 420 → 438, still passing with `socket.getaddrinfo` / `create_connection` /
`socket.socket.connect` monkeypatched to raise. Worth stating plainly: **420 fixture-based tests
did not catch any of these**, and each round of fixture-based tests written for a fix failed to
catch the next one — they encoded the same assumptions as the code they were written beside (2b's
tests assumed 2c's boundary; fix 1's tests hand-built the very row shape 1b showed M4 would never
produce). Every one of these needed real feed data, a real two-run sequence, or a close reading of
the upstream binary's source. Fixtures encode what you already believe.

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
