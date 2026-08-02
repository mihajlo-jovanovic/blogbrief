# BlogBrief on Google ADK — Implementation Plan

**Status:** Refined plan (v3) · supersedes the orchestration model in `docs/blogbrief-technical-spec.md`
**Runtime target:** Vertex AI Agent Engine (whole pipeline in one deployment)
**Model:** Hybrid — **Gemini on Vertex AI** for the deployed pipeline; owner's **Codex subscription (Codex CLI)** for local dev/eval assistance only (decided 2026-07-25, supersedes v2's OpenAI-via-LiteLlm)
**Ingestion:** Real pinned BlogWatcher binary via subprocess adapter; Python-ingestion fallback if Engine rejects it
**Persistence:** GCS-synced SQLite (confirmed)
**Learning focus:** Agent Engine deploy & ops · Observability & eval
**Repo:** this repository (reuses the existing pre-ADK scaffold as its foundation)

---

## 1. What changed from the technical spec

`docs/blogbrief-technical-spec.md` deliberately forbids agent frameworks (§1, §3.1, §22.3) and
mandates a plain-Python deterministic pipeline. **That orchestration constraint is intentionally
dropped.** The purpose of this project is now to explore Google ADK and deploy an agent to its GCP
runtime (Vertex AI Agent Engine).

What is **kept binding** from the spec — the domain logic:

- Source model and YAML config (§7), URL canonicalization (§10).
- BlogWatcher integration model (§8), separate persistence (§3.4).
- Article states, scoring dimensions, and data model (§9).
- The **deterministic scoring formula and selection algorithm** (§11.12–11.13). The LLM supplies
  dimension values only; application code computes `final_score`, ranks, and selects. This is what
  keeps the daily brief reproducible.
- Report format (§12), summarization/synthesis contracts (§11.11, §11.14), security rules (§17).

What is **replaced**: the orchestration layer and the `LLMProvider` protocol (§13) become ADK
constructs. See §3.

---

## 2. Key decisions (resolved)

| Decision | Choice | Rationale |
|---|---|---|
| Orchestration | Deterministic **workflow-agent backbone** (`SequentialAgent`) | Reproducible brief; exercises ADK workflow + LLM agents; not an autonomous loop |
| GCP runtime | **Vertex AI Agent Engine**, whole pipeline in one deployment | Minimal scope first; the runtime we want to learn |
| Model (deployed) | **Gemini on Vertex AI** — `gemini-2.5-pro` now; owner-confirmed frontier tier `gemini-3.1-pro` as soon as the project gains access (3.x 404s in us-central1 *and* global as of 2026-07-25; model is env-var-switchable) | Decided 2026-07-25, replacing OpenAI/LiteLlm: native ADK model string, no API key / Secret Manager / egress needed, per-token GCP billing, best fit for the platform-learning goal. M0 *did* validate the OpenAI path (egress + `SecretRef` key both worked — learning banked in `LEARNINGS.md`); it was dropped because the owner prefers not to fund OpenAI API credit |
| Codex subscription | **Local-only** (Codex CLI, ChatGPT OAuth) for dev/eval assistance | Subscription OAuth is unsupported for headless/server automation (OpenAI docs recommend API keys there; token rotation breaks in ephemeral containers). Never bundled into the deployed agent |
| Ingestion | Real **BlogWatcher** binary via subprocess adapter | Pinned **v0.0.3** (`60a413a`, github.com/Hyaxia/blogwatcher); isolated behind `blogwatcher/` |
| Ingestion fallback | **Python feed-scanning behind the same adapter interface** | If M0 shows the Go binary can't run in Engine, swap in a `feedparser`-based scanner; BlogWatcher stays the local-dev path. No re-litigation needed |
| Persistence (deployed) | **GCS-synced SQLite** | Download `blogbrief.db`/`blogwatcher.db` from a bucket at run start, upload at run end. One daily single-writer run makes this safe; identical code path to local; no standing infra |
| Report destination (deployed) | **GCS bucket** + report text returned in the invocation response | `reports/` doesn't survive the container; local runs keep writing `reports/YYYY-MM-DD.md` |
| Learning capture | **`LEARNINGS.md`**, one entry per milestone | Learnings are an explicit project goal; record what worked, what surprised, limits hit |
| Sessions/Memory | `InMemorySessionService`; one session per pipeline run | Managed Sessions/Memory Bank are a poor fit for a daily batch and out of learning scope |

---

## 3. Target architecture

The root agent is a `SequentialAgent`. Deterministic stages are **custom `BaseAgent` subclasses**
(they override `_run_async_impl(ctx)` and read/write `ctx.session.state`; they need no LLM). The
bounded LLM stages use `LlmAgent` with `output_schema` (Pydantic structured output) and
`output_key`.

```python
# src/blogbrief/agent.py  (Agent Engine entrypoint)
root_agent = SequentialAgent(
    name="blogbrief",
    sub_agents=[
        PullStateAgent(),          # BaseAgent: GCS -> local /tmp SQLite (no-op locally)
        SyncSourcesAgent(),        # BaseAgent: YAML -> BlogWatcher reconcile   -> state["sync"]
        BlogWatcherScanAgent(),    # BaseAgent: subprocess scan + read db       -> state["candidate_ids"]
        CandidateDiscoveryAgent(), # BaseAgent: first-run/incremental filter    -> state["to_classify_ids"]
        classify_agent,            # LlmAgent(output_schema=ClassificationBatch, output_key="scores")
        FetchExtractAgent(),       # BaseAgent: httpx + trafilatura (fetch gate); bodies -> SQLite
        SummarizeArticlesAgent(),  # BaseAgent driving per-article LlmAgent calls -> state["summary_ids"]
        RankSelectAgent(),         # BaseAgent: scoring formula + selection      -> state["selected_ids"]
        synthesize_agent,          # LlmAgent(output_schema=DailyBrief, output_key="brief")
        RenderReportAgent(),       # BaseAgent: Jinja2 + atomic write
        PushStateAgent(),          # BaseAgent: local SQLite + report -> GCS (no-op locally)
    ],
)
```

### Architecture rules (fixes to the v1 sketch)

1. **Per-article fan-out.** A `SequentialAgent` runs each sub-agent once, so a bare `LlmAgent`
   cannot summarize N articles one-per-call (spec §11.11, §18 forbids one giant batched request).
   `SummarizeArticlesAgent` is a custom `BaseAgent` that iterates over fetched articles and drives
   a summarizer `LlmAgent` (or direct `LiteLlm` call with the same schema) **per article**, with
   bounded concurrency (`summarization_concurrency`). `LoopAgent` was considered and rejected: its
   loop condition model fits retry-until-done, not data-driven fan-out.
2. **`output_schema` must be a Pydantic model, not a bare `list`.** Wrapper models:
   `ClassificationBatch(scores: list[ArticleScore])`, etc. (`src/blogbrief/schemas.py`).
3. **Session state carries IDs and small metadata only — never article bodies.** Full texts (up to
   50k chars × up to 250-candidate bursts) live in the SQLite `articles` table; stages pass
   `article_id` lists through state and read bodies from the DB. This keeps prompts bounded and
   avoids managed-session state limits.
4. **`include_contents='none'` on every `LlmAgent`** so earlier stages' transcripts don't leak into
   later prompts; each LLM stage is instruction-driven from state placeholders plus DB reads.
5. **Prompts** are versioned Python modules under `prompts/` (spec §13.4 discipline; stored outputs
   tagged with prompt version).

### Spec stage → ADK construct

| Spec pipeline stage (§11) | ADK construct |
|---|---|
| Source reconciliation (§11.2, §8.4) | `SyncSourcesAgent(BaseAgent)` wrapping the BlogWatcher adapter |
| BlogWatcher scan + db read (§11.3, §8.3) | `BlogWatcherScanAgent(BaseAgent)` (subprocess + read-only SQLite) |
| Candidate discovery (§11.4) | `CandidateDiscoveryAgent(BaseAgent)` |
| Preview classification (§11.8) | `LlmAgent` + `output_schema=ClassificationBatch` (batched ≤ `classification_batch_size`) |
| Feed lookup / fetch / extract (§11.6–11.10) | `FetchExtractAgent(BaseAgent)` (httpx + trafilatura) |
| Full summary + score (§11.11) | `SummarizeArticlesAgent(BaseAgent)` fanning out per-article LLM calls |
| Scoring formula + selection (§11.12–11.13) | `RankSelectAgent(BaseAgent)` — pure Python, fully unit-tested |
| Daily synthesis (§11.14) | `LlmAgent` + `output_schema=DailyBrief` (one call per report) |
| Markdown render (§11.15) | `RenderReportAgent(BaseAgent)` — Jinja2, atomic write |
| State durability (deployed) | `PullStateAgent` / `PushStateAgent` — GCS object download/upload |

### Verified ADK facts (checked against `google.adk` source in the prior session)

- `SequentialAgent(sub_agents=[...])` runs `BaseAgent` instances in order. **Still true in 2.5.0,
  but the class is now decorated `@deprecated(...)` in favor of a new `Workflow` construct**
  (`.venv/lib/python3.12/site-packages/google/adk/agents/sequential_agent.py`, class docstring:
  "SequentialAgent is deprecated in favor of Workflow and will be removed in a future version.
  Workflow cannot yet be used as an LlmAgent sub-agent."). It still constructs and runs correctly
  — instantiating one only emits a `DeprecationWarning` (confirmed by direct construction against
  the installed package) — so this plan keeps `SequentialAgent` through M6/M7 rather than adopting
  `Workflow` now: the deprecation notice itself says `Workflow` can't yet host an `LlmAgent`
  sub-agent, which this architecture needs (§3's `classify_agent`/`synthesize_agent` are
  `LlmAgent`s sitting directly in the sequence). Revisit if a future `google-adk` release removes
  `SequentialAgent` outright.
- Custom code steps subclass `BaseAgent` and override `_run_async_impl(ctx)`. Confirmed:
  `google/adk/agents/base_agent.py` — `class BaseAgent(BaseNode, abc.ABC)` (line 93), base
  `_run_async_impl` raises `NotImplementedError` (line ~382) so subclasses must override it.
- `LlmAgent` supports `output_schema` **and** `output_key`. Confirmed in
  `google/adk/agents/llm_agent.py`: `output_schema: Optional[SchemaType] = None` (line 383),
  `output_key: Optional[str] = None` (line 398); `include_contents: Literal['default', 'none']`
  (line 371) is also confirmed present and works as described in §3's architecture rule 4.
- `LiteLlm(model="openai/...")` exists in `google.adk.models.lite_llm` — confirmed,
  `class LiteLlm(BaseLlm)` at line 2659 *(no longer used in the deployed path after the Gemini
  decision; Gemini is addressed by plain model string)*.
- Deploy via `adk deploy agent_engine` (CLI) / `vertexai.agent_engines.AdkApp(agent=...)` +
  `agent_engines.create(...)`. Confirmed: `google/adk/cli/cli_tools_click.py:2269` registers
  `@deploy.command("agent_engine")`, backed by `to_agent_engine(...)` in
  `google/adk/cli/cli_deploy.py` (line 851); `vertexai/agent_engines/templates/adk.py` defines
  `class AdkApp` (line 661) with an `enable_tracing: Optional[bool] = None` constructor parameter
  (line 673); `vertexai/agent_engines/__init__.py` defines `def create(...)` (line 66).

*Re-verified against the pinned `google-adk==2.5.0` (`.venv/lib/python3.12/site-packages/google/adk/`)
on 2026-07-25 (M1). All facts held except `SequentialAgent`'s deprecation, noted above.*

---

## 4. Running the whole pipeline inside Agent Engine — frictions and their resolutions

Agent Engine's runtime is **ephemeral and request-scoped**, which collides with a stateful,
multi-minute batch job that shells out to a Go binary. M0 validates each of these before the
M-series builds on them:

1. **BlogWatcher subprocess (highest unknown).** Can a `GOOS=linux GOARCH=amd64` build of the
   pinned binary be bundled (via `extra_packages`) and `exec`'d at runtime (exec bit may need
   restoring with `chmod` on startup)? M0 proves this. **Fallback (decided):** Python
   feed-scanning with `feedparser` behind the same adapter interface; BlogWatcher remains the
   local-dev path. The adapter boundary (`blogwatcher/`) is designed so the swap touches nothing
   downstream.

2. **Persistence (decided): GCS-synced SQLite.** `PullStateAgent` downloads both `.db` files from
   a bucket to `/tmp` at run start; `PushStateAgent` uploads them (and the rendered report) at run
   end. Safe because exactly one scheduled run writes per day; keeps local and deployed code paths
   identical (local mode skips the sync). Cross-run dedup and resumability (spec §11.5, §15.4)
   hold from the first deploy. Upload is last-step and atomic-ish (upload to temp object, then
   copy over) so a mid-run crash leaves the previous day's state intact.

3. **Duration / fan-out.** Heavy concurrent fetching for minutes may bump Agent Engine invocation
   limits. M0 measures a realistic run against the documented/observed request timeout; keep
   `fetch_concurrency` bounded (spec §7.2, §18). If a full run can't fit one invocation, the seam
   is `PullState…PushState` around a resumable pipeline — a second invocation resumes.

4. **LLM reachability + credentials.** ~~OpenAI egress + Secret Manager key~~ — **validated in M0**
   (egress worked; `SecretRef` env var resolved; the only failure was OpenAI account quota), then
   superseded by the Gemini decision: the deployed pipeline calls Gemini on Vertex with the
   runtime service agent's ADC — no secret, no egress. M0 re-validates the LLM stage on Gemini
   (structured output + tracing) before closing.

Local development keeps SQLite on disk and the `cli.py` UX (`uv run blogbrief run`) for fast
iteration — the deterministic pipeline is fully testable without GCP.

---

## 5. Observability & eval (promoted from afterthought — a primary learning goal)

- **Tracing from M0:** deploy with tracing enabled (`AdkApp(enable_tracing=True)`); confirm stage
  spans appear in Cloud Trace. Every custom `BaseAgent` logs run-id-scoped start/end + counts
  (reuse `logging_config.py`), visible in Cloud Logging.
- **Run telemetry:** the `llm_calls` table (spec §9.2) is kept — latency, tokens, status per LLM
  call — giving a queryable local complement to Cloud Trace.
- **ADK eval (M7):** encode 3–5 golden classification/summarization cases as an ADK eval set and
  run `adk eval` against the classify stage; document what the tooling does and doesn't give us in
  `LEARNINGS.md`.
- **Redaction rules** (spec §16.3) apply to all logs and traces: no keys, no full article bodies.

---

## 6. Repository layout (target)

Existing files are marked **[have]**; new work **[new]**.

```
blogbrief/
├── IMPLEMENTATION_PLAN.md         [have, this file]
├── LEARNINGS.md                   [new] one entry per milestone
├── docs/blogbrief-technical-spec.md   [have] domain spec (orchestration superseded)
├── pyproject.toml                 [have→edit] add: google-adk (pinned), litellm, google-cloud-storage
├── config/sources.example.yaml    [new]
├── alembic/                       [have] migrations
├── src/blogbrief/
│   ├── config.py                  [have] Pydantic config + validation (reuse as-is)
│   ├── constants.py               [have] reuse
│   ├── errors.py                  [have] typed errors (reuse; add LLM/ADK categories)
│   ├── logging_config.py          [have] reuse
│   ├── db/{engine,models}.py      [have] SQLAlchemy domain models (spec §9) — reuse
│   ├── agent.py                   [new] root_agent = SequentialAgent(...)  (Engine entrypoint)
│   ├── sub_agents/                [new] custom BaseAgent stages + LlmAgent definitions
│   ├── prompts/                   [new] versioned LlmAgent instructions
│   ├── schemas.py                 [new] ArticleScore, ClassificationBatch, ArticleSummary, DailyBrief
│   ├── blogwatcher/               [new] subprocess client, schema check, read repo, reconcile (§8)
│   │                                    + fallback Python scanner behind the same interface
│   ├── content/                   [new] canonical_url, feeds, fetcher, completeness, extractor
│   ├── scoring/                   [new] formula.py, selector.py (§11.12–13) — pure, unit-tested
│   ├── storage/                   [new] gcs_state.py (pull/push SQLite + report objects)
│   └── cli.py                     [new] Typer: validate / sync / run / sources (local dev)
├── deployment/                    [new] Agent Engine deploy script, Secret Manager setup, scheduler
└── tests/{unit,integration,golden,fixtures}   [have dirs] FakeLlm, golden report, smoke ×2 (§21)
```

`cli.py` keeps the spec's local UX for iteration; `agent.py` is what deploys to Agent Engine.

---

## 7. Milestones

Each milestone leaves `main` runnable and tested, and **ends with a `LEARNINGS.md` entry**.

- **M0 — ADK/GCP spike (do first; in progress 2026-07-25).** Minimal `SequentialAgent` (one
  `BaseAgent` code step + one `LlmAgent`) deployed to Agent Engine with tracing enabled. Validate
  all four §4 frictions: (a) bundled linux/amd64 BlogWatcher binary execs; (b) GCS pull/push of a
  SQLite file from the runtime; (c) realistic-duration invocation vs timeout; (d) LLM stage —
  originally OpenAI egress + Secret Manager key (both validated), now re-run on Gemini per the
  provider decision. Confirm stage spans in Cloud Trace. Output: go/no-go note per friction in
  `LEARNINGS.md`.
- **M1 — Skeleton + config + models.** Add pinned ADK deps; wire `cli.py`; confirm existing
  `config.py`, `errors.py`, `db/models.py` build; first Alembic migration; `blogbrief validate`;
  re-verify §3 ADK facts against the pinned version.
- **M2 — BlogWatcher adapter.** Subprocess client, schema check, read repo, reconciliation + `sync`
  (`--dry-run`), real-binary fixtures (pin v0.0.3 / `60a413a`). Define the adapter interface the
  Python fallback would implement.
- **M3 — Candidate ingestion.** `BlogWatcherScanAgent` + `CandidateDiscoveryAgent`; first-run
  backfill vs incremental; idempotent upserts by canonical URL.
- **M4 — Content pipeline.** `FetchExtractAgent`: feed match, completeness heuristic, SSRF-guarded
  httpx fetch, trafilatura extraction, content hash + state transitions. Bodies to SQLite, never
  session state.
- **M5 — ADK LLM stages.** `schemas.py` wrapper models, versioned prompts, classify `LlmAgent`
  (batched), `SummarizeArticlesAgent` per-article fan-out, synthesis `LlmAgent`;
  `include_contents='none'`; a `FakeLlm` for tests, then real **Gemini on Vertex**; `llm_calls`
  telemetry rows.
- **M6 — Selection + report + assembly.** `scoring/` formula + deterministic selector (pure unit
  tests), `RenderReportAgent` (Jinja2, atomic, golden test), assemble `root_agent`, end-to-end
  smoke ×2 with `FakeLlm` (second run: zero duplicates).
- **M7 — Deploy + harden + eval. COMPLETE 2026-07-28.** `PullState`/`PushState` GCS agents,
  Agent Engine deploy from `deployment/`, Cloud Scheduler daily trigger (10:00 UTC = 06:00 US
  Eastern), report-to-GCS, ADK eval set for the classify stage, `LEARNINGS.md` writeup. Deployed
  after a two-failure shakedown (pickled-agent lessons — see the M7 LEARNINGS entry); two
  verification runs proved the pull→pipeline→push cycle and cross-run dedup in production. The
  scheduler then needed its own fix: it was posting a streaming `class_method` to the sync
  `:query` endpoint and 400ing silently. (Secret Manager plumbing no
  longer needed for the model after the Gemini decision.)

**First vertical slice** (spec §25): 5–10 sources, `FakeLlm`, local HTTP fixtures, the
`SequentialAgent` run **locally via `cli.py`**, producing one Markdown report deterministically —
before any Agent Engine deploy. M0 de-risks GCP in parallel; the two join at M7.

---

## 8. Remaining open items

M0 completed 2026-07-25 — all four §4 frictions GO (see `LEARNINGS.md` for verdicts and the
deploy/streaming gotchas). Still open:

- ~~Actual Agent Engine request-timeout behavior for a **multi-minute** run~~ — answered for
  the steady state 2026-07-28: incremental deployed runs are ~1–2 minutes and stream cleanly.
  A cloud cold-bootstrap-scale run (~12 min locally) remains untested; state-bucket seeding
  makes it a non-path.
- Gemini 3.x access for this project (404 in all endpoints as of 2026-07-25; re-checked
  2026-07-27 via `countTokens` probes — five 3.x ID spellings, `us-central1` + `global`, all 404,
  no 403s so not an allowlist gate; running `gemini-2.5-pro` until the frontier tier unlocks —
  check Model Garden periodically).
- ~~Cloud Scheduler daily trigger (M7)~~ — live 2026-07-28, 10:00 UTC daily (= 06:00 US Eastern;
  fixed the same day after its first fire 400ed). **Agent Engine idle-cost verification in
  Billing** still open: check 24–48h after deploy and after the first scheduled week.
- Sweep spike engines + staging bucket after M0 teardown. The failed first M7 engine was
  deleted before the redeploy; `agent_engines.list()` (runbook §10) is the orphan check.

### Enhancement requests (2026-07-28) — REQUESTED, NOT PLANNED

Three asks from the owner after the first week of live operation. None is started; each is
being scoped separately before any is committed to a milestone.

- **M8 candidate — cheaper local runs via a non-Gemini provider.** Local development runs
  should not bill Vertex tokens. The requested route is the embedded **Codex SDK** authenticated
  by **OAuth against an existing ChatGPT Plus subscription**. Open question to settle *first*,
  because it gates everything else: a ChatGPT Plus subscription is a consumer product and does
  not include API access; the Codex SDK inherits a ChatGPT sign-in, but driving a content
  pipeline through it is a coding-agent subscription used as a general LLM API, which is
  plausibly outside OpenAI's terms. Scope must cover the ToS question, and price the
  alternatives (OpenAI pay-as-you-go, a local model via Ollama, or simply Gemini Flash for
  local runs) against the actual saving — measured local runs cost roughly $0.15–0.50 each,
  so the ceiling on this is low and the effort budget should reflect that. The provider seam
  itself is real work regardless of which backend wins: `llm.provider` is `google` everywhere
  and the ADK `LlmAgent`s bind Gemini directly.
- **M8 candidate — three runs a week instead of daily.** Monday and Friday mornings, plus
  Sunday night. Two consequences that make this more than a cron edit. (1) **Report-date
  collision**: the report filename is "today in UTC", and Sunday night US Eastern is already
  Monday in UTC — a Sunday-night run and the Monday-morning run would write the *same* report
  object, the second overwriting the first. (2) **Backlog size**: 3×/week means up to
  72-hour gaps, so each run classifies and summarizes a much larger batch than the ~1–2 minute
  incremental runs measured so far, which is the first real load test of the 1800s Cloud
  Scheduler attempt deadline. The `max_article_age_days: 7` freshness gate and the word budget
  may also need retuning for a larger candidate pool.
- **M8 candidate — deliver the report to Telegram.** Push the finished brief to the owner's
  Telegram via a bot. New terminal delivery stage after render, a bot token to hold as a
  secret, and a formatting problem: reports run ~1600 words (well past Telegram's 4096-character
  message limit), so this needs message splitting, or sending the report as a document, or a
  short digest message linking to the full report.

### Product feedback from first real reports (2026-07-27) — DELIVERED

Editorial direction from reviewing the first live reports; both change selection/synthesis
semantics and should be designed deliberately, not patched in passing. Both are implemented —
see the "Editorial rework" subsection of LEARNINGS' M6 entry for what shipped and why, including
the one open item: neither new prompt version has been run against a real model yet.

- **Selection must prefer recent articles.** A test report surfaced an article nearly a month
  old. Ingestion is bounded (`initial_backfill_days`, discovered-since-last-run), but selection
  has no freshness cutoff — every `summarized` article stays in the pool indefinitely, and
  `published_at` is only a tie-breaker. The report's purpose is keeping the reader current on
  latest developments, so selection needs its own recency gate (e.g. an editorial
  `max_article_age_days` eligibility filter, or strong recency weighting in ranking).
- **More articles, denser format.** 4 articles per report is too few. Select a substantially
  larger set and render bullet-point summaries — less verbose prose, more information density.
  The reader follows the link when they want depth. Touches editorial config (article cap /
  word budget / per-article allocation), the synthesis prompt (daily-synthesis prompt version
  bump), and the report template.
