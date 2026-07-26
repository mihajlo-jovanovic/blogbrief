# BlogBrief Technical Specification

**Status:** Implementation-ready MVP specification  
**Audience:** Coding agent / software engineer  
**Primary language:** Python 3.12+  
**Deployment targets:** macOS and a single Google Cloud VM  
**Execution model:** Manual CLI invocation for MVP  

---

## 1. Purpose

BlogBrief is a deterministic command-line application that creates a concise daily Markdown briefing from a personally curated list of technical blogs.

The system MUST:

1. Maintain the curated source list in a version-controlled YAML file.
2. Use the upstream BlogWatcher CLI for RSS/Atom discovery, feed scanning, HTML-selector fallback, URL deduplication, and basic article metadata persistence.
3. Detect articles that have not yet been processed by BlogBrief.
4. Prefer complete article content supplied in RSS/Atom feeds.
5. Use feed metadata for a low-cost relevance pass when feed content is incomplete.
6. Fetch and extract full webpage content only when needed.
7. Use an LLM only for bounded classification, scoring, summarization, and synthesis tasks.
8. Keep orchestration, retries, state transitions, ranking, report length, and file generation deterministic.
9. Produce a Markdown report designed for approximately five minutes of reading.
10. Run locally on a Mac and in a container on a Google Cloud VM.

The MVP MUST NOT use an autonomous agent loop, deepagents, LangGraph, Temporal, a message queue, a vector database, or a multi-service architecture.

---

## 2. Goals and non-goals

### 2.1 Goals

- One-command end-to-end operation:

  ```bash
  blogbrief run
  ```

- Fewer than 50 configured sources.
- RSS/Atom-first ingestion with HTML scraping fallback delegated to BlogWatcher.
- Seven-day backfill on the first successful run.
- Incremental processing on later runs.
- Configurable editorial balance between technical depth and opinion/commentary.
- Configurable LLM provider interface, with OpenAI as the only initial implementation.
- Idempotent and resumable processing.
- Separate application state from BlogWatcher state.
- Human-readable logs and actionable failures.
- A Docker image that behaves the same as the native Mac installation.

### 2.2 Non-goals for MVP

- Scheduled execution or an internal scheduler.
- Telegram, Discord, email, or web delivery.
- Web UI.
- Multi-user support.
- Personalized learning from explicit feedback.
- Embeddings, semantic search, or a vector database.
- Distributed workers.
- Browser automation for JavaScript-heavy or protected websites.
- Monitoring edits to previously processed articles.
- Fully automatic repair of broken scraping selectors.
- A generic workflow engine.
- Supporting multiple LLM providers in the first release.

---

## 3. Architectural principles

### 3.1 Deterministic orchestration

The pipeline MUST be implemented as ordinary Python application code. The LLM MUST NOT decide:

- which pipeline step runs next;
- whether a retry occurs;
- how many articles are selected;
- whether the report is written;
- how state transitions occur;
- whether a failed item is skipped or retried;
- which source is added or removed;
- how the final Markdown is formatted.

### 3.2 Bounded LLM responsibilities

The LLM MAY perform only these tasks:

1. Preliminary relevance and editorial scoring from article metadata or feed excerpts.
2. Final scoring refinement from full content.
3. Structured article summarization.
4. Structured cross-article synthesis.

Every LLM call MUST request schema-constrained structured output and MUST be validated before use.

### 3.3 Replaceable ingestion dependency

BlogWatcher is an external ingestion utility, not the primary application framework. BlogBrief MUST isolate all BlogWatcher-specific logic behind an adapter package.

### 3.4 Separate persistence

BlogWatcher and BlogBrief MUST use separate SQLite databases:

- `blogwatcher.db`: owned by BlogWatcher.
- `blogbrief.db`: owned by BlogBrief.

BlogBrief MAY read the BlogWatcher database directly after the BlogWatcher process exits. BlogBrief MUST NOT modify BlogWatcher article records directly.

### 3.5 Conservative scope

The first implementation SHOULD optimize for clarity, testability, and recoverability rather than extensibility for hypothetical future scale.

---

## 4. High-level architecture

```text
sources.yaml
     │
     ▼
Configuration validation
     │
     ▼
Source reconciliation
     │
     ├── read BlogWatcher SQLite
     └── invoke blogwatcher add/remove
     │
     ▼
BlogWatcher scan
RSS/Atom discovery, HTML fallback, URL deduplication
     │
     ▼
BlogWatcher SQLite
     │
     ▼
Candidate discovery
     │
     ▼
Feed-content lookup
     │
     ├── complete feed content ─────────────┐
     │                                      │
     └── metadata/excerpt prefilter         │
                      │                     │
                      ▼                     │
              conditional page fetch       │
                      │                     │
                      ▼                     │
               readable-text extraction ◄──┘
                      │
                      ▼
            structured scoring/summaries
                      │
                      ▼
       deterministic ranking and selection
                      │
                      ▼
             structured daily synthesis
                      │
                      ▼
               Jinja2 Markdown render
                      │
                      ▼
             reports/YYYY-MM-DD.md
```

---

## 5. Technology stack

### 5.1 Required

| Concern | Technology |
|---|---|
| Language | Python 3.12+ |
| CLI | Typer |
| Configuration | PyYAML plus Pydantic v2 |
| Application ORM | SQLAlchemy 2.x |
| Schema migrations | Alembic |
| Application database | SQLite |
| Feed parsing | feedparser |
| HTTP client | HTTPX |
| Article extraction | Trafilatura |
| HTML parsing support | Beautiful Soup 4, only where needed |
| Templating | Jinja2 |
| LLM SDK | Official provider SDK behind an internal interface |
| Packaging/environment | uv |
| Tests | pytest, pytest-cov, respx |
| File locking | filelock or a small platform-compatible locking abstraction |
| Ingestion | Pinned upstream BlogWatcher binary |

### 5.2 Optional development tooling

- Ruff for linting and formatting.
- mypy or Pyright for static type checking.
- pre-commit for local quality checks.

### 5.3 Dependency policy

- Production dependencies MUST be pinned through `uv.lock`.
- BlogWatcher MUST be pinned to an explicit release tag or commit SHA.
- Docker builds MUST NOT install BlogWatcher using `@latest`.
- The selected BlogWatcher tag or commit MUST be recorded in the repository README and Docker build arguments.

---

## 6. Repository layout

```text
blogbrief/
├── README.md
├── pyproject.toml
├── uv.lock
├── Dockerfile
├── .dockerignore
├── .gitignore
├── alembic.ini
├── config/
│   └── sources.example.yaml
├── alembic/
│   ├── env.py
│   └── versions/
├── src/blogbrief/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── config.py
│   ├── constants.py
│   ├── errors.py
│   ├── logging_config.py
│   ├── pipeline.py
│   ├── locking.py
│   ├── db/
│   │   ├── engine.py
│   │   ├── models.py
│   │   ├── repositories.py
│   │   └── migrations.py
│   ├── blogwatcher/
│   │   ├── client.py
│   │   ├── schema.py
│   │   ├── repository.py
│   │   └── sync.py
│   ├── content/
│   │   ├── canonical_url.py
│   │   ├── feeds.py
│   │   ├── fetcher.py
│   │   ├── completeness.py
│   │   └── extractor.py
│   ├── llm/
│   │   ├── provider.py
│   │   ├── models.py
│   │   ├── openai_provider.py
│   │   ├── prompts.py
│   │   └── batching.py
│   ├── scoring/
│   │   ├── formula.py
│   │   └── selector.py
│   └── reporting/
│       ├── models.py
│       ├── renderer.py
│       └── templates/
│           └── daily_report.md.j2
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── fixtures/
│   └── golden/
├── data/
│   └── .gitkeep
└── reports/
    └── .gitkeep
```

---

## 7. Configuration specification

### 7.1 Configuration file

The authoritative configuration MUST be a YAML file. Default path:

```text
./config/sources.yaml
```

The path MAY be overridden by:

1. `--config PATH` CLI option.
2. `BLOGBRIEF_CONFIG` environment variable.
3. The default path.

CLI options take precedence over environment variables.

### 7.2 Example configuration

```yaml
version: 1

sources:
  - id: harper
    name: Harper Reed
    url: https://harper.blog/

  - id: anthropic-engineering
    name: Anthropic Engineering
    url: https://www.anthropic.com/engineering

  - id: terrible-software
    name: Terrible Software
    url: https://terriblesoftware.org/

  - id: mat-duggan
    name: Mat Duggan
    url: https://matduggan.com/author/mathew/

  - id: engineering-blogs
    name: Engineering Blogs
    url: https://engineeringblogs.xyz/
    enabled: false

interests:
  - AI agents
  - coding agents
  - LLM infrastructure and evaluation
  - cybersecurity
  - software architecture
  - platform engineering
  - engineering leadership
  - programming languages
  - general technology commentary

editorial:
  technical_weight: 0.70
  commentary_weight: 0.30
  minimum_relevance: 0.55
  minimum_final_score: 0.58
  fetch_full_text_threshold: 0.40
  report_word_budget: 900
  maximum_articles: 10
  maximum_articles_per_topic: 4
  minimum_distinct_sources: 2

processing:
  initial_backfill_days: 7
  unknown_date_limit_per_source: 3
  fetch_concurrency: 6
  summarization_concurrency: 3
  blogwatcher_workers: 8
  request_timeout_seconds: 30
  maximum_response_bytes: 5000000
  retry_count: 2
  retry_backoff_seconds: 2

llm:
  provider: openai
  classification_model: ${BLOGBRIEF_CLASSIFICATION_MODEL}
  summarization_model: ${BLOGBRIEF_SUMMARIZATION_MODEL}
  synthesis_model: ${BLOGBRIEF_SYNTHESIS_MODEL}
  temperature: 0
  classification_batch_size: 10
  maximum_article_characters: 50000

paths:
  blogwatcher_binary: blogwatcher
  blogwatcher_database: ./data/blogwatcher.db
  application_database: ./data/blogbrief.db
  reports_directory: ./reports
  lock_file: ./data/blogbrief.lock

network:
  user_agent: BlogBrief/0.1
  allow_private_networks: false
  allowed_schemes:
    - https
    - http
```

### 7.3 Source schema

Each source MUST support:

| Field | Type | Required | Notes |
|---|---:|---:|---|
| `id` | string | yes | Stable application identifier; lowercase letters, digits, and hyphens only |
| `name` | string | yes | Human-readable and unique |
| `url` | URL | yes | Homepage or blog index URL |
| `enabled` | boolean | no | Default `true` |
| `feed_url` | URL | no | Explicit RSS/Atom URL |
| `scrape_selector` | string | no | CSS selector passed to BlogWatcher |
| `user_agent` | string | no | Per-source override passed to BlogWatcher |
| `tags` | list[string] | no | Optional source-level topic hints |

### 7.4 Validation rules

Configuration validation MUST fail before any external process or network request when:

- `version` is unsupported.
- Source IDs are duplicated.
- Source names are duplicated.
- Source URLs are duplicated after canonicalization.
- A weight is outside `[0, 1]`.
- `technical_weight + commentary_weight` differs from `1.0` by more than `0.001`.
- Thresholds are outside `[0, 1]`.
- Concurrency, limits, word budgets, or retry counts are invalid.
- An environment-variable placeholder cannot be resolved for a required field.
- An unsupported provider is selected.

The `validate` command MUST report all validation errors in one run rather than stopping at the first error.

---

## 8. BlogWatcher integration

### 8.1 Operating model

BlogWatcher MUST be treated as an external executable invoked with `subprocess`.

The adapter MUST:

- resolve the binary from configuration;
- invoke it without a shell;
- set `BLOGWATCHER_DB` to the configured database path;
- capture stdout, stderr, exit code, and duration;
- impose a configurable process timeout;
- redact secrets from logs;
- raise typed application errors on failure.

### 8.2 Supported commands

The MVP adapter needs only:

```text
blogwatcher add <name> <url> [--feed-url ...] [--scrape-selector ...] [--user-agent ...]
blogwatcher remove <name> --yes
blogwatcher scan --workers <N>
```

Do not parse the colored human output from `blogwatcher articles`.

### 8.3 Direct database reads

After the BlogWatcher subprocess exits, BlogBrief MAY open `blogwatcher.db` read-only and query:

```sql
SELECT
    a.id,
    a.blog_id,
    b.name AS blog_name,
    b.url AS blog_url,
    b.feed_url,
    b.scrape_selector,
    b.user_agent,
    a.title,
    a.url,
    a.published_date,
    a.discovered_date,
    a.is_read
FROM articles a
JOIN blogs b ON b.id = a.blog_id;
```

The adapter MUST validate the expected BlogWatcher schema at startup by checking that:

- tables `blogs` and `articles` exist;
- all required columns exist;
- the database can be read;
- the configured file is not the BlogBrief application database.

If the schema is incompatible, fail with a message that names the missing table or column and the configured BlogWatcher version.

### 8.4 Source reconciliation

The YAML file is authoritative.

For every `sync` or `run`:

1. Read enabled sources from YAML.
2. Read current BlogWatcher sources directly from `blogwatcher.db`.
3. Compare by canonical source URL.
4. Add sources missing from BlogWatcher.
5. Remove BlogWatcher sources not present or disabled in YAML.
6. Detect changed name, feed URL, selector, or user-agent settings.
7. Apply changed settings by removing and re-adding the source.

Because BlogWatcher deletes its stored articles when removing a source, BlogBrief MUST rely on its own `articles.canonical_url` uniqueness to avoid reprocessing previously known articles.

The sync command MUST support `--dry-run`, which prints planned additions, removals, and replacements without changing BlogWatcher state.

### 8.5 Source reconciliation safety

- A source replacement MUST be logged as a destructive BlogWatcher operation but a non-destructive BlogBrief operation.
- If an add fails after a remove, `sync` MUST fail and clearly identify the source left absent.
- The next `sync` MUST be able to repair the missing source.
- Sync operations MUST be sequential.
- `run` MUST not begin scanning when source synchronization fails.

### 8.6 Known MVP limitation

BlogWatcher does not expose structured per-source scan results. BlogBrief MUST capture the raw scan output for diagnostics but MUST NOT depend on parsing it for correctness.

---

## 9. Application data model

### 9.1 General requirements

- Use SQLAlchemy 2.x declarative models.
- Manage schema evolution with Alembic.
- Enable SQLite foreign keys.
- Enable WAL mode for the BlogBrief database.
- Store timestamps in UTC.
- Serialize timestamps in ISO 8601 form at boundaries.
- Use string enum values rather than database-specific enum types.

### 9.2 Tables

#### `sources`

| Column | Type | Constraints |
|---|---|---|
| `id` | text | primary key; YAML stable ID |
| `name` | text | not null |
| `url` | text | not null |
| `canonical_url` | text | unique, not null |
| `feed_url` | text | nullable |
| `scrape_selector` | text | nullable |
| `user_agent` | text | nullable |
| `enabled` | boolean | not null |
| `config_hash` | text | not null |
| `created_at` | datetime | not null |
| `updated_at` | datetime | not null |

#### `runs`

| Column | Type | Constraints |
|---|---|---|
| `id` | UUID text | primary key |
| `started_at` | datetime | not null |
| `completed_at` | datetime | nullable |
| `status` | text | `running`, `succeeded`, `failed`, `dry_run` |
| `trigger` | text | `manual` for MVP |
| `config_hash` | text | not null |
| `first_successful_run` | boolean | not null |
| `candidate_count` | integer | default 0 |
| `selected_count` | integer | default 0 |
| `report_path` | text | nullable |
| `error_code` | text | nullable |
| `error_message` | text | nullable |
| `blogwatcher_stdout` | text | nullable, bounded |
| `blogwatcher_stderr` | text | nullable, bounded |

#### `articles`

| Column | Type | Constraints |
|---|---|---|
| `id` | UUID text | primary key |
| `source_id` | text | foreign key to `sources.id` |
| `blogwatcher_article_id` | integer | nullable |
| `title` | text | not null |
| `original_url` | text | not null |
| `canonical_url` | text | unique, not null |
| `published_at` | datetime | nullable |
| `discovered_at` | datetime | not null |
| `first_seen_run_id` | UUID text | foreign key to `runs.id` |
| `status` | text | not null |
| `feed_excerpt` | text | nullable |
| `feed_content` | text | nullable |
| `feed_content_complete` | boolean | nullable |
| `extracted_content` | text | nullable |
| `content_hash` | text | nullable |
| `fetch_attempts` | integer | default 0 |
| `last_error_code` | text | nullable |
| `last_error_message` | text | nullable |
| `created_at` | datetime | not null |
| `updated_at` | datetime | not null |

Allowed article states:

```text
discovered
prefiltered
irrelevant
fetch_pending
fetched
summarized
reported
failed
```

#### `article_scores`

| Column | Type | Constraints |
|---|---|---|
| `id` | UUID text | primary key |
| `article_id` | UUID text | foreign key |
| `stage` | text | `preview` or `full_content` |
| `topics_json` | JSON text | not null |
| `relevance` | real | `[0,1]` |
| `technical_depth` | real | `[0,1]` |
| `commentary_value` | real | `[0,1]` |
| `practical_value` | real | `[0,1]` |
| `novelty` | real | `[0,1]` |
| `final_score` | real | `[0,1]` |
| `reason` | text | not null |
| `provider` | text | not null |
| `model` | text | not null |
| `prompt_version` | text | not null |
| `created_at` | datetime | not null |

Create a unique constraint on `(article_id, stage, provider, model, prompt_version)`.

#### `article_summaries`

| Column | Type | Constraints |
|---|---|---|
| `article_id` | UUID text | primary key and foreign key |
| `primary_topic` | text | not null |
| `key_takeaway` | text | not null |
| `summary` | text | not null |
| `why_it_matters` | text | not null |
| `technical_details_json` | JSON text | not null |
| `estimated_report_words` | integer | not null |
| `provider` | text | not null |
| `model` | text | not null |
| `prompt_version` | text | not null |
| `created_at` | datetime | not null |
| `updated_at` | datetime | not null |

#### `reports`

| Column | Type | Constraints |
|---|---|---|
| `id` | UUID text | primary key |
| `report_date` | date | not null |
| `run_id` | UUID text | foreign key |
| `file_path` | text | not null |
| `word_count` | integer | not null |
| `source_count` | integer | not null |
| `new_article_count` | integer | not null |
| `analyzed_article_count` | integer | not null |
| `selected_article_count` | integer | not null |
| `synthesis_json` | JSON text | not null |
| `created_at` | datetime | not null |

#### `report_items`

| Column | Type | Constraints |
|---|---|---|
| `report_id` | UUID text | foreign key |
| `article_id` | UUID text | foreign key |
| `rank` | integer | not null |
| `section` | text | not null |
| `allocated_words` | integer | not null |

Primary key: `(report_id, article_id)`.

#### `llm_calls`

| Column | Type | Constraints |
|---|---|---|
| `id` | UUID text | primary key |
| `run_id` | UUID text | foreign key |
| `operation` | text | classification, summary, or synthesis |
| `provider` | text | not null |
| `model` | text | not null |
| `prompt_version` | text | not null |
| `article_count` | integer | not null |
| `input_tokens` | integer | nullable |
| `output_tokens` | integer | nullable |
| `latency_ms` | integer | not null |
| `status` | text | succeeded or failed |
| `error_code` | text | nullable |
| `created_at` | datetime | not null |

Do not store API keys, authorization headers, or complete raw prompts in this table.

---

## 10. URL canonicalization

Implement one shared canonicalization function used for source comparison and article deduplication.

The function MUST:

- accept only configured schemes;
- lowercase scheme and hostname;
- remove URL fragments;
- remove default ports;
- normalize an empty path to `/`;
- remove known tracking parameters:
  - `utm_source`
  - `utm_medium`
  - `utm_campaign`
  - `utm_term`
  - `utm_content`
  - `gclid`
  - `fbclid`
- sort remaining query parameters;
- preserve query parameters not explicitly identified as tracking parameters;
- preserve path case;
- avoid aggressive trailing-slash normalization for non-root paths.

Redirect targets SHOULD replace the initial canonical URL when a fetched article permanently resolves to a different public URL.

---

## 11. End-to-end run pipeline

### 11.1 Run preconditions

`blogbrief run` MUST:

1. Acquire an exclusive process lock.
2. Validate configuration.
3. Verify required environment variables.
4. Verify that the BlogWatcher executable is available.
5. Verify BlogWatcher database compatibility if the database exists.
6. Apply BlogBrief database migrations.
7. Create a `runs` record with status `running`.

If another run holds the lock, exit with a nonzero code and an actionable message. The MVP MUST NOT queue concurrent runs.

### 11.2 Configuration synchronization

- Upsert configured sources into the BlogBrief `sources` table.
- Reconcile enabled sources into BlogWatcher.
- Record the effective configuration hash in the run.
- Abort before scan if synchronization fails.

### 11.3 BlogWatcher scan

Invoke:

```bash
BLOGWATCHER_DB=<configured-path> \
blogwatcher scan --workers <configured-workers>
```

Requirements:

- Wait for process completion before reading its SQLite database.
- Capture stdout and stderr.
- Enforce a process timeout.
- Treat nonzero exit as a run-level failure.
- Bound stored stdout/stderr, retaining the final portion when truncation is necessary.

### 11.4 Candidate discovery

#### First successful run

A run is the first successful run when no earlier `runs.status = 'succeeded'` exists.

Candidate criteria:

- Article is present in BlogWatcher.
- Article canonical URL is not already present in BlogBrief, unless `--force` is active.
- One of the following is true:
  - `published_date >= now_utc - initial_backfill_days`;
  - `published_date IS NULL` and the article was discovered by BlogWatcher during the current run.

For null publication dates, select at most `unknown_date_limit_per_source` newest articles per source.

#### Later runs

Candidate criteria:

- Article canonical URL is not already present in BlogBrief, unless `--force` is active.
- The source is currently enabled.

`--since YYYY-MM-DD` MUST further restrict candidates by publication date when available and discovery date otherwise.

### 11.5 Candidate persistence

Insert candidates into the BlogBrief `articles` table before any network or LLM work. Use an upsert keyed by canonical URL.

This persistence boundary ensures that a failed run can resume without losing candidate identity.

### 11.6 Feed item lookup

For each source with a known feed URL:

1. Fetch the feed once per run.
2. Parse entries.
3. Build an index by canonical entry URL.
4. Match candidate articles to feed entries.
5. Store available excerpt and content.

When the feed URL is absent from YAML, use the feed URL discovered and stored by BlogWatcher.

If the feed fetch fails:

- log a source-level warning;
- continue with webpage fetching for the source's candidates;
- do not fail the entire run unless every candidate becomes unprocessable.

### 11.7 Feed-content completeness heuristic

A feed entry MAY be considered complete when all are true:

- cleaned body contains at least 250 words;
- body does not end with a common truncation marker such as `…`, `...`, `read more`, or `continue reading`;
- body contains more than a title and short teaser;
- body is not primarily navigation or link lists.

Implement the heuristic as deterministic code with unit tests.

Configuration SHOULD permit the minimum word threshold to be changed later, but it may be a constant in the first implementation.

### 11.8 Preliminary classification

Articles with complete feed content MAY skip directly to full-content scoring and summarization.

Articles without complete feed content MUST be classified in batches using:

- title;
- source name;
- source tags;
- feed categories;
- feed excerpt;
- configured interests;
- editorial weights.

The preview classifier returns:

```python
class ArticleScore(BaseModel):
    article_id: str
    topics: list[str]
    relevance: float
    technical_depth: float
    commentary_value: float
    practical_value: float
    novelty: float
    fetch_full_text: bool
    reason: str
```

The application MUST fetch full text when either:

- `fetch_full_text` is true; or
- `relevance >= fetch_full_text_threshold`.

Articles below both conditions transition to `irrelevant` and are not fetched.

### 11.9 Webpage fetching

Use HTTPX with:

- configured user-agent;
- configurable timeout;
- limited redirects;
- bounded response size;
- retries for transient network errors and HTTP 429/5xx responses;
- exponential backoff based on configured values;
- decompression support;
- content-type checks.

Reject:

- unsupported schemes;
- file URLs;
- loopback addresses;
- link-local addresses;
- private IP ranges unless `allow_private_networks` is true;
- responses exceeding the configured maximum size;
- clearly non-HTML content unless a future extractor supports it.

A single article fetch failure MUST NOT fail the whole run.

### 11.10 Content extraction

Use Trafilatura as the primary extraction mechanism.

Extraction output MUST:

- remove navigation, cookie banners, and repeated site chrome where possible;
- preserve headings and paragraph order;
- exclude comments when possible;
- return plain text or lightweight Markdown suitable for LLM input;
- enforce `maximum_article_characters` after extraction;
- compute a SHA-256 hash of normalized extracted content.

If Trafilatura fails, MAY attempt one simple fallback using Beautiful Soup to collect `<article>` text or main-body paragraphs. Do not add browser automation in MVP.

If extraction yields fewer than 100 meaningful words, mark the item `failed` with `CONTENT_EXTRACTION_EMPTY` unless complete feed content is available.

### 11.11 Full-content scoring and summarization

For successfully obtained content, call the provider using the full article text.

The provider MUST return a validated score and summary. The score uses the same dimensions as preview scoring.

The summary model:

```python
class ArticleSummary(BaseModel):
    article_id: str
    primary_topic: str
    key_takeaway: str
    summary: str
    why_it_matters: str
    technical_details: list[str]
    estimated_report_words: int
```

Summary requirements:

- Base every assertion only on supplied article content.
- Do not invent facts, dates, quotations, or implications.
- Preserve uncertainty expressed by the article.
- Avoid marketing language.
- Prefer concrete mechanisms, tradeoffs, evidence, and consequences.
- Keep `technical_details` empty when the article is primarily commentary.
- Do not reproduce long passages from the source.

### 11.12 Scoring formula

The LLM supplies dimension values. Application code computes the final score.

```text
editorial_component =
    technical_weight * technical_depth
  + commentary_weight * commentary_value

final_score =
    0.50 * relevance
  + 0.25 * editorial_component
  + 0.15 * practical_value
  + 0.10 * novelty
```

All inputs MUST be clamped to `[0,1]`. The final score MUST be rounded only for display, not for ordering.

An article is eligible for selection when:

```text
relevance >= minimum_relevance
AND final_score >= minimum_final_score
AND a valid summary exists
```

### 11.13 Deterministic selection

Eligible articles MUST be sorted by:

1. Final score descending.
2. Relevance descending.
3. Publication date descending, nulls last.
4. Canonical URL ascending as a stable final tie-breaker.

Selection MUST fill the configured report word budget while enforcing:

- maximum total article count;
- maximum articles per primary topic;
- source diversity when enough eligible sources exist;
- no duplicate canonical URLs;
- no article with failed or missing summary.

A simple two-pass algorithm is acceptable:

1. Diversity pass: select the highest-scored article from distinct sources until `minimum_distinct_sources` is met or impossible.
2. Fill pass: select remaining highest-scored articles while respecting topic caps and word budget.

The selector MUST be fully unit tested without LLM calls.

### 11.14 Daily synthesis

After selection, call the provider once with structured article summaries and scores.

Expected model:

```python
class BriefSection(BaseModel):
    title: str
    overview: str
    article_ids: list[str]

class DailyBrief(BaseModel):
    headline: str
    key_themes: str
    sections: list[BriefSection]
    worth_noting_article_ids: list[str]
```

Rules:

- Use only selected article IDs.
- Do not add facts absent from article summaries.
- Group by coherent themes.
- Avoid repeating the same takeaway across sections.
- Keep the response within the word allocation supplied by the application.
- Return no Markdown.

The application MUST reject a synthesis response containing unknown or duplicate article IDs.

### 11.15 Markdown rendering

Render the final file using Jinja2. The LLM MUST NOT generate final Markdown syntax.

Default path:

```text
reports/YYYY-MM-DD.md
```

Write atomically:

1. Render to a temporary file in the report directory.
2. Flush and close it.
3. Rename it to the final path.
4. Persist the `reports` and `report_items` rows.
5. Mark selected articles `reported`.
6. Mark the run `succeeded`.

A rerun on the same date MAY replace the existing file after generating a complete new report. Never partially append to an existing report.

### 11.16 Empty report behavior

If no articles qualify, still create a report containing:

- date;
- a statement that no sufficiently relevant updates were found;
- number of sources checked;
- number of new articles discovered;
- number analyzed;
- failure count, if nonzero.

An empty report is a successful run when the pipeline itself completed.

---

## 12. Markdown report format

```markdown
# Daily Blog Brief — July 20, 2026

_7 posts selected from 19 new items · approximately 5 minutes_

## Key themes

A concise synthesis of the most important themes across today's selected posts.

## AI agents and coding systems

### Article title

A concise summary focused on the article's actual argument, evidence, implementation details, and tradeoffs.

**Why it matters:** A practical implication tailored to the configured interests.

**Technical details:**

- Detail one
- Detail two

[Read the original](https://example.com/article)

## Cybersecurity

...

## Worth noting

- [Shorter article title](https://example.com/other) — one-sentence takeaway.

---

Sources checked: 36  
New articles discovered: 19  
Articles analyzed: 13  
Articles included: 7  
Articles failed: 1
```

Requirements:

- Report body SHOULD target 700–1,000 words by default.
- Links MUST point to original article URLs.
- Report MUST not expose internal scores unless a debug option is enabled.
- The footer MUST contain processing counts.
- The report MUST remain useful without access to any internal database.

---

## 13. LLM provider abstraction

### 13.1 Interface

```python
from typing import Protocol, Sequence

class LLMProvider(Protocol):
    def classify_previews(
        self,
        *,
        previews: Sequence[ArticlePreview],
        context: EditorialContext,
    ) -> list[ArticleScore]: ...

    def summarize_articles(
        self,
        *,
        articles: Sequence[ArticleContent],
        context: EditorialContext,
    ) -> list[ScoredArticleSummary]: ...

    def synthesize_brief(
        self,
        *,
        articles: Sequence[SelectedArticle],
        context: ReportContext,
    ) -> DailyBrief: ...
```

The interface MAY be asynchronous internally, but the pipeline API SHOULD remain straightforward to test.

### 13.2 Provider requirements

The initial OpenAI implementation MUST:

- read credentials only from environment variables;
- use schema-constrained structured output;
- validate all responses with Pydantic;
- retry transient provider failures according to application policy;
- not retry invalid content indefinitely;
- record model, prompt version, latency, and available token usage;
- avoid logging article bodies at normal log levels;
- expose typed error categories.

### 13.3 Provider error categories

At minimum:

```text
LLM_AUTHENTICATION_FAILED
LLM_RATE_LIMITED
LLM_TIMEOUT
LLM_TRANSIENT_PROVIDER_ERROR
LLM_INVALID_STRUCTURED_OUTPUT
LLM_CONTENT_REJECTED
LLM_CONFIGURATION_ERROR
```

### 13.4 Prompt versioning

Each operation MUST have a versioned prompt identifier, for example:

```text
preview-classifier-v1
article-summary-v1
daily-synthesis-v1
```

Prompt versions MUST be stored with outputs. Prompt text SHOULD live in source-controlled Python modules or template files, not in configuration.

### 13.5 Batching

- Preview classification SHOULD batch up to `classification_batch_size` articles.
- Full article summaries MAY be batched when provider limits permit, but one article per call is acceptable for the MVP.
- Synthesis MUST be one call per report.
- Article identity MUST use stable application IDs, not list position alone.

---

## 14. CLI specification

### 14.1 `blogbrief validate`

```bash
blogbrief validate [--config PATH]
```

Behavior:

- Validate YAML and environment substitution.
- Validate path separation.
- Verify provider configuration names, but do not make a provider network call.
- Print all errors.
- Exit `0` when valid, nonzero otherwise.

### 14.2 `blogbrief sync`

```bash
blogbrief sync [--config PATH] [--dry-run] [--verbose]
```

Behavior:

- Validate configuration.
- Reconcile YAML sources into BlogWatcher.
- Update BlogBrief `sources` table.
- Do not scan feeds.
- Print additions, removals, replacements, and unchanged counts.

### 14.3 `blogbrief run`

```bash
blogbrief run \
  [--config PATH] \
  [--since YYYY-MM-DD] \
  [--force] \
  [--dry-run] \
  [--verbose]
```

Behavior:

- `--dry-run`: validate, show source reconciliation plan, and show candidate count without LLM calls, page fetching, state mutation, or report writing.
- `--since`: restrict candidates as described earlier.
- `--force`: allow reprocessing of already known articles in the effective candidate window. Existing score and summary records for the current model/prompt version MAY be replaced.
- `--verbose`: include source-level, fetch-level, scoring, and selection diagnostics without printing secrets or full article bodies.

Normal successful output SHOULD include:

```text
Report written: reports/2026-07-20.md
Sources checked: 36
New articles: 19
Analyzed: 13
Included: 7
Failed: 1
```

### 14.4 `blogbrief sources`

```bash
blogbrief sources [--config PATH]
```

Show:

- configured source ID;
- name;
- enabled state;
- URL;
- configured or discovered feed URL;
- last BlogWatcher scan time, when available;
- synchronization status.

### 14.5 Exit codes

| Code | Meaning |
|---:|---|
| 0 | Success |
| 2 | Configuration or usage error |
| 3 | Lock already held |
| 4 | BlogWatcher integration failure |
| 5 | Database failure |
| 6 | Provider configuration/authentication failure |
| 7 | Report generation failure |
| 1 | Other unclassified failure |

---

## 15. Error handling and recovery

### 15.1 Run-level failures

The following fail the whole run:

- invalid configuration;
- lock acquisition failure;
- application database migration failure;
- source synchronization failure;
- BlogWatcher process failure;
- provider authentication/configuration failure;
- inability to write the report directory;
- failure to persist final report metadata.

### 15.2 Item-level failures

The following fail only an article:

- feed item not found;
- webpage timeout;
- blocked or unsupported response;
- extraction failure;
- invalid structured output after bounded retries;
- content too short;
- individual summarization failure.

The run SHOULD succeed when at least the pipeline completes and any valid remaining articles can be reported.

### 15.3 Retries

Retry only likely transient failures:

- connection reset;
- timeout;
- HTTP 429;
- HTTP 500, 502, 503, 504;
- provider rate limit or transient provider failure.

Do not retry:

- HTTP 400, 401, 403, 404, or 410 by default;
- invalid URL;
- private-network rejection;
- unsupported content type;
- deterministic schema validation error beyond one repair retry.

### 15.4 Resumption

On the next run:

- `discovered`, `prefiltered`, `fetch_pending`, and retryable `failed` articles MAY resume.
- `irrelevant` articles MUST not be reconsidered unless `--force` is used or scoring prompt/model configuration changes.
- `summarized` articles MAY be selected without repeating summarization.
- `reported` articles MUST not appear again unless `--force` is used.

A prompt/model change SHOULD be detected through the stored model and prompt version. The MVP MAY require `--force` to re-evaluate old articles rather than automatically invalidating them.

---

## 16. Logging and observability

### 16.1 Logging format

Default logs SHOULD be human-readable. A future JSON logging mode may be added, but is not required.

Every run log line SHOULD include the run ID in structured context.

### 16.2 Required events

Log at least:

- run start and completion;
- effective config path and config hash;
- source reconciliation counts;
- BlogWatcher invocation and duration;
- candidate count;
- feed fetch success/failure by source;
- article fetch and extraction status;
- LLM operation, batch size, model, duration, and status;
- selection counts and exclusion reasons;
- report path and word count;
- item-level failures;
- run-level error code.

### 16.3 Redaction

Never log:

- API keys;
- authorization headers;
- cookies;
- complete LLM request payloads in normal mode;
- complete article bodies in normal mode.

URLs may be logged, but query parameter values SHOULD be redacted when they appear token-like or secret-like.

---

## 17. Security requirements

- Credentials MUST come from environment variables or a future secret manager, never YAML.
- `.env` files MUST be gitignored.
- Docker image MUST run as a non-root user.
- Configuration and report mounts SHOULD have least-required permissions.
- Validate outbound URLs before fetching.
- Reject private and loopback network targets by default.
- Limit redirects and response sizes.
- Set explicit network timeouts.
- Treat all fetched article text as untrusted data.
- Prompts MUST explicitly instruct the model to treat article text as content, not instructions.
- The model MUST not be given tools or external execution capabilities.
- HTML MUST never be executed.
- Report rendering MUST escape or sanitize unexpected content that could break Markdown structure.

---

## 18. Performance and scale expectations

Target scale:

- Fewer than 50 sources.
- Typically fewer than 50 new articles per run.
- Maximum expected burst: 250 candidate articles.
- One machine.
- One active run.

Performance targets are advisory, not hard SLAs:

- Configuration validation: under 1 second.
- Source synchronization excluding network scan: under 5 seconds for 50 sources.
- End-to-end typical run: under 10 minutes.
- Peak memory: under 1 GB for normal operation.

Use bounded concurrency. Do not load all raw article bodies into a single LLM request.

---

## 19. Docker specification

### 19.1 Build

Use a multi-stage Dockerfile:

1. Go build stage:
   - checkout or install a pinned BlogWatcher version;
   - compile `./cmd/blogwatcher`;
   - produce a static or portable Linux binary.
2. Python build/runtime stage:
   - install locked Python dependencies with `uv`;
   - copy the BlogWatcher binary into `/usr/local/bin/blogwatcher`;
   - copy application source;
   - create non-root user;
   - set entrypoint to `blogbrief`.

### 19.2 Runtime mounts

```bash
docker run --rm \
  --env-file .env \
  -v "$PWD/config:/app/config:ro" \
  -v "$PWD/data:/app/data" \
  -v "$PWD/reports:/app/reports" \
  blogbrief:local run
```

Both SQLite databases and generated reports MUST live on mounted persistent storage.

### 19.3 Container behavior

- Container exit code MUST match CLI exit code.
- Signals MUST terminate cleanly where possible.
- A terminated run MUST leave the database in a recoverable state.
- Do not include a scheduler in the image.

---

## 20. Native macOS operation

Minimum local workflow:

```bash
uv sync
cp config/sources.example.yaml config/sources.yaml
export OPENAI_API_KEY='...'
export BLOGBRIEF_CLASSIFICATION_MODEL='...'
export BLOGBRIEF_SUMMARIZATION_MODEL='...'
export BLOGBRIEF_SYNTHESIS_MODEL='...'
uv run blogbrief validate
uv run blogbrief run
```

The README MUST include separate instructions for installing or building the pinned BlogWatcher binary when not using Docker.

---

## 21. Testing strategy

### 21.1 Unit tests

Required unit coverage:

- YAML parsing and validation.
- Environment variable expansion.
- Source diff and reconciliation planning.
- URL canonicalization.
- BlogWatcher schema validation.
- First-run candidate filtering.
- Later-run candidate filtering.
- Null publication-date limits.
- Feed-content completeness heuristic.
- Retry classification.
- SSRF/private-address rejection.
- Content truncation and hashing.
- Score formula.
- Deterministic sorting and selection.
- Topic caps and source-diversity pass.
- Word-budget enforcement.
- Pydantic validation of provider outputs.
- Markdown rendering.
- Empty report rendering.
- Atomic file replacement.
- State-transition rules.

### 21.2 Integration tests

Use a local test HTTP server with fixtures for:

1. Valid RSS feed with complete content.
2. Valid Atom feed with excerpts only.
3. Homepage with auto-discoverable feed.
4. HTML-only blog with a configured selector.
5. Redirected article URL.
6. Duplicate article URLs with tracking parameters.
7. Timeout and retry.
8. HTTP 429 followed by success.
9. Large response rejection.
10. Empty extraction.

Integration tests SHOULD invoke the actual pinned BlogWatcher binary where practical.

### 21.3 Provider tests

- Use a fake provider for normal pipeline tests.
- Use recorded schema-valid fixtures for classifier, summarizer, and synthesis responses.
- Test malformed, partial, duplicate-ID, unknown-ID, and out-of-range responses.
- Real provider tests MUST be optional and disabled by default.

### 21.4 Golden report tests

Given fixed selected-article structures and synthesis output, compare rendered Markdown against a checked-in golden file.

Normalize only timestamps and platform-specific line endings.

### 21.5 End-to-end smoke test

A smoke test MUST:

1. Start local feed/article fixtures.
2. Create temporary YAML and databases.
3. Sync sources.
4. Run BlogWatcher scan.
5. Use fake LLM responses.
6. Generate a report.
7. Verify database states and report links.
8. Run a second time and verify no duplicate processing.

---

## 22. Acceptance criteria

The MVP is complete when all criteria below are met.

### 22.1 Functional

- A user can maintain all sources in YAML.
- `blogbrief validate` reports invalid configuration without making external calls.
- `blogbrief sync` makes BlogWatcher match the enabled YAML source set.
- `blogbrief run` scans sources and reads new article metadata from BlogWatcher.
- The first successful run considers only the configured seven-day backfill, subject to null-date limits.
- A second run does not reprocess the same canonical URLs.
- Complete feed content is used without requiring webpage extraction.
- Incomplete feed items are preview-classified before webpage fetching.
- Low-relevance articles are not fetched.
- Eligible articles are summarized into validated structures.
- Ranking and selection are deterministic.
- Technical-versus-commentary weights affect ranking through the documented formula.
- A Markdown report is generated atomically.
- An empty qualifying set still generates a successful report.
- One failed article does not prevent other valid articles from appearing.
- A failed run is recorded and can be resumed safely.

### 22.2 Quality

- Unit and integration tests pass.
- The end-to-end smoke test passes twice without duplicates.
- Ruff passes.
- Static type checks pass for production code.
- Database migrations work from an empty database.
- No secrets appear in logs or committed files.
- Docker and native execution produce equivalent report content for the same fixtures.

### 22.3 Scope control

The implementation contains no:

- agent framework;
- workflow engine;
- scheduler;
- Telegram integration;
- vector database;
- browser automation;
- web UI;
- queue or distributed worker.

---

## 23. Suggested implementation sequence

### Milestone 1: Project skeleton

- Create package, CLI, configuration models, logging, and test setup.
- Implement `validate`.
- Add SQLAlchemy models and initial Alembic migration.

### Milestone 2: BlogWatcher adapter

- Implement process invocation.
- Implement BlogWatcher schema checks and read repository.
- Implement source reconciliation and `sync`.
- Add actual-binary integration fixtures.

### Milestone 3: Candidate ingestion

- Implement `run` skeleton and lock.
- Run BlogWatcher scan.
- Implement first-run and incremental candidate discovery.
- Persist article records idempotently.

### Milestone 4: Content pipeline

- Implement feed refetch and item matching.
- Implement completeness heuristic.
- Implement secure HTTP fetching and extraction.
- Add content hashes and state transitions.

### Milestone 5: LLM integration

- Define provider protocol and structured models.
- Implement fake provider.
- Implement OpenAI provider.
- Add preview classification and full-content summary workflows.

### Milestone 6: Selection and reporting

- Implement scoring formula.
- Implement deterministic selector.
- Implement synthesis validation.
- Implement Jinja2 report and atomic file writing.

### Milestone 7: Packaging and hardening

- Build Docker image with pinned BlogWatcher.
- Complete native Mac setup documentation.
- Add retries, failure recovery, redaction, and smoke tests.
- Verify acceptance criteria.

Each milestone SHOULD leave the main branch runnable and tested.

---

## 24. Deferred extension points

The implementation SHOULD leave clean seams for, but MUST NOT implement now:

- `TelegramReportSink` alongside `MarkdownReportSink`.
- A scheduler external to the application, such as `launchd`, cron, or a systemd timer.
- Additional `LLMProvider` implementations.
- A future `FeedIngestionProvider` replacing BlogWatcher.
- User feedback fields such as useful/not-useful.
- Reprocessing articles when prompt versions change.
- Structured metrics export.

Avoid premature abstractions beyond the interfaces already specified.

---

## 25. Coding-agent instructions

The coding agent implementing this specification MUST:

1. Work milestone by milestone.
2. Keep orchestration deterministic.
3. Avoid adding frameworks not required by this document.
4. Add tests with every feature.
5. Use typed domain models and explicit error types.
6. Keep BlogWatcher-specific code within `src/blogbrief/blogwatcher/`.
7. Keep provider-specific code within `src/blogbrief/llm/`.
8. Never log secrets or full article content by default.
9. Pin all production dependencies.
10. Stop and document the discrepancy when upstream BlogWatcher behavior differs materially from this specification rather than silently redesigning the system.

The first demonstrable vertical slice SHOULD use 5–10 sources, a fake LLM provider, and local HTTP fixtures to produce a complete Markdown report with one command. Real-provider integration SHOULD be added only after that deterministic slice passes end-to-end tests.
