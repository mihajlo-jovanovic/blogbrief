"""Session-state keys shared by the ADK stages (IMPLEMENTATION_PLAN §3).

The names are the plan's. Every value stored under them is a small scalar,
a list of IDs, or a flat summary dict -- never article text (plan §3 rule 3).
"""

from __future__ import annotations

# Set by the caller that creates the `runs` row (spec 11.1 step 7); read by
# every stage. In M6 `blogbrief run` seeds it as the session's initial state.
RUN_ID = "run_id"

# Written by `BlogWatcherScanAgent`: BlogWatcher's own article row IDs, the
# handles the discovery stage re-reads from `blogwatcher.db` (spec 8.3).
CANDIDATE_IDS = "candidate_ids"

# Written by `CandidateDiscoveryAgent`: BlogBrief `articles.id` values for
# the rows persisted this run (spec 11.5), which the classification stage
# consumes in M5.
TO_CLASSIFY_IDS = "to_classify_ids"

# Written by `ClassifyPreviewsAgent`: BlogBrief `articles.id` values that spec
# 11.8's fetch rule admitted, i.e. the articles now `prefiltered`. This is what
# `FetchExtractAgent` consumes once the classify stage sits ahead of it (its
# `input_key` constructor argument); the articles it rejected are `irrelevant`
# and appear in no list.
TO_FETCH_IDS = "to_fetch_ids"

# Written by `FetchExtractAgent`: BlogBrief `articles.id` values that reached
# `fetched` this run (spec 11.9-11.10) and therefore have a body in SQLite for
# the summarization stage to read. IDs only -- the bodies never enter session
# state (plan §3 rule 3).
FETCHED_IDS = "fetched_ids"

# Written by `SummarizeArticlesAgent`: BlogBrief `articles.id` values that
# reached `summarized` this run (spec 11.11) and therefore have a row in
# `article_summaries`. The summaries themselves stay in SQLite.
SUMMARY_IDS = "summary_ids"

# Written by `RankSelectAgent` (spec 11.12-11.13): the selected article IDs, in
# spec 11.13's rank order, which the synthesis stage must use and only use
# (spec 11.14) and which the renderer places into the report. The synthesis
# stage still falls back to `summary_ids` when this key is absent, which is how
# it can be driven on its own.
SELECTED_IDS = "selected_ids"

# Written by `RenderReportAgent`: the path of the Markdown file it wrote
# (spec 11.15). A filesystem path, not article content -- what `blogbrief run`
# prints and what M7's `PushStateAgent` will upload.
REPORT_PATH = "report_path"

# Flat summaries for observability (plan §5) and for LLM stages that render
# state placeholders into instructions.
SCAN = "scan"
DISCOVERY = "discovery"
FETCH = "fetch"
SUMMARIZATION = "summarization"
SELECTION = "selection"
REPORT = "report"

# `output_key` of the two plan §3 LLM stages. `SCORES` holds the classification
# stage's flat count summary rather than the raw scores: the scores themselves
# are rows in `article_scores`, and session state carries no payloads (plan §3
# rule 3). `BRIEF` holds the validated `schemas.DailyBrief` as a dict -- the
# one structured LLM output that has to travel between stages, because M6's
# renderer consumes it directly.
SCORES = "scores"
BRIEF = "brief"

# ISO-8601 timestamp of when this run's BlogWatcher scan began. Spec 11.4
# needs it to decide which undated articles were "discovered during the
# current run".
SCAN_STARTED_AT = "scan_started_at"

# Written by M7's `SyncSourcesAgent` (spec 11.2): a flat count summary of the
# source reconciliation the deployed pipeline has to do for itself, because it
# has no CLI in front of it. Absent locally, where `blogbrief run` syncs before
# the pipeline starts.
SOURCE_SYNC = "source_sync"

# Written by M7's `PullStateAgent` / `PushStateAgent` (plan §4.2): flat count
# summaries of the GCS exchange. Both keys are absent in local mode, where the
# stages are never constructed.
STATE_PULL = "state_pull"
STATE_PUSH = "state_push"

# Optional per-invocation overrides of `blogbrief run`'s flags (spec 14.3).
# Present so one assembled `root_agent` can serve differently-flagged runs.
FORCE = "force"
SINCE = "since"
