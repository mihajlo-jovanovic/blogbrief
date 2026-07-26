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

# Written by `FetchExtractAgent`: BlogBrief `articles.id` values that reached
# `fetched` this run (spec 11.9-11.10) and therefore have a body in SQLite for
# the summarization stage (M5) to read. IDs only -- the bodies never enter
# session state (plan §3 rule 3).
FETCHED_IDS = "fetched_ids"

# Flat summaries for observability (plan §5) and for LLM stages that render
# state placeholders into instructions.
SCAN = "scan"
DISCOVERY = "discovery"
FETCH = "fetch"

# ISO-8601 timestamp of when this run's BlogWatcher scan began. Spec 11.4
# needs it to decide which undated articles were "discovered during the
# current run".
SCAN_STARTED_AT = "scan_started_at"

# Optional per-invocation overrides of `blogbrief run`'s flags (spec 14.3).
# Present so one assembled `root_agent` can serve differently-flagged runs.
FORCE = "force"
SINCE = "since"
