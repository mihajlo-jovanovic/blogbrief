"""Candidate-ingestion service layer (spec sections 11.3-11.5).

Everything here is plain, synchronous Python operating on a SQLAlchemy
`Session` and on `BlogWatcherArticle` values. The ADK stage agents in
`blogbrief.sub_agents` are thin wrappers over these functions: they own
session-state plumbing and event emission, this package owns the domain
rules. That split is what keeps the discovery rules (spec 11.4) unit
testable without an ADK `Runner` or an invocation context.

Modules:

- `timestamps`: tolerant parsing of BlogWatcher's raw timestamp strings.
- `runs`: minimal `runs` row lifecycle (spec 9.2, 11.1 step 7, 11.3).
- `discovery`: the first-run/incremental candidate filter (spec 11.4).
- `persistence`: idempotent candidate upsert by canonical URL (spec 11.5).
- `dependencies`: the injectable bundle the stage agents receive.
"""

from __future__ import annotations
