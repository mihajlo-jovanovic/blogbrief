"""BlogWatcher adapter package (spec sections 3.3 and 8).

Every piece of BlogWatcher-specific knowledge -- its CLI surface, its SQLite
schema, and the reconciliation rules for keeping it in step with the YAML
source list -- lives behind this package. Nothing outside it may shell out to
the binary or open `blogwatcher.db`.

The seam that makes the dependency replaceable (spec 3.3) is the
`IngestionAdapter` protocol in `client`: a pure-Python `feedparser`-based
implementation would satisfy the same protocol without any other package
changing.
"""

from __future__ import annotations
