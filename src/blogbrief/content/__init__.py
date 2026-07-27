"""Content-handling package: URL canonicalization, feed lookup, guarded
fetching, extraction, and the acquisition pass that sequences them.

Modules:

- `canonical_url`: the one shared canonicalization function (spec 10).
- `titles`: the one shared article-title sanitizer, applied at ingestion and
  again at render time.
- `urlguard`: outbound URL validation, the SSRF guard (spec 11.9, 17).
- `fetcher`: guarded, retrying, size-bounded HTTP (spec 11.9, 15.3).
- `feeds`: feed fetch, parse, and canonical-URL index (spec 11.6).
- `completeness`: the feed-content completeness heuristic (spec 11.7).
- `extractor`: Trafilatura + one Beautiful Soup fallback (spec 11.10).
- `acquisition`: the only database-aware module here -- it drives the four
  above over one run's articles and applies spec 9.2's state transitions.

Everything except `acquisition` is pure: no database, no clock, and no network
beyond the injected `httpx` transport and name resolver.
"""

from __future__ import annotations
