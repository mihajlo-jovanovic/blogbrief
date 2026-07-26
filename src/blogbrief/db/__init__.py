"""BlogBrief application database package.

Only `blogbrief.db` (the application database) lives here. `blogwatcher.db`
is owned exclusively by the upstream BlogWatcher tool (spec section 3.4) and
must never be modeled or migrated through this package.
"""

from __future__ import annotations
