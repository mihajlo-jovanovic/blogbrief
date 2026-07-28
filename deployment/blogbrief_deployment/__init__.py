"""The Agent Engine wrapper around BlogBrief's real pipeline (plan §6, M7).

This package exists only to be *bundled*: `deployment/deploy.py` stages it, the
`blogbrief` package, and Alembic's migration scripts into one tree and hands
that tree to `agent_engines.create(extra_packages=...)`. Nothing in
`src/blogbrief/` imports it, and nothing here belongs in the wheel -- it is
deployment configuration (where state lives, which binary to exec, which
directory is writable), not application logic.

`entrypoint.build_deployed_root_agent()` is the one thing it provides.
"""

from __future__ import annotations

__all__ = ["entrypoint"]
