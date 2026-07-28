"""`adk eval` locates the agent through `<dir>/__init__.py` -> `agent.root_agent`.

`google/adk/cli/cli_eval.py::_get_agent_module` imports this file under the
module name "agent" and then reads `module.agent.root_agent`, so the one line
below is load-bearing.
"""

from __future__ import annotations

from . import agent

__all__ = ["agent"]
