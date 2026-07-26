"""Runs the M0 spike agent locally via ADK's in-memory Runner.

Usage::

    BLOGBRIEF_BW_BINARY=deployment/bin/blogwatcher-darwin-arm64 \\
        uv run python deployment/m0_spike/run_local.py

Works *without* ``OPENAI_API_KEY`` set: the probe stage (a plain
``BaseAgent``, no LLM) always runs; the LLM stage's failure (missing key,
network error, etc.) is caught and reported as "llm stage: failed/skipped
(no key)" rather than crashing the script. Exit code is 0 as long as the
probe event was produced; nonzero only if the probe event never showed up
(which would mean the deterministic stage itself is broken).

Verified against installed ``google-adk==2.5.0`` (``google/adk/runners.py``):
``InMemoryRunner(agent=root_agent)`` wires in-memory session/artifact/memory
services; ``Runner.run_async(user_id=..., session_id=..., new_message=...)``
is an async generator of ``Event``. A session must be created first via
``runner.session_service.create_session(app_name=..., user_id=..., session_id=...)``
-- ``run_async`` does not auto-create one (``InMemoryRunner`` defaults
``auto_create_session`` to ``False`` same as the base ``Runner``).
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from google.adk.runners import InMemoryRunner  # noqa: E402
from google.genai import types as genai_types  # noqa: E402
from spike_agent.agent import root_agent  # noqa: E402

APP_NAME = "m0_spike_local"
USER_ID = "m0-local-user"
SESSION_ID = "m0-local-session"


async def main() -> int:
    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
    )

    message = genai_types.Content(
        role="user", parts=[genai_types.Part(text="run probes")]
    )

    saw_probe_event = False
    llm_stage_status = "not reached"

    try:
        async for event in runner.run_async(
            user_id=USER_ID, session_id=SESSION_ID, new_message=message
        ):
            author = event.author or "?"
            print(f"\n=== event from '{author}' ===")
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if getattr(part, "text", None):
                        print(part.text)
            if event.actions and event.actions.state_delta:
                print(f"[state_delta keys: {sorted(event.actions.state_delta)}]")

            if author == "probe_agent":
                saw_probe_event = True
            if author == "llm_check_agent":
                llm_stage_status = "ok"
    except Exception as exc:  # noqa: BLE001 - top-level guard for the LLM stage
        llm_stage_status = f"failed/skipped ({type(exc).__name__}: {exc})"
        print(f"\n=== llm stage exception (caught) ===\n{llm_stage_status}")

    print("\n=== summary ===")
    print(f"probe event seen: {saw_probe_event}")
    print(f"llm stage: {llm_stage_status}")

    if not saw_probe_event:
        print("FAIL: probe event never produced -- deterministic stage is broken.")
        return 1

    print("OK: probe stage ran (llm stage result is informational only).")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
