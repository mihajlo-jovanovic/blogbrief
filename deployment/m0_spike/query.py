"""Queries a deployed M0 spike Agent Engine and prints its probe + LLM output.

USER-RUN ONLY (queries a live GCP resource; not executed by the agent that
wrote this)::

    uv run python deployment/m0_spike/query.py \\
        projects/<num>/locations/us-central1/reasoningEngines/<id>

Verified against installed ``google-cloud-aiplatform==1.162.0``
(``vertexai/agent_engines/_agent_engines.py``,
``vertexai/agent_engines/templates/adk.py``):

- ``vertexai.agent_engines.get(resource_name)`` returns an ``AgentEngine``
  wrapping a deployed reasoning engine; its callable RPC methods (query,
  stream_query, create_session, ...) are dynamically registered from the
  deployed app's own ``register_operations()`` (``_agent_engines.py``,
  ``_register_api_methods_or_raise``). ``AdkApp.register_operations``
  (``templates/adk.py``) exposes, among others, ``create_session`` and the
  streaming operations ``stream_query`` (deprecated, sync generator) and
  ``async_stream_query``/``streaming_agent_run_with_events``.
- Both stream_query variants accept ``message: str | dict``,
  ``user_id: str``, ``session_id: str | None`` and yield **dicts** (each
  event JSON-serialized via ``_utils.dump_event_for_json``), not ``Event``
  objects -- because these are calls over the deployed resource's RPC
  surface, which returns already-serialized JSON.

Observed 2026-07-25 against the deployed runtime: ``AgentEngine.stream_query``
dies client-side with ``ValueError: Can only parse array of JSON objects,
instead got {`` -- google-api-core's REST-streaming parser insists on a JSON
*array*, while the runtime streams newline-delimited JSON *objects*. So this
script calls the ``:streamQuery`` REST endpoint directly and parses the NDJSON
stream itself; the SDK is still used for ``create_session``.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator

import google.auth
import google.auth.transport.requests
import requests
import vertexai
from vertexai import agent_engines

USER_ID = "m0-query-user"


def _stream_events_raw(resource_name: str, session_id: str) -> Iterator[dict]:
    """Streams events from :streamQuery, parsing the NDJSON stream directly."""
    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    credentials.refresh(google.auth.transport.requests.Request())
    location = resource_name.split("/")[3]
    url = f"https://{location}-aiplatform.googleapis.com/v1/{resource_name}:streamQuery"
    payload = {
        "class_method": "stream_query",
        "input": {
            "user_id": USER_ID,
            "session_id": session_id,
            "message": "run probes",
        },
    }
    with requests.post(
        url,
        json=payload,
        headers={"Authorization": f"Bearer {credentials.token}"},
        stream=True,
        timeout=600,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                print(f"[unparsed stream line: {line[:200]}]", file=sys.stderr)


def _extract_text(event: dict) -> str | None:
    content = event.get("content") or {}
    parts = content.get("parts") or []
    texts = [p.get("text") for p in parts if p.get("text")]
    return "\n".join(texts) if texts else None


def main() -> int:
    if len(sys.argv) != 2:
        print(
            "Usage: uv run python deployment/m0_spike/query.py <engine-resource-name>",
            file=sys.stderr,
        )
        return 2

    resource_name = sys.argv[1]

    # AgentEngine.__init__ resolves project/location from the resource name
    # itself when it's fully qualified, but vertexai.init() is still needed
    # to set up default credentials/clients.
    vertexai.init()

    remote_app = agent_engines.get(resource_name)

    print(f"Connected to: {resource_name}")

    session = remote_app.create_session(user_id=USER_ID)
    session_id = session["id"]
    print(f"Created session: {session_id}")

    probe_json: dict | None = None
    llm_check_json: dict | None = None

    print("\n=== streaming events ===")
    start = time.monotonic()
    for event in _stream_events_raw(resource_name, session_id):
        elapsed_ms = round((time.monotonic() - start) * 1000, 2)
        author = event.get("author", "?")
        print(f"\n--- [{elapsed_ms} ms] event from '{author}' ---")

        text = _extract_text(event)
        if text:
            print(text)
            if author == "probe_agent":
                try:
                    probe_json = json.loads(text)
                except json.JSONDecodeError:
                    pass

        state_delta = (event.get("actions") or {}).get("stateDelta") or (
            event.get("actions") or {}
        ).get("state_delta")
        if state_delta:
            print(f"[state_delta keys: {sorted(state_delta)}]")
            if "llm_check" in state_delta:
                llm_check_json = state_delta["llm_check"]

    total_elapsed_ms = round((time.monotonic() - start) * 1000, 2)

    print("\n=== final probe JSON ===")
    print(json.dumps(probe_json, indent=2, sort_keys=True) if probe_json else "(none)")

    print("\n=== final llm_check ===")
    print(
        json.dumps(llm_check_json, indent=2, sort_keys=True)
        if llm_check_json
        else "(none -- LLM stage did not complete; check the engine's Cloud Logging)"
    )

    print(f"\nTotal wall-clock for the streamed invocation: {total_elapsed_ms} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
