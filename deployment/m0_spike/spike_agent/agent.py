"""M0 spike agent: proves the ADK/Agent Engine frictions from IMPLEMENTATION_PLAN.md §4.

``root_agent`` is what ``deploy.py`` bundles and what ``run_local.py`` runs locally.

Verified against the *installed* ``google-adk==2.5.0`` source
(``.venv/lib/python3.12/site-packages/google/adk/``), not training data:

- ``BaseAgent`` (``google/adk/agents/base_agent.py``) is a pydantic model
  (``model_config = ConfigDict(extra='forbid')``) with a required ``name`` field.
  Custom step agents subclass it and override::

      async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
          ...
          yield Event(...)

  ``BaseAgent.run_async`` wraps ``_run_async_impl`` and handles before/after
  callbacks; it is *not* overridden here.
- Events carry state writes via ``EventActions(state_delta={...})``
  (``google/adk/events/event.py``, ``event_actions.py``). The ``Runner``
  applies ``state_delta`` through ``session_service.append_event`` as each
  event is yielded (``google/adk/runners.py``), so a later sub-agent in the
  same ``SequentialAgent`` sees state written by an earlier one.
- ``SequentialAgent(sub_agents=[...])`` (``google/adk/agents/sequential_agent.py``)
  runs each sub-agent's ``run_async`` in order and re-yields their events.
- ``LlmAgent`` (``google/adk/agents/llm_agent.py``) supports ``output_schema``
  (a Pydantic model), ``output_key`` (session-state key the validated result is
  written to), and ``include_contents: Literal['default', 'none']``.
- Plain string ``instruction`` values get ``{state_key}`` placeholders
  substituted from ``ctx.session.state`` automatically
  (``google/adk/utils/instructions_utils.py:inject_session_state``,
  wired in via ``google/adk/flows/llm_flows/instructions.py``) -- no
  ``InstructionProvider`` callable is needed for this.
- ``LiteLlm`` (``google/adk/models/lite_llm.py``) takes ``model: str`` plus
  ``**kwargs`` forwarded to litellm's completion API, e.g.
  ``LiteLlm(model="openai/gpt-4o-mini")``.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from google.adk.agents import BaseAgent, InvocationContext, LlmAgent, SequentialAgent
from google.adk.events import Event, EventActions
from google.adk.models.lite_llm import LiteLlm
from google.genai import types as genai_types

from .schemas import SpikeLlmCheck

# --------------------------------------------------------------------------
# Probe helpers
# --------------------------------------------------------------------------

_BLOGWATCHER_DB_PATH = "/tmp/m0_bw.db"
_GCS_UPLOAD_OBJECT = "m0/state-probe.db"


def _timed(fn):
    """Runs ``fn``, catching any exception, and wraps the outcome uniformly.

    Guarantees every probe reports ``ok``/``detail``/``elapsed_ms`` even when
    the probe body raises, so one failing probe never kills the others.
    """
    start = time.monotonic()
    try:
        detail = fn()
        ok = True
    except Exception as exc:  # noqa: BLE001 - deliberately broad, this is a probe
        detail = {"error": f"{type(exc).__name__}: {exc}"}
        ok = False
    elapsed_ms = round((time.monotonic() - start) * 1000, 2)
    return {"ok": ok, "elapsed_ms": elapsed_ms, "detail": detail}


def _locate_blogwatcher_binary() -> Path:
    """Resolves the blogwatcher binary path.

    Order:
      1. ``BLOGBRIEF_BW_BINARY`` env var (explicit override; used by
         ``run_local.py`` and available for manual testing against either
         platform binary).
      2. A path relative to this package's directory, ``bin/blogwatcher-linux-amd64``
         -- where ``deploy.py`` stages a copy of the linux/amd64 binary before
         bundling ``spike_agent/`` via ``extra_packages``, so the lookup works
         regardless of where Agent Engine extracts the bundle relative to cwd.
      3. ``deployment/bin/blogwatcher-linux-amd64`` computed from this file's
         location (``deployment/m0_spike/spike_agent/agent.py`` -> parents[2]
         is ``deployment/``) -- the repo-root-relative path, for local runs
         that pass no override and no staged copy exists.
    """
    env_override = os.environ.get("BLOGBRIEF_BW_BINARY")
    if env_override:
        return Path(env_override)

    bundled = Path(__file__).resolve().parent / "bin" / "blogwatcher-linux-amd64"
    if bundled.exists():
        return bundled

    repo_root_style = (
        Path(__file__).resolve().parents[2] / "bin" / "blogwatcher-linux-amd64"
    )
    return repo_root_style


def _run_bw(binary: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["BLOGWATCHER_DB"] = _BLOGWATCHER_DB_PATH
    return subprocess.run(  # noqa: S603 - fixed binary, fixed args, no shell
        [str(binary), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _trim(text: str, limit: int = 500) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit] + "...[trimmed]"


def _probe_binary_exec() -> dict[str, Any]:
    binary = _locate_blogwatcher_binary()
    if not binary.exists():
        raise FileNotFoundError(f"blogwatcher binary not found at {binary}")

    # Bundling (extra_packages / tar) may strip the exec bit; restore it.
    mode = binary.stat().st_mode
    binary.chmod(mode | 0o111)

    Path(_BLOGWATCHER_DB_PATH).unlink(missing_ok=True)

    before = _run_bw(binary, "blogs")
    add = _run_bw(binary, "add", "m0test", "https://example.com")
    after = _run_bw(binary, "blogs")

    blog_present = "m0test" in after.stdout

    return {
        "binary_path": str(binary),
        "binary_size_bytes": binary.stat().st_size,
        "platform_machine": platform.machine(),
        "commands": {
            "blogs_before": {
                "exit_code": before.returncode,
                "stdout": _trim(before.stdout),
                "stderr": _trim(before.stderr),
            },
            "add": {
                "exit_code": add.returncode,
                "stdout": _trim(add.stdout),
                "stderr": _trim(add.stderr),
            },
            "blogs_after": {
                "exit_code": after.returncode,
                "stdout": _trim(after.stdout),
                "stderr": _trim(after.stderr),
            },
        },
        "blog_present_after_add": blog_present,
    }


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probe_gcs_roundtrip() -> dict[str, Any]:
    bucket_name = os.environ.get("BLOGBRIEF_STATE_BUCKET")
    if not bucket_name:
        return {"skipped": "unset", "reason": "BLOGBRIEF_STATE_BUCKET not set"}

    from google.cloud import storage  # imported lazily: only needed for this probe

    source = Path(_BLOGWATCHER_DB_PATH)
    if not source.exists():
        # binary_exec probe may have failed before creating this file; make a
        # small placeholder so the roundtrip can still be exercised.
        source.write_bytes(b"m0-gcs-roundtrip-placeholder")

    download_path = Path("/tmp/m0_bw_downloaded.db")
    download_path.unlink(missing_ok=True)

    upload_start = time.monotonic()
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(_GCS_UPLOAD_OBJECT)
    blob.upload_from_filename(str(source))
    upload_elapsed_ms = round((time.monotonic() - upload_start) * 1000, 2)

    download_start = time.monotonic()
    download_blob = bucket.blob(_GCS_UPLOAD_OBJECT)
    download_blob.download_to_filename(str(download_path))
    download_elapsed_ms = round((time.monotonic() - download_start) * 1000, 2)

    upload_hash = _sha256_of(source)
    download_hash = _sha256_of(download_path)

    return {
        "bucket": bucket_name,
        "object": _GCS_UPLOAD_OBJECT,
        "uploaded_size_bytes": source.stat().st_size,
        "downloaded_size_bytes": download_path.stat().st_size,
        "upload_elapsed_ms": upload_elapsed_ms,
        "download_elapsed_ms": download_elapsed_ms,
        "upload_sha256": upload_hash,
        "download_sha256": download_hash,
        "hashes_match": upload_hash == download_hash,
    }


def _read_meminfo() -> str:
    meminfo_path = Path("/proc/meminfo")
    if not meminfo_path.is_file():
        return "n/a"
    try:
        for line in meminfo_path.read_text().splitlines():
            if line.startswith("MemTotal:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return "n/a"
    return "n/a"


def _probe_env_and_runtime() -> dict[str, Any]:
    openai_key = os.environ.get("OPENAI_API_KEY")
    google_cloud_var_names = sorted(
        name for name in os.environ if name.startswith("GOOGLE_CLOUD_")
    )

    tmp_writable = True
    try:
        probe_file = Path("/tmp/.m0_write_probe")
        probe_file.write_text("ok")
        probe_file.unlink()
    except OSError:
        tmp_writable = False

    return {
        "python_version": sys.version,
        "cpu_count": os.cpu_count(),
        "mem_total": _read_meminfo(),
        "openai_api_key_present": openai_key is not None,
        "openai_api_key_length": len(openai_key) if openai_key else 0,
        "tmp_writable": tmp_writable,
        "google_cloud_env_var_names": google_cloud_var_names,
    }


# --------------------------------------------------------------------------
# ProbeAgent (deterministic BaseAgent stage)
# --------------------------------------------------------------------------


class ProbeAgent(BaseAgent):
    """Custom ``BaseAgent`` that runs all M0 probes and reports results.

    Writes ``ctx.session.state["probe"]`` (via ``EventActions.state_delta``,
    the mechanism the ``Runner`` uses to persist state between sub-agents) and
    yields a single event whose text is the pretty-printed JSON of the
    results, so it is visible in both local runs and Cloud Trace/Logging.
    """

    def __init__(self, name: str = "probe_agent") -> None:
        super().__init__(name=name)

    async def _run_async_impl(self, ctx: InvocationContext):
        run_start = time.monotonic()

        results: dict[str, Any] = {
            "binary_exec": _timed(_probe_binary_exec),
            "gcs_roundtrip": _timed(_probe_gcs_roundtrip),
            "env_and_runtime": _timed(_probe_env_and_runtime),
        }
        total_elapsed_ms = round((time.monotonic() - run_start) * 1000, 2)
        results["timing"] = {
            "ok": True,
            "elapsed_ms": total_elapsed_ms,
            "detail": {"total_wall_clock_ms": total_elapsed_ms},
        }

        text = json.dumps(results, indent=2, sort_keys=True)

        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=genai_types.Content(
                role="model", parts=[genai_types.Part(text=text)]
            ),
            actions=EventActions(state_delta={"probe": results}),
        )


probe_agent = ProbeAgent()


# --------------------------------------------------------------------------
# LlmAgent stage (proves model reachability + output_schema + state flow)
# --------------------------------------------------------------------------

# Default is Gemini on Vertex (plan v3 provider decision, 2026-07-25): a bare
# model string routes through ADK's native Gemini path using the runtime's
# ADC -- no API key. Any "provider/model" value (containing "/") is treated
# as a LiteLLM route instead, kept for the banked OpenAI-egress probe path.
# gemini-2.5-pro: newest Gemini this project can access (gemini-3.x 404s in
# both us-central1 and global as of 2026-07-25 -- likely staged rollout /
# Model Garden terms). Upgrade via env var when 3.x becomes visible.
_SPIKE_MODEL = os.environ.get("BLOGBRIEF_SPIKE_MODEL", "gemini-2.5-pro")

llm_agent = LlmAgent(
    name="llm_check_agent",
    model=LiteLlm(model=_SPIKE_MODEL) if "/" in _SPIKE_MODEL else _SPIKE_MODEL,
    include_contents="none",
    output_key="llm_check",
    output_schema=SpikeLlmCheck,
    instruction=(
        "You are a spike-test agent confirming that this deployment can reach "
        "its configured LLM (Gemini on Vertex AI by default).\n\n"
        "Here are the JSON results of the deterministic probes that ran before "
        "you:\n\n{probe}\n\n"
        "Respond with:\n"
        "- greeting: a short, friendly one-line greeting.\n"
        "- probe_summary: one sentence summarizing what the probes found.\n"
        "- probes_all_ok: true only if every probe above reported \"ok\": true "
        "(the top-level ok field of each of binary_exec, gcs_roundtrip, "
        "env_and_runtime, timing)."
    ),
)


# --------------------------------------------------------------------------
# Root agent
# --------------------------------------------------------------------------

root_agent = SequentialAgent(
    name="m0_spike",
    sub_agents=[probe_agent, llm_agent],
)
