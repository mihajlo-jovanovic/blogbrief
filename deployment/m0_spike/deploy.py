"""Deploys the M0 spike agent to Vertex AI Agent Engine.

USER-RUN ONLY. Per the M0 task's hard constraint, no agent may execute this
script or any other command that creates/modifies/deletes GCP resources --
the user runs this themselves::

    uv run python deployment/m0_spike/deploy.py

Env vars (defaults shown; those marked required have none)::

    BLOGBRIEF_GCP_PROJECT=<required, no default -- the GCP project to deploy to>
    BLOGBRIEF_GCP_LOCATION=us-central1
    BLOGBRIEF_STAGING_BUCKET=<required, no default -- gs:// bucket for build staging>
    BLOGBRIEF_STATE_BUCKET=<required, no default>  (bucket the probe uses for the GCS roundtrip)
    BLOGBRIEF_SPIKE_MODEL=gemini-2.5-pro
        (bare model name -> ADK native Gemini-on-Vertex via the runtime's ADC,
        no API key. A "provider/model" value with a "/" -> LiteLLM route; that
        path then also needs BLOGBRIEF_OPENAI_SECRET_NAME/VERSION below.)
    BLOGBRIEF_OPENAI_SECRET_NAME=openai-api-key   (only used for LiteLLM routes)
    BLOGBRIEF_OPENAI_SECRET_VERSION=latest

--------------------------------------------------------------------------
Verified facts (checked against the *installed* SDKs, versions pinned in
pyproject.toml: google-cloud-aiplatform==1.162.0, google-adk==2.5.0):

- ``vertexai.init(project=..., location=..., staging_bucket=...)`` is
  ``google.cloud.aiplatform.init`` re-exported (``vertexai/__init__.py``);
  ``staging_bucket`` must be a ``gs://`` URI.
- The legacy, non-``Client``-based deploy path still exists and matches the
  plan: ``vertexai.agent_engines.AdkApp(agent=..., enable_tracing=...)`` +
  the module-level ``vertexai.agent_engines.create(agent_engine=adk_app,
  requirements=..., extra_packages=..., env_vars=...)``
  (``vertexai/agent_engines/__init__.py``, re-exporting
  ``vertexai.agent_engines._agent_engines.AgentEngine.create``). There is
  also a newer ``vertexai.Client(...).agent_engines.create(agent=...,
  config=...)`` surface (``vertexai/_genai/agent_engines.py``) -- NOT used
  here, to match the plan's `AdkApp` + `agent_engines.create` wording, but
  both exist in 1.162.0 and both accept a Secret Manager env var reference
  (next point).
- ``AdkApp.__init__`` requires ``google-adk>=1.5.0`` (checked internally via
  ``is_version_sufficient("1.5.0")``); 2.5.0 satisfies this. Signature:
  ``AdkApp(*, agent=None, app=None, app_name=None, plugins=None,
  enable_tracing=None, session_service_builder=None,
  artifact_service_builder=None, memory_service_builder=None,
  instrumentor_builder=None)``.
- ``extra_packages`` (Sequence[str] of file/dir paths) and ``requirements``
  (Sequence[str] of pip requirement lines, or a path to a requirements.txt)
  are both accepted directly by ``agent_engines.create``
  (``vertexai/agent_engines/__init__.py:create``). Packaging is a tarball
  built with ``tarfile.add(file)`` per extra_package path
  (``vertexai/_genai/_agent_engines_utils.py:_upload_extra_packages``) --
  arcnames equal the given (relative) paths, so paths passed here are kept
  as given; this is why the binary is *also* staged as
  ``spike_agent/bin/blogwatcher-linux-amd64`` below (self-locating,
  independent of how the tar is laid out/extracted at runtime).
- SECRET MANAGER ENV VARS ARE SUPPORTED. ``agent_engines.create``'s
  ``env_vars`` parameter type is
  ``Optional[Union[Sequence[str], Dict[str, Union[str, aip_types.SecretRef]]]]``
  where ``aip_types`` is ``google.cloud.aiplatform_v1.types``
  (confirmed: ``google/cloud/aiplatform_v1/types/env_var.py`` defines
  ``SecretRef(secret: str, version: str)`` -- ``secret`` is the Secret
  Manager secret ID, ``version`` is a version number/alias, e.g. "latest").
  So a plain-string dict value is passed through as a literal env var value,
  and a ``SecretRef`` value is resolved from Secret Manager at container
  start. This is the real, verified shape -- no plain-env-only fallback is
  needed for OPENAI_API_KEY (see RUNBOOK.md for the IAM grant this requires:
  the Agent Engine service agent needs `secretAccessor` on the secret).
--------------------------------------------------------------------------
"""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

import vertexai
from google.cloud import aiplatform_v1
from vertexai import agent_engines
from vertexai.agent_engines import AdkApp

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
SPIKE_AGENT_DIR = THIS_DIR / "spike_agent"
LINUX_BINARY_SRC = REPO_ROOT / "deployment" / "bin" / "blogwatcher-linux-amd64"

PROJECT = os.environ.get("BLOGBRIEF_GCP_PROJECT")
LOCATION = os.environ.get("BLOGBRIEF_GCP_LOCATION", "us-central1")
STAGING_BUCKET = os.environ.get("BLOGBRIEF_STAGING_BUCKET")
STATE_BUCKET = os.environ.get("BLOGBRIEF_STATE_BUCKET")
SPIKE_MODEL = os.environ.get("BLOGBRIEF_SPIKE_MODEL", "gemini-2.5-pro")
OPENAI_SECRET_NAME = os.environ.get("BLOGBRIEF_OPENAI_SECRET_NAME", "openai-api-key")
OPENAI_SECRET_VERSION = os.environ.get("BLOGBRIEF_OPENAI_SECRET_VERSION", "latest")

# Pinned to the versions actually resolved by `uv sync` / imported by
# spike_agent (checked with `uv run python -c "import importlib.metadata..."`,
# see the M0 report). google-cloud-aiplatform[agent_engines] is what provides
# the AdkApp runtime wrapper that Agent Engine itself invokes; the
# opentelemetry-resourcedetector-gcp pin works around the same
# currently-broken PyPI dependency chain documented in pyproject.toml (a
# fresh `pip install` of google-cloud-aiplatform[agent_engines] inside the
# build container would hit the identical yanked-package problem otherwise).
REQUIREMENTS = [
    "google-adk==2.5.0",
    "litellm==1.93.0",
    "google-cloud-storage==3.13.0",
    "google-cloud-aiplatform[agent_engines]==1.162.0",
    "pydantic==2.13.4",
    "opentelemetry-resourcedetector-gcp==1.12.0a0",
]


def _require_env(value: str | None, name: str) -> str:
    if not value:
        raise SystemExit(
            f"Missing required env var {name}. See the module docstring for "
            "the full list of env vars this script reads."
        )
    return value


def _stage_binary_into_package() -> None:
    """Copies the linux/amd64 binary into spike_agent/bin/ before bundling.

    Makes the package self-locating at runtime (see
    ``spike_agent/agent.py::_locate_blogwatcher_binary``, lookup order #2)
    regardless of how Agent Engine lays out the extracted extra_packages
    tarball relative to the container's cwd -- we don't want the probe's
    primary binary-location strategy to depend on an assumption about that
    layout that isn't verifiable without deploying (which this task cannot
    do).
    """
    if not LINUX_BINARY_SRC.exists():
        raise SystemExit(
            f"Expected linux/amd64 blogwatcher binary at {LINUX_BINARY_SRC}. "
            "Build it with deployment/build_blogwatcher.sh first."
        )
    dest_dir = SPIKE_AGENT_DIR / "bin"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "blogwatcher-linux-amd64"
    shutil.copy2(LINUX_BINARY_SRC, dest)
    mode = dest.stat().st_mode
    dest.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Staged {LINUX_BINARY_SRC} -> {dest}")


def main() -> None:
    project = _require_env(PROJECT, "BLOGBRIEF_GCP_PROJECT")
    staging_bucket = _require_env(STAGING_BUCKET, "BLOGBRIEF_STAGING_BUCKET")
    state_bucket = _require_env(STATE_BUCKET, "BLOGBRIEF_STATE_BUCKET")
    # The probe's `storage.Client().bucket(name)` (spike_agent/agent.py)
    # expects a bare bucket name, not a gs:// URI -- normalize either form.
    state_bucket = state_bucket.removeprefix("gs://")

    _stage_binary_into_package()

    staging_bucket_uri = (
        staging_bucket
        if staging_bucket.startswith("gs://")
        else f"gs://{staging_bucket}"
    )
    vertexai.init(
        project=project,
        location=LOCATION,
        staging_bucket=staging_bucket_uri,
    )

    app = AdkApp(
        agent=_load_root_agent(),
        enable_tracing=True,
    )

    env_vars: dict[str, str | aiplatform_v1.types.SecretRef] = {
        "BLOGBRIEF_STATE_BUCKET": state_bucket,
        "BLOGBRIEF_SPIKE_MODEL": SPIKE_MODEL,
        # Route google-genai through Vertex AI (ADC) rather than the API-key
        # Gemini API -- how a bare Gemini model string resolves in-container.
        "GOOGLE_GENAI_USE_VERTEXAI": "true",
    }
    if "/" in SPIKE_MODEL:
        # LiteLLM route (e.g. openai/gpt-4o-mini): needs the provider API key.
        # Validated in the first M0 deploys; kept for re-running that probe.
        env_vars["OPENAI_API_KEY"] = aiplatform_v1.types.SecretRef(
            secret=OPENAI_SECRET_NAME, version=OPENAI_SECRET_VERSION
        )

    # extra_packages paths become tar arcnames *as given* -- absolute paths
    # would extract to /code/Users/... in the container and `import
    # spike_agent` would fail (observed on the first M0 deploy). chdir so the
    # arcname is exactly `spike_agent`, importable from the container's /code.
    # The blogwatcher binary rides along inside spike_agent/bin/ (staged
    # above), so it needs no separate extra_packages entry.
    os.chdir(THIS_DIR)
    remote_app = agent_engines.create(
        agent_engine=app,
        requirements=REQUIREMENTS,
        extra_packages=["spike_agent"],
        env_vars=env_vars,
        display_name="blogbrief-m0-spike",
        description=(
            "M0 spike: validates BlogWatcher subprocess exec, GCS-synced "
            "SQLite, and OpenAI egress via LiteLlm on Vertex AI Agent Engine."
        ),
    )

    print("Created Agent Engine:")
    print(remote_app.resource_name)


def _load_root_agent():
    # Imported lazily, after sys.path is set up, so this script can be run
    # directly (`uv run python deployment/m0_spike/deploy.py`) without
    # installing spike_agent as a package.
    import sys

    sys.path.insert(0, str(THIS_DIR))
    from spike_agent.agent import root_agent

    return root_agent


if __name__ == "__main__":
    main()
