"""Deploys the real BlogBrief pipeline to Vertex AI Agent Engine (M7).

USER-RUN ONLY. No agent may execute this script, or any other command that
creates, modifies, or deletes GCP resources. The human runs::

    uv run python deployment/deploy.py

See `deployment/RUNBOOK.md` for the full sequence (buckets, IAM, scheduler,
teardown) and for what to check after it returns.

Modeled on `deployment/m0_spike/deploy.py`, which validated every mechanism
used here against the installed SDKs (google-cloud-aiplatform==1.162.0,
google-adk==2.5.0): `vertexai.init(staging_bucket=...)`,
`AdkApp(agent=..., enable_tracing=True)`, `agent_engines.create(requirements=,
extra_packages=, env_vars=)`, and the fact that `extra_packages` paths become
tar arcnames *as given* -- which is why this script chdirs into the staging
directory before creating the engine.

### What gets bundled, and why each piece is there

`agent_engines.create` cloudpickles the `AdkApp`, so every module the agent
objects reference has to be importable inside the container. The staging tree
becomes `/code` there:

    blogbrief/              the application package (from src/)
    blogbrief_deployment/   this deployment's entrypoint...
      sources.yaml          ...the configuration it loads...
      bin/blogwatcher-linux-amd64   ...and the binary it execs (chmod on start)
    alembic/  alembic.ini   migration scripts: `db.migrations` walks up from
                            blogbrief/db/ looking for a directory holding both,
                            so at /code they are found; without them the first
                            deploy has no schema to create

Env vars set on the engine: the state bucket and prefix, the three model names
(forwarded from this shell, since `sources.yaml` refers to them as `${VAR}`),
`GOOGLE_GENAI_USE_VERTEXAI=true` so a bare Gemini model string resolves through
Vertex and the runtime's own ADC -- no API key, no secret (plan §2) -- and, when
this shell has it set, `BLOGBRIEF_LOG_LEVEL`.
"""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
BUILD_DIR = THIS_DIR / "build"
DEPLOYMENT_PACKAGE = THIS_DIR / "blogbrief_deployment"
SOURCE_PACKAGE = REPO_ROOT / "src" / "blogbrief"
LINUX_BINARY_SRC = THIS_DIR / "bin" / "blogwatcher-linux-amd64"

PROJECT_ENV_VAR = "BLOGBRIEF_GCP_PROJECT"
LOCATION_ENV_VAR = "BLOGBRIEF_GCP_LOCATION"
STAGING_BUCKET_ENV_VAR = "BLOGBRIEF_STAGING_BUCKET"
STATE_BUCKET_ENV_VAR = "BLOGBRIEF_STATE_BUCKET"
STATE_PREFIX_ENV_VAR = "BLOGBRIEF_STATE_PREFIX"
CONFIG_ENV_VAR = "BLOGBRIEF_CONFIG"
#: Optional level override for the deployed run's own logs, read by
#: `blogbrief.logging_config.ensure_logging_configured` in the container.
#: Spelled as a literal here for the same reason `BLOGBRIEF_BW_BINARY` is:
#: this script names the container's environment, and importing the
#: application package to look a string up would buy nothing.
LOG_LEVEL_ENV_VAR = "BLOGBRIEF_LOG_LEVEL"

#: Forwarded verbatim to the engine: `sources.yaml` resolves them as `${VAR}`.
MODEL_ENV_VARS = (
    "BLOGBRIEF_CLASSIFICATION_MODEL",
    "BLOGBRIEF_SUMMARIZATION_MODEL",
    "BLOGBRIEF_SYNTHESIS_MODEL",
)

DISPLAY_NAME = "blogbrief"
DESCRIPTION = "BlogBrief: a daily technical-blog briefing pipeline (ADK SequentialAgent)."

# Pinned to what `uv sync` resolves locally, so the container runs the versions
# the suite was green against. `opentelemetry-resourcedetector-gcp` is pinned
# as a pre-release for the same broken PyPI chain documented in pyproject.toml.
REQUIREMENTS = [
    "google-adk==2.5.0",
    "google-cloud-storage==3.13.0",
    "google-cloud-aiplatform[agent_engines]==1.162.0",
    "opentelemetry-resourcedetector-gcp==1.12.0a0",
    "pydantic>=2.0",
    "sqlalchemy>=2.0",
    "alembic>=1.13",
    "feedparser>=6.0",
    "httpx>=0.27",
    "trafilatura>=1.12",
    "beautifulsoup4>=4.12",
    "jinja2>=3.1",
    "filelock>=3.15",
    "pyyaml>=6.0",
    "typer>=0.12",
]

#: `extra_packages`, relative to `BUILD_DIR` (this script chdirs there first).
EXTRA_PACKAGES = ["blogbrief", "blogbrief_deployment", "alembic", "alembic.ini"]

#: Where Agent Engine extracts the extra_packages tarball inside the
#: container, observed in the first deploy's traceback (/code/blogbrief/...).
CONTAINER_CODE_ROOT = "/code"
#: The binary's arcname inside the tarball == its path relative to BUILD_DIR.
BUNDLED_BINARY_ARCNAME = "blogbrief_deployment/bin/blogwatcher-linux-amd64"

#: How Cloud Scheduler invokes the engine (RUNBOOK §7). `AdkApp` registers
#: *nothing* under the plain sync mode except session CRUD, so the `:query`
#: endpoint rejects every pipeline method with HTTP 400 INVALID_ARGUMENT --
#: which is exactly how the first scheduled run failed. `stream_query` and
#: `async_stream_query` are both served by `:streamQuery`; `stream_query` is
#: the SDK's documented default and the method the manual runs proved.
#: `tests/unit/test_deployment.py` pins both against `register_operations()`.
SCHEDULER_CLASS_METHOD = "stream_query"
SCHEDULER_ENDPOINT = ":streamQuery"

_IGNORED = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")


def scheduler_job_uri(engine_resource_name: str, location: str) -> str:
    """The Cloud Scheduler HTTP target that actually runs the pipeline."""
    return (
        f"https://{location}-aiplatform.googleapis.com/v1/"
        f"{engine_resource_name}{SCHEDULER_ENDPOINT}"
    )


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(
            f"Missing required env var {name}. See deployment/RUNBOOK.md for the full list."
        )
    return value


def stage_package(build_dir: Path = BUILD_DIR, *, config_path: Path | None = None) -> Path:
    """Assemble the tree that becomes `/code` in the container.

    Rebuilt from scratch every time: a stale `blogbrief/` copy that still
    imports a module the current source deleted would deploy cleanly and fail
    at runtime, which is the worst possible place to find out.

    Returns the staging directory. Pure filesystem work -- no GCP call -- so it
    is unit-testable, which the deploy itself is not.
    """
    config_source = config_path or _resolve_config_source()
    _require_file(SOURCE_PACKAGE / "__init__.py", "the blogbrief source package")
    _require_file(LINUX_BINARY_SRC, "the linux/amd64 BlogWatcher binary")
    _require_file(config_source, "the BlogBrief configuration")

    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)

    shutil.copytree(SOURCE_PACKAGE, build_dir / "blogbrief", ignore=_IGNORED)
    shutil.copytree(
        DEPLOYMENT_PACKAGE, build_dir / "blogbrief_deployment", ignore=_IGNORED
    )
    shutil.copytree(REPO_ROOT / "alembic", build_dir / "alembic", ignore=_IGNORED)
    shutil.copy2(REPO_ROOT / "alembic.ini", build_dir / "alembic.ini")

    shutil.copy2(config_source, build_dir / "blogbrief_deployment" / "sources.yaml")

    binary_dest = build_dir / "blogbrief_deployment" / "bin" / "blogwatcher-linux-amd64"
    binary_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(LINUX_BINARY_SRC, binary_dest)
    binary_dest.chmod(binary_dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    return build_dir


def _resolve_config_source() -> Path:
    from_env = os.environ.get(CONFIG_ENV_VAR)
    return Path(from_env) if from_env else REPO_ROOT / "config" / "sources.yaml"


def _require_file(path: Path, what: str) -> None:
    if not path.is_file():
        raise SystemExit(f"Expected {what} at {path}, which does not exist.")


def engine_env_vars() -> dict[str, str]:
    """The environment the container runs with.

    Every model name is required rather than defaulted: a deploy that silently
    fell back to some other model would produce a report nobody reviewed the
    prompts against.
    """
    env_vars = {
        "BLOGBRIEF_STATE_BUCKET": _require_env(STATE_BUCKET_ENV_VAR).removeprefix("gs://"),
        # Route google-genai through Vertex (ADC), not the API-key Gemini API.
        "GOOGLE_GENAI_USE_VERTEXAI": "true",
        # The pickled agent carries whatever binary path the *packaging*
        # machine resolved -- a laptop path. The client re-resolves through
        # this override at first use (first deploy failed here, 2026-07-28).
        # /code is where Agent Engine extracts extra_packages, observed in
        # that failure's own traceback (/code/blogbrief/..., /code/.venv/...).
        "BLOGBRIEF_BW_BINARY": f"{CONTAINER_CODE_ROOT}/{BUNDLED_BINARY_ARCNAME}",
    }
    prefix = os.environ.get(STATE_PREFIX_ENV_VAR, "").strip()
    if prefix:
        env_vars["BLOGBRIEF_STATE_PREFIX"] = prefix
    # Forwarded only when set, so the container keeps `logging_config`'s own
    # INFO default otherwise. This is the only dial there is on a deployed
    # run's log level -- there is no `--verbose` in Agent Engine -- and it
    # exists because until 2026-07-30 no `blogbrief.*` line reached Cloud
    # Logging at all.
    log_level = os.environ.get(LOG_LEVEL_ENV_VAR, "").strip()
    if log_level:
        env_vars[LOG_LEVEL_ENV_VAR] = log_level
    for name in MODEL_ENV_VARS:
        env_vars[name] = _require_env(name)
    return env_vars


def main() -> None:
    project = _require_env(PROJECT_ENV_VAR)
    location = os.environ.get(LOCATION_ENV_VAR, "us-central1")
    staging_bucket = _require_env(STAGING_BUCKET_ENV_VAR)
    env_vars = engine_env_vars()

    build_dir = stage_package()
    print(f"Staged deployment package at {build_dir}")

    # Imported here rather than at module scope so that importing this file --
    # which the test suite does -- costs nothing and needs no credentials.
    import vertexai
    from vertexai import agent_engines
    from vertexai.agent_engines import AdkApp

    vertexai.init(
        project=project,
        location=location,
        staging_bucket=(
            staging_bucket
            if staging_bucket.startswith("gs://")
            else f"gs://{staging_bucket}"
        ),
    )

    app = AdkApp(agent=_load_root_agent(build_dir), enable_tracing=True)

    # extra_packages paths become tar arcnames as given, so an absolute path
    # would extract to /code/Users/... and `import blogbrief` would fail
    # (observed on the first M0 deploy). chdir so the arcnames are bare.
    os.chdir(build_dir)
    remote_app = agent_engines.create(
        agent_engine=app,
        requirements=REQUIREMENTS,
        extra_packages=EXTRA_PACKAGES,
        env_vars=env_vars,
        display_name=DISPLAY_NAME,
        description=DESCRIPTION,
    )

    print("Created Agent Engine:")
    print(remote_app.resource_name)
    print("\nCloud Scheduler HTTP target (RUNBOOK §7):")
    print(scheduler_job_uri(remote_app.resource_name, location))


def _load_root_agent(build_dir: Path):  # type: ignore[no-untyped-def]
    """Build the agent object that gets cloudpickled into the engine.

    Imported from the *staged* tree rather than from `src/`, so what is
    serialized is exactly what will be unpickled in the container -- same
    module paths, same bundled `sources.yaml`, same `bin/` layout.
    """
    import sys

    sys.path.insert(0, str(build_dir))
    from blogbrief_deployment.entrypoint import build_deployed_root_agent

    return build_deployed_root_agent()


if __name__ == "__main__":
    main()
