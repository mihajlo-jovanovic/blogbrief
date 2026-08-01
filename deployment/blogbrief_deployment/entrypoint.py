"""Builds the real `root_agent` for a deployed run (plan §3, §4.2, §6).

`blogbrief.agent.build_root_agent` assembles the same pipeline in both modes;
everything that differs between "a laptop" and "an ephemeral Agent Engine
container" is decided here, from environment variables and from what
`deploy.py` staged next to this module:

    paths.*            -> a writable directory (/tmp), because the container's
                          own filesystem is read-only and disappears anyway
    paths.blogwatcher_binary
                       -> the bundled linux/amd64 build, chmod +x on startup
    gcs.bucket/prefix  -> where PullState/PushState exchange the SQLite files
    sync_sources=True  -> there is no CLI in front of the pipeline to have
                          reconciled the source list (spec 11.2)

Environment variables (defaults in parentheses):

    BLOGBRIEF_STATE_BUCKET    required -- bucket for state and reports
    BLOGBRIEF_STATE_PREFIX    ("")     -- key prefix inside that bucket
    BLOGBRIEF_DATA_DIR        (/tmp/blogbrief) -- writable working directory
    BLOGBRIEF_CONFIG          (the `sources.yaml` staged beside this module)
    BLOGBRIEF_BW_BINARY       (the `bin/` copy staged beside this module)
    BLOGBRIEF_LOG_LEVEL       (INFO)  -- read in the container by
                              `logging_config.ensure_logging_configured`, not
                              here; see below for why nothing here can be

The three `llm.*_model` values come from the configuration file's own `${VAR}`
placeholders, so they are ordinary env vars set on the Agent Engine
(`deploy.py` forwards them); nothing here needs to know their names.

**Importing this module is free of side effects.** `root_agent` is built on
first attribute access through PEP 562, exactly as `blogbrief.agent` does it
and for the same reason: Agent Engine locates the entrypoint by attribute
access, but a module that demanded a valid bucket and configuration at *import*
time could not be unit-tested.

**And the container never imports it at all.** Everything above runs on the
*packaging* machine: `deploy.py` reads `root_agent` here, and what ships is the
pickle of the object that produced. The container unpickles it and calls it --
this module is not on that path. So this is the wrong place for anything that
has to happen at container start; such things go at the first *use* inside the
pipeline, which is where `LazySessionFactory`, `BlogWatcherClient`'s
`BLOGBRIEF_BW_BINARY` override, and (since 2026-07-30) logging configuration
all live. Deploys have failed on this twice; a third failure was invisible
rather than loud, because the thing it broke was the logging.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

from blogbrief import constants
from blogbrief.agent import build_root_agent_from_config
from blogbrief.config import GCS, Config, load_config, resolve_config_path

PACKAGE_DIR = Path(__file__).resolve().parent

#: `deploy.py` stages the user's `config/sources.yaml` here before bundling.
BUNDLED_CONFIG = PACKAGE_DIR / "sources.yaml"

#: ...and the linux/amd64 BlogWatcher build here (m0 proved this exec path).
BUNDLED_BINARY = PACKAGE_DIR / "bin" / "blogwatcher-linux-amd64"

STATE_BUCKET_ENV_VAR = "BLOGBRIEF_STATE_BUCKET"
STATE_PREFIX_ENV_VAR = "BLOGBRIEF_STATE_PREFIX"
DATA_DIR_ENV_VAR = "BLOGBRIEF_DATA_DIR"
# Shared with BlogWatcherClient._resolve_binary, which re-resolves through
# this override at use time -- the pickled agent's configured path is
# whatever the packaging machine had (see constants.BLOGWATCHER_BINARY_ENV_VAR).
BINARY_ENV_VAR = constants.BLOGWATCHER_BINARY_ENV_VAR

DEFAULT_DATA_DIR = "/tmp/blogbrief"  # noqa: S108 - the one writable path there is


class DeploymentConfigurationError(RuntimeError):
    """A deployed run is missing something only the deploy can supply.

    Deliberately not a `BlogBriefError`: those carry CLI exit codes (spec
    14.5), and there is no CLI here. This is a container that cannot start.
    """


def resolve_binary(*, chmod: bool = True) -> str:
    """Locate the BlogWatcher binary and restore its exec bit.

    M0's finding, reused verbatim: `extra_packages` bundles are tarred and
    re-extracted, and the executable bit does not reliably survive the round
    trip, so the first thing the runtime does is put it back. Harmless when it
    was never lost.
    """
    override = os.environ.get(BINARY_ENV_VAR)
    binary = Path(override) if override else BUNDLED_BINARY
    if chmod and binary.is_file():
        mode = binary.stat().st_mode
        binary.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(binary)


def resolve_config_source() -> Path:
    """`BLOGBRIEF_CONFIG` if set, else the `sources.yaml` staged beside us."""
    from_env = os.environ.get("BLOGBRIEF_CONFIG")
    if from_env:
        return resolve_config_path(from_env)
    if BUNDLED_CONFIG.is_file():
        return BUNDLED_CONFIG
    raise DeploymentConfigurationError(
        f"no configuration found: set BLOGBRIEF_CONFIG, or stage one at {BUNDLED_CONFIG} "
        "(deployment/deploy.py does this from config/sources.yaml)"
    )


def build_deployed_config(*, chmod_binary: bool = True) -> Config:
    """Load the bundled configuration and redirect it at the container.

    The file on disk is the *same* configuration a local run uses -- same
    sources, same interests, same editorial weights, same model placeholders --
    so the deployed pipeline cannot silently diverge from the one that was
    tested. Only the four `paths.*` values, the binary, and the `gcs` section
    are replaced, because those four are statements about a machine.
    """
    config = load_config(resolve_config_source())

    bucket = os.environ.get(STATE_BUCKET_ENV_VAR, "").strip()
    if not bucket:
        raise DeploymentConfigurationError(
            f"{STATE_BUCKET_ENV_VAR} is not set. A deployed run keeps its SQLite state in "
            "GCS (plan §4.2); without a bucket every run would start from nothing and "
            "re-report every article it has ever seen."
        )

    data_dir = Path(os.environ.get(DATA_DIR_ENV_VAR, DEFAULT_DATA_DIR))
    paths = config.paths.model_copy(
        update={
            "blogwatcher_binary": resolve_binary(chmod=chmod_binary),
            "blogwatcher_database": str(data_dir / "blogwatcher.db"),
            "application_database": str(data_dir / "blogbrief.db"),
            "reports_directory": str(data_dir / "reports"),
            "lock_file": str(data_dir / "blogbrief.lock"),
        }
    )
    gcs = GCS(bucket=bucket, prefix=os.environ.get(STATE_PREFIX_ENV_VAR, "").strip())
    return config.model_copy(update={"paths": paths, "gcs": gcs})


def prepare_filesystem(config: Config) -> None:
    """Create the writable directories the pipeline assumes already exist.

    `PullStateAgent` makes its own parents, but a *first* deploy downloads
    nothing, and the run then has to write a database, a lock file, and a
    report into directories nobody created.
    """
    for directory in (
        Path(config.paths.application_database).parent,
        Path(config.paths.blogwatcher_database).parent,
        Path(config.paths.reports_directory),
        Path(config.paths.lock_file).parent,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def build_deployed_root_agent(**kwargs: Any) -> Any:
    """The deployed pipeline: eleven stages, GCS at both ends.

    `sync_sources=True` is the whole difference from `blogbrief run` besides
    the configuration; `gcs.bucket` being set is what adds the two state
    stages, and `build_root_agent` decides that for itself.
    """
    config = build_deployed_config()
    prepare_filesystem(config)
    kwargs.setdefault("sync_sources", True)
    return build_root_agent_from_config(config, **kwargs)


def __getattr__(name: str) -> Any:
    """Build `root_agent` on first access (PEP 562) -- see the module docs."""
    if name == "root_agent":
        return build_deployed_root_agent()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BUNDLED_BINARY",
    "BUNDLED_CONFIG",
    "DeploymentConfigurationError",
    "build_deployed_config",
    "build_deployed_root_agent",
    "prepare_filesystem",
    "resolve_binary",
    "resolve_config_source",
]
