"""The deployment package, tested without touching GCP (M7).

`deployment/deploy.py` is user-run only -- no agent executes it, and nothing
here does either. What is testable is everything that happens *before* the
first API call: what the entrypoint builds from environment variables, and what
`stage_package` puts in the tree that becomes `/code` in the container. Both
are ordinary Python, and both are exactly where a deploy goes wrong.

`blogbrief_deployment` is importable here because `pyproject.toml` puts
`deployment` on the pytest path; it is bundled into the container rather than
into the wheel, so it is not reachable as `blogbrief.something`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import deploy as deploy_module
import pytest
import yaml
from blogbrief_deployment import entrypoint


@pytest.fixture
def deployment_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A minimal, valid configuration standing in for `config/sources.yaml`."""
    path = tmp_path / "sources.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "sources": [
                    {"id": "alpha", "name": "Alpha", "url": "https://alpha.invalid/"}
                ],
                "interests": ["AI agents"],
                "llm": {
                    "provider": "google",
                    "classification_model": "gemini-2.5-flash",
                    "summarization_model": "gemini-2.5-pro",
                    "synthesis_model": "gemini-2.5-pro",
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("BLOGBRIEF_CONFIG", str(path))
    monkeypatch.setenv("BLOGBRIEF_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BLOGBRIEF_BW_BINARY", str(tmp_path / "blogwatcher"))
    return path


# ---------------------------------------------------------------------------
# The entrypoint
# ---------------------------------------------------------------------------


def test_a_missing_state_bucket_is_a_hard_failure(
    deployment_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a bucket every deployed run would start from nothing."""
    monkeypatch.delenv("BLOGBRIEF_STATE_BUCKET", raising=False)
    with pytest.raises(entrypoint.DeploymentConfigurationError):
        entrypoint.build_deployed_config()


def test_the_deployed_config_points_every_path_at_the_writable_directory(
    deployment_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BLOGBRIEF_STATE_BUCKET", "blogbrief-state")

    config = entrypoint.build_deployed_config()

    data = tmp_path / "data"
    assert config.paths.application_database == str(data / "blogbrief.db")
    assert config.paths.blogwatcher_database == str(data / "blogwatcher.db")
    assert config.paths.reports_directory == str(data / "reports")
    assert config.paths.lock_file == str(data / "blogbrief.lock")


def test_the_deployed_config_enables_the_state_sync(
    deployment_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BLOGBRIEF_STATE_BUCKET", "gs://blogbrief-state")
    monkeypatch.setenv("BLOGBRIEF_STATE_PREFIX", "prod")

    config = entrypoint.build_deployed_config()

    assert config.gcs.enabled is True
    assert config.gcs.bucket_name == "blogbrief-state"
    assert config.gcs.object_name("state/blogbrief.db") == "prod/state/blogbrief.db"


def test_the_editorial_half_of_the_configuration_is_left_alone(
    deployment_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only machine facts are overridden -- sources and models come from YAML."""
    monkeypatch.setenv("BLOGBRIEF_STATE_BUCKET", "b")

    config = entrypoint.build_deployed_config()

    assert [source.id for source in config.sources] == ["alpha"]
    assert config.interests == ["AI agents"]
    assert config.llm.synthesis_model == "gemini-2.5-pro"


def test_the_deployed_agent_has_the_full_eleven_stage_shape(
    deployment_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pull and sync at the front, push at the back -- the point of M7."""
    monkeypatch.setenv("BLOGBRIEF_STATE_BUCKET", "blogbrief-state")

    agent = entrypoint.build_deployed_root_agent()

    names = [sub_agent.name for sub_agent in agent.sub_agents]
    assert names[:3] == ["pull_state", "sync_sources", "blogwatcher_scan"]
    assert names[-1] == "push_state"
    assert len(names) == 11


def test_the_deployed_agent_survives_deepcopy_and_cloudpickle(
    deployment_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`agent_engines.create` deep-copies the agent tree (`clone()`) and then
    cloudpickles it. The first real deploy (2026-07-27) died in the deepcopy:
    a `sessionmaker` bound to an `Engine` cannot be copied. The deployed path
    now ships a `LazySessionFactory` carrying only the database path, and this
    test walks the exact serialization sequence the deploy performs."""
    import copy

    import cloudpickle

    monkeypatch.setenv("BLOGBRIEF_STATE_BUCKET", "blogbrief-state")

    agent = entrypoint.build_deployed_root_agent()

    clone = copy.deepcopy(agent)
    restored = cloudpickle.loads(cloudpickle.dumps(clone))
    assert [sub.name for sub in restored.sub_agents] == [
        sub.name for sub in agent.sub_agents
    ]


def test_building_the_deployed_agent_creates_the_writable_directories(
    deployment_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first deploy downloads nothing and must still have somewhere to write."""
    monkeypatch.setenv("BLOGBRIEF_STATE_BUCKET", "b")

    entrypoint.build_deployed_root_agent()

    assert (tmp_path / "data").is_dir()
    assert (tmp_path / "data" / "reports").is_dir()


def test_the_binary_gets_its_exec_bit_restored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M0's finding: the exec bit does not survive the extra_packages tarball."""
    binary = tmp_path / "blogwatcher"
    binary.write_bytes(b"#!/bin/sh\n")
    binary.chmod(0o644)
    monkeypatch.setenv("BLOGBRIEF_BW_BINARY", str(binary))

    resolved = entrypoint.resolve_binary()

    assert resolved == str(binary)
    assert binary.stat().st_mode & 0o111


def test_a_missing_configuration_names_what_to_do_about_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BLOGBRIEF_CONFIG", raising=False)
    monkeypatch.setattr(entrypoint, "BUNDLED_CONFIG", tmp_path / "absent.yaml")

    with pytest.raises(entrypoint.DeploymentConfigurationError) as excinfo:
        entrypoint.resolve_config_source()

    assert "deployment/deploy.py" in str(excinfo.value)


def test_importing_the_entrypoint_has_no_side_effects() -> None:
    """PEP 562: `root_agent` is built on access, so import stays free."""
    import importlib

    module = importlib.reload(entrypoint)
    assert not hasattr(module, "_root_agent_instance")
    with pytest.raises(AttributeError):
        _ = module.not_a_real_attribute


# ---------------------------------------------------------------------------
# The staging tree deploy.py bundles
# ---------------------------------------------------------------------------


def test_stage_package_builds_the_tree_the_container_needs(
    tmp_path: Path, deployment_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Everything `import blogbrief` and Alembic need, at the arcnames used."""
    binary = tmp_path / "blogwatcher-linux-amd64"
    binary.write_bytes(b"#!/bin/sh\n")
    monkeypatch.setattr(deploy_module, "LINUX_BINARY_SRC", binary)

    build_dir = deploy_module.stage_package(
        tmp_path / "build", config_path=deployment_config
    )

    assert (build_dir / "blogbrief" / "agent.py").is_file()
    assert (build_dir / "blogbrief_deployment" / "entrypoint.py").is_file()
    assert (build_dir / "blogbrief_deployment" / "sources.yaml").is_file()
    assert (build_dir / "blogbrief_deployment" / "bin" / binary.name).is_file()
    assert (build_dir / "alembic" / "env.py").is_file()
    assert (build_dir / "alembic.ini").is_file()


def test_the_staged_layout_lets_alembic_find_its_migrations(
    tmp_path: Path, deployment_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`db.migrations.find_alembic_config` walks up from blogbrief/db/ looking
    for a directory holding both `alembic.ini` and `alembic/` -- which is /code
    in the container, and the staging root here."""
    binary = tmp_path / "blogwatcher-linux-amd64"
    binary.write_bytes(b"#!/bin/sh\n")
    monkeypatch.setattr(deploy_module, "LINUX_BINARY_SRC", binary)

    build_dir = deploy_module.stage_package(
        tmp_path / "build", config_path=deployment_config
    )

    for directory in (build_dir / "blogbrief" / "db").resolve().parents:
        if (directory / "alembic.ini").is_file() and (directory / "alembic").is_dir():
            assert directory == build_dir.resolve()
            break
    else:  # pragma: no cover - the assertion above is the real check
        pytest.fail("nothing in the staged tree would satisfy find_alembic_config")


def test_the_staged_binary_is_executable(
    tmp_path: Path, deployment_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = tmp_path / "blogwatcher-linux-amd64"
    binary.write_bytes(b"#!/bin/sh\n")
    binary.chmod(0o644)
    monkeypatch.setattr(deploy_module, "LINUX_BINARY_SRC", binary)

    build_dir = deploy_module.stage_package(
        tmp_path / "build", config_path=deployment_config
    )

    staged = build_dir / "blogbrief_deployment" / "bin" / binary.name
    assert staged.stat().st_mode & 0o111


def test_staging_is_rebuilt_from_scratch(
    tmp_path: Path, deployment_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale module left over from a previous deploy would ship silently."""
    binary = tmp_path / "blogwatcher-linux-amd64"
    binary.write_bytes(b"#!/bin/sh\n")
    monkeypatch.setattr(deploy_module, "LINUX_BINARY_SRC", binary)
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    stale = build_dir / "blogbrief" / "deleted_last_week.py"
    stale.parent.mkdir(parents=True)
    stale.write_text("raise ImportError\n", encoding="utf-8")

    deploy_module.stage_package(build_dir, config_path=deployment_config)

    assert not stale.exists()


def test_stage_package_refuses_to_run_without_the_linux_binary(
    tmp_path: Path, deployment_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(deploy_module, "LINUX_BINARY_SRC", tmp_path / "absent")

    with pytest.raises(SystemExit) as excinfo:
        deploy_module.stage_package(tmp_path / "build", config_path=deployment_config)

    assert "BlogWatcher binary" in str(excinfo.value)


def test_the_engine_environment_requires_every_model_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A silent model fallback would produce a report nobody reviewed."""
    monkeypatch.setenv("BLOGBRIEF_STATE_BUCKET", "b")
    monkeypatch.delenv("BLOGBRIEF_SYNTHESIS_MODEL", raising=False)
    monkeypatch.setenv("BLOGBRIEF_CLASSIFICATION_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("BLOGBRIEF_SUMMARIZATION_MODEL", "gemini-2.5-pro")

    with pytest.raises(SystemExit) as excinfo:
        deploy_module.engine_env_vars()

    assert "BLOGBRIEF_SYNTHESIS_MODEL" in str(excinfo.value)


def test_the_engine_environment_routes_gemini_through_vertex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plan §2's provider decision: ADC on Vertex, no API key, no secret."""
    monkeypatch.setenv("BLOGBRIEF_STATE_BUCKET", "gs://blogbrief-state")
    monkeypatch.setenv("BLOGBRIEF_STATE_PREFIX", "prod")
    for name in deploy_module.MODEL_ENV_VARS:
        monkeypatch.setenv(name, "gemini-2.5-pro")

    env_vars = deploy_module.engine_env_vars()

    assert env_vars["GOOGLE_GENAI_USE_VERTEXAI"] == "true"
    assert env_vars["BLOGBRIEF_STATE_BUCKET"] == "blogbrief-state"
    assert env_vars["BLOGBRIEF_STATE_PREFIX"] == "prod"
    assert "OPENAI_API_KEY" not in env_vars
    # The pickled agent carries the packaging machine's binary path; this
    # override is how the container finds its own copy (first-deploy failure,
    # 2026-07-28). It must point inside the extracted extra_packages tree.
    assert env_vars["BLOGBRIEF_BW_BINARY"] == (
        "/code/blogbrief_deployment/bin/blogwatcher-linux-amd64"
    )


def test_the_log_level_is_forwarded_only_when_this_shell_sets_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The container's only log dial -- Agent Engine has no `--verbose`.

    Absent by default so the deployed run keeps `logging_config`'s own INFO
    rather than inheriting whatever a laptop happened to export.
    """
    monkeypatch.setenv("BLOGBRIEF_STATE_BUCKET", "blogbrief-state")
    for name in deploy_module.MODEL_ENV_VARS:
        monkeypatch.setenv(name, "gemini-2.5-pro")
    monkeypatch.delenv(deploy_module.LOG_LEVEL_ENV_VAR, raising=False)

    assert deploy_module.LOG_LEVEL_ENV_VAR not in deploy_module.engine_env_vars()

    monkeypatch.setenv(deploy_module.LOG_LEVEL_ENV_VAR, "DEBUG")

    assert deploy_module.engine_env_vars()[deploy_module.LOG_LEVEL_ENV_VAR] == "DEBUG"


def test_the_deploy_and_the_application_agree_on_the_log_level_variable() -> None:
    """`deploy.py` names the container's environment in literals (as it does
    for `BLOGBRIEF_BW_BINARY`); this is what stops the two halves drifting."""
    from blogbrief import logging_config

    assert deploy_module.LOG_LEVEL_ENV_VAR == logging_config.LOG_LEVEL_ENV_VAR


def test_the_extra_packages_list_matches_the_staged_tree() -> None:
    """Arcnames are the paths as given, so these must be bare directory names."""
    assert deploy_module.EXTRA_PACKAGES == [
        "blogbrief",
        "blogbrief_deployment",
        "alembic",
        "alembic.ini",
    ]
    assert all(not Path(name).is_absolute() for name in deploy_module.EXTRA_PACKAGES)


#: Which REST endpoint serves each `register_operations()` mode. From
#: `vertexai/agent_engines/_agent_engines.py`: the sync wrapper calls
#: `query_reasoning_engine`, and both stream wrappers call
#: `stream_query_reasoning_engine`.
_ENDPOINT_FOR_MODE = {
    "": ":query",
    "async": ":query",
    "stream": ":streamQuery",
    "async_stream": ":streamQuery",
}


def test_the_scheduler_posts_its_class_method_to_the_endpoint_that_serves_it() -> None:
    """The first scheduled run 400ed on the *pairing*: `async_stream_query` is
    a real method, but it is only reachable at `:streamQuery`, and the job
    posted it to `:query` -- where `AdkApp` serves session CRUD and nothing
    else. So derive the endpoint from the SDK rather than asserting a literal;
    the old pairing has to fail this.
    """
    from vertexai.agent_engines import AdkApp

    operations = AdkApp.register_operations(AdkApp.__new__(AdkApp))
    modes = [
        mode
        for mode, names in operations.items()
        if deploy_module.SCHEDULER_CLASS_METHOD in names
    ]

    assert modes == [
        "stream"
    ], f"{deploy_module.SCHEDULER_CLASS_METHOD} is not a stream operation of AdkApp"
    assert deploy_module.SCHEDULER_ENDPOINT == _ENDPOINT_FOR_MODE[modes[0]]
    assert deploy_module.SCHEDULER_CLASS_METHOD not in operations[""]


def test_the_old_scheduler_pairing_is_the_one_this_rules_out() -> None:
    """Guards the guard: `async_stream_query` at `:query` must be detectable as
    wrong, or the test above is only restating a constant.
    """
    from vertexai.agent_engines import AdkApp

    operations = AdkApp.register_operations(AdkApp.__new__(AdkApp))
    modes = [mode for mode, names in operations.items() if "async_stream_query" in names]

    assert modes == ["async_stream"]
    assert _ENDPOINT_FOR_MODE[modes[0]] != ":query"


def test_the_scheduler_uri_targets_the_streaming_endpoint() -> None:
    uri = deploy_module.scheduler_job_uri(
        "projects/1/locations/us-central1/reasoningEngines/2", "us-central1"
    )

    assert uri == (
        "https://us-central1-aiplatform.googleapis.com/v1/"
        "projects/1/locations/us-central1/reasoningEngines/2:streamQuery"
    )


def test_the_runbook_schedules_the_endpoint_the_code_declares() -> None:
    """The scheduler job lives only in the runbook, so the runbook is where it
    drifted from the SDK. Nothing else pins these two together.
    """
    runbook = (Path(deploy_module.__file__).parent / "RUNBOOK.md").read_text()
    targets = [line for line in runbook.splitlines() if line.strip().startswith("--uri=")]

    assert targets, "the runbook no longer shows a scheduler HTTP target"
    assert all(deploy_module.SCHEDULER_ENDPOINT in line for line in targets)
    assert f'"class_method":"{deploy_module.SCHEDULER_CLASS_METHOD}"' in runbook


# ---------------------------------------------------------------------------
# The report-freshness alert policy (RUNBOOK §8)
# ---------------------------------------------------------------------------

ALERT_POLICY = Path(deploy_module.__file__).parent / "alert_policy_report_freshness.json"

#: What the runbook promises the policy waits: 24h of aligned window plus a 2h
#: grace period. Alerting conditions cap `alignmentPeriod` at 24 hours, so this
#: is the only shape "26 hours" can take.
ALERT_WINDOW_SECONDS = 26 * 60 * 60


def _alert_condition() -> dict[str, Any]:
    policy = json.loads(ALERT_POLICY.read_text(encoding="utf-8"))
    conditions = policy["conditions"]
    assert len(conditions) == 1, "the runbook describes exactly one condition"
    return dict(conditions[0]["conditionThreshold"])


def test_the_alert_fires_after_the_twenty_six_hours_the_runbook_documents() -> None:
    """The number is split across two fields, which is exactly how a documented
    26 hours quietly becomes an actual 24."""
    condition = _alert_condition()
    aligned = int(condition["aggregations"][0]["alignmentPeriod"].removesuffix("s"))
    duration = int(str(condition["duration"]).removesuffix("s"))

    assert aligned + duration == ALERT_WINDOW_SECONDS
    assert aligned <= 24 * 60 * 60, "alerting conditions cap the alignment period at 24h"


def test_the_alert_treats_a_vanished_time_series_as_the_failure() -> None:
    """The whole point. A log-based counter writes no points when nothing
    matches, so "no report was written" *is* "the metric stopped existing" --
    and the default for missing data is to leave the condition unevaluated,
    i.e. to be as silent as the outage it is watching for.
    """
    condition = _alert_condition()

    assert condition["evaluationMissingData"] == "EVALUATION_MISSING_DATA_ACTIVE"
    assert condition["comparison"] == "COMPARISON_LT"
    assert condition["thresholdValue"] == 1


def test_the_runbook_applies_the_committed_policy_file() -> None:
    """Same failure mode as the scheduler job: a policy that lives half in a
    file and half in prose drifts in the half nothing checks.
    """
    runbook = (Path(deploy_module.__file__).parent / "RUNBOOK.md").read_text()
    policy = json.loads(ALERT_POLICY.read_text(encoding="utf-8"))
    metric = policy["conditions"][0]["conditionThreshold"]["filter"]

    assert "--policy-from-file=" in runbook
    assert ALERT_POLICY.name in runbook
    # The metric the policy reads has to be the one the runbook creates.
    assert "logging.googleapis.com/user/blogbrief_report_written" in metric
    assert "gcloud logging metrics create blogbrief_report_written" in runbook
    # The committed file ships a placeholder channel, so the runbook has to
    # replace it before creating the policy -- otherwise the policy is created
    # with nobody to notify, which fails exactly as silently as the outage the
    # alert exists to catch. The runbook does that with `jq` setting the field
    # structurally rather than `sed` rewriting the placeholder's text: `sed`
    # dies on macOS the moment `${CHANNEL}` is multi-line, which §8c's `$(…)`
    # capture readily produces. So what is pinned here is that the field is
    # a placeholder and that the runbook assigns it, not the literal string.
    assert policy["notificationChannels"] == [
        "projects/PROJECT_ID/notificationChannels/CHANNEL_ID"
    ]
    assert ".notificationChannels = [$ch]" in runbook
