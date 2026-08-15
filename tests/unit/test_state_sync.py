"""Unit tests for `PullStateAgent` / `PushStateAgent` (plan §4.2, M7).

Everything here runs against `FakeStorage`, an in-memory dictionary of objects
that records the exact call order. That order is the point of half these
tests: plan §4.2's atomicity claim is entirely about *when* the final object
name is written, and a fake that only recorded the final bytes could not tell a
safe upload from an unsafe one.

No GCS client is constructed and `google.cloud.storage` is never imported --
the agents take the client through their constructor, the same seam
`build_root_agent(fetcher=...)` uses for HTTP.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from google.adk.runners import InMemoryRunner
from google.genai import types as genai_types

from blogbrief import constants, logging_config
from blogbrief.config import Config
from blogbrief.errors import StateSyncError
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.state_sync import (
    PullStateAgent,
    PushStateAgent,
    checkpoint_wal,
    push_report,
    sidecar_paths,
    state_files,
)
from tests.conftest import make_config

APP_NAME = "blogbrief_m7_state_sync"
USER_ID = "test-user"


def leave_a_warm_container(path: Path, *, database: bytes | None = b"yesterday") -> None:
    """Recreate what a previous run leaves in a reused container's /tmp.

    Agent Engine reuses warm containers, so `/tmp/blogbrief/` can already hold
    a database *and* its WAL sidecars when the next run's pull starts. Written
    as plain bytes rather than by opening SQLite on purpose: closing the last
    connection to a WAL database makes SQLite delete the sidecars itself, which
    would erase the exact condition under test.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if database is not None:
        path.write_bytes(database)
    for sidecar in sidecar_paths(path):
        sidecar.write_bytes(b"stale-" + sidecar.name.encode())


@dataclass
class FakeStorage:
    """An in-memory bucket that remembers every call, in order."""

    objects: dict[str, bytes] = field(default_factory=dict)
    calls: list[tuple[str, ...]] = field(default_factory=list)
    fail_upload_of: str | None = None
    fail_copy_of: str | None = None
    fail_delete: bool = False

    def exists(self, object_name: str) -> bool:
        self.calls.append(("exists", object_name))
        return object_name in self.objects

    def download(self, object_name: str, destination: Path) -> None:
        self.calls.append(("download", object_name, str(destination)))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.objects[object_name])

    def upload(self, object_name: str, source: Path) -> None:
        self.calls.append(("upload", object_name, str(source)))
        if self.fail_upload_of is not None and self.fail_upload_of in object_name:
            raise RuntimeError("simulated mid-upload network failure")
        self.objects[object_name] = source.read_bytes()

    def copy(self, source_object: str, destination_object: str) -> None:
        self.calls.append(("copy", source_object, destination_object))
        if self.fail_copy_of is not None and self.fail_copy_of in destination_object:
            raise RuntimeError("simulated copy failure")
        self.objects[destination_object] = self.objects[source_object]

    def delete(self, object_name: str) -> None:
        self.calls.append(("delete", object_name))
        if self.fail_delete:
            raise RuntimeError("simulated delete failure")
        self.objects.pop(object_name, None)

    def names(self, kind: str) -> list[str]:
        return [call[1] for call in self.calls if call[0] == kind]


def gcs_config(tmp_path: Path, **gcs: Any) -> Config:
    data = {"bucket": "blogbrief-state", **gcs}
    return make_config(tmp_path, gcs=data)


def drive(agent: Any, *, initial_state: dict[str, Any] | None = None) -> dict[str, Any]:
    return asyncio.run(_drive(agent, initial_state or {}))


async def _drive(agent: Any, initial_state: dict[str, Any]) -> dict[str, Any]:
    runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
    await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id="s1", state=initial_state
    )
    message = genai_types.Content(role="user", parts=[genai_types.Part(text="sync")])
    async for _event in runner.run_async(
        user_id=USER_ID, session_id="s1", new_message=message
    ):
        pass
    session = await runner.session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id="s1"
    )
    return dict(session.state) if session is not None else {}


# ---------------------------------------------------------------------------
# Object naming
# ---------------------------------------------------------------------------


def test_object_names_follow_the_configured_prefix(tmp_path: Path) -> None:
    files = state_files(gcs_config(tmp_path, prefix="deploy-a"))
    assert [item.object_name for item in files] == [
        "deploy-a/state/blogbrief.db",
        "deploy-a/state/blogwatcher.db",
    ]


def test_without_a_prefix_objects_sit_at_the_bucket_root(tmp_path: Path) -> None:
    files = state_files(gcs_config(tmp_path))
    assert [item.object_name for item in files] == [
        constants.GCS_APPLICATION_DATABASE_OBJECT,
        constants.GCS_BLOGWATCHER_DATABASE_OBJECT,
    ]


def test_the_local_paths_are_the_configured_database_paths(tmp_path: Path) -> None:
    config = gcs_config(tmp_path)
    files = state_files(config)
    assert [str(item.local_path) for item in files] == [
        config.paths.application_database,
        config.paths.blogwatcher_database,
    ]


# ---------------------------------------------------------------------------
# Pull
# ---------------------------------------------------------------------------


def test_a_first_deploy_finds_no_state_objects_and_continues(tmp_path: Path) -> None:
    """Plan §4.2's normal first-deploy condition: missing is not an error."""
    config = gcs_config(tmp_path)
    storage = FakeStorage()

    state = drive(PullStateAgent(config=config, client=storage))

    summary = state[state_keys.STATE_PULL]
    assert summary["downloaded"] == 0
    assert summary["missing"] == 2
    assert sorted(summary["missing_files"]) == ["application", "blogwatcher"]
    assert storage.names("download") == []
    assert not Path(config.paths.application_database).exists()


def test_a_pull_writes_both_databases_to_their_configured_paths(tmp_path: Path) -> None:
    config = gcs_config(tmp_path, prefix="p")
    storage = FakeStorage(
        objects={
            "p/state/blogbrief.db": b"application-bytes",
            "p/state/blogwatcher.db": b"blogwatcher-bytes",
        }
    )

    state = drive(PullStateAgent(config=config, client=storage))

    assert Path(config.paths.application_database).read_bytes() == b"application-bytes"
    assert Path(config.paths.blogwatcher_database).read_bytes() == b"blogwatcher-bytes"
    assert state[state_keys.STATE_PULL]["downloaded"] == 2
    assert state[state_keys.STATE_PULL]["missing"] == 0


def test_a_pull_creates_the_parent_directory(tmp_path: Path) -> None:
    """The deployed container starts with nothing but a writable /tmp."""
    nested = tmp_path / "does" / "not" / "exist"
    config = make_config(
        tmp_path,
        gcs={"bucket": "b"},
        paths={
            "blogwatcher_binary": "blogwatcher",
            "blogwatcher_database": str(nested / "blogwatcher.db"),
            "application_database": str(nested / "blogbrief.db"),
            "reports_directory": str(tmp_path / "reports"),
            "lock_file": str(tmp_path / "blogbrief.lock"),
        },
    )
    storage = FakeStorage(objects={constants.GCS_APPLICATION_DATABASE_OBJECT: b"x"})

    drive(PullStateAgent(config=config, client=storage))

    assert (nested / "blogbrief.db").read_bytes() == b"x"


def test_one_missing_object_does_not_stop_the_other_from_downloading(
    tmp_path: Path,
) -> None:
    config = gcs_config(tmp_path)
    storage = FakeStorage(objects={constants.GCS_BLOGWATCHER_DATABASE_OBJECT: b"bw"})

    state = drive(PullStateAgent(config=config, client=storage))

    assert state[state_keys.STATE_PULL]["downloaded_files"] == ["blogwatcher"]
    assert state[state_keys.STATE_PULL]["missing_files"] == ["application"]


def test_a_pull_removes_the_sidecars_a_previous_run_left_in_the_container(
    tmp_path: Path,
) -> None:
    """The 2026-07-30 outage, as an assertion.

    The pull overwrote `blogbrief.db` and left the previous run's `-wal`/`-shm`
    beside it. SQLite validates the shared-memory index against the database
    header when it opens, so alembic's very first `PRAGMA table_info` raised
    `database disk image is malformed` -- on a database whose bytes in GCS were
    provably fine.
    """
    config = gcs_config(tmp_path)
    database = Path(config.paths.application_database)
    leave_a_warm_container(database)
    storage = FakeStorage(objects={constants.GCS_APPLICATION_DATABASE_OBJECT: b"today"})

    drive(PullStateAgent(config=config, client=storage))

    assert database.read_bytes() == b"today"
    assert [sidecar for sidecar in sidecar_paths(database) if sidecar.exists()] == []


def test_a_pull_clears_the_blogwatcher_sidecars_too(tmp_path: Path) -> None:
    """BlogWatcher is a separate Go process writing its own WAL, on the same
    reused filesystem, with the same failure mode."""
    config = gcs_config(tmp_path)
    database = Path(config.paths.blogwatcher_database)
    leave_a_warm_container(database)
    storage = FakeStorage(objects={constants.GCS_BLOGWATCHER_DATABASE_OBJECT: b"bw"})

    drive(PullStateAgent(config=config, client=storage))

    assert database.read_bytes() == b"bw"
    assert [sidecar for sidecar in sidecar_paths(database) if sidecar.exists()] == []


def test_a_missing_object_still_clears_the_stale_local_database(tmp_path: Path) -> None:
    """"Starting from a fresh local database" has to mean it.

    The `_pull` docstring's first-deploy path continues past a missing object so
    the pipeline can build a new database. On a warm container that promise is
    only true if the old one is removed first -- otherwise the run silently
    adopts a database nobody pulled, and pushes it back over the missing object
    as if it were state.
    """
    config = gcs_config(tmp_path)
    database = Path(config.paths.application_database)
    leave_a_warm_container(database)

    state = drive(PullStateAgent(config=config, client=FakeStorage()))

    assert state[state_keys.STATE_PULL]["missing_files"] == ["application", "blogwatcher"]
    assert not database.exists()
    assert [sidecar for sidecar in sidecar_paths(database) if sidecar.exists()] == []


def test_the_pull_stage_configures_logging_for_the_rest_of_the_run(
    tmp_path: Path,
) -> None:
    """The deployed pipeline's first line of code is its only startup hook.

    Agent Engine unpickles the agent and never imports the deployment
    entrypoint, so nothing configured at packaging time runs in the container.
    `PullStateAgent` is the first stage the unpickled agent executes, which
    makes it the one place that can give every stage after it somewhere to log
    -- including its own "pulled ..." line, whose absence is why the
    2026-07-30 pull failure could not be seen in Cloud Logging.
    """
    logger = logging.getLogger(logging_config.ROOT_LOGGER_NAME)
    saved = list(logger.handlers)
    logger.handlers.clear()
    try:
        drive(PullStateAgent(config=gcs_config(tmp_path), client=FakeStorage()))
        assert logger.handlers, "the pull stage left blogbrief.* logging nowhere to go"
    finally:
        logger.handlers[:] = saved


def test_a_download_failure_is_a_state_sync_error(tmp_path: Path) -> None:
    """A present-but-unreadable object is a real failure, unlike an absent one."""

    class Broken(FakeStorage):
        def download(self, object_name: str, destination: Path) -> None:
            raise RuntimeError("403 from the bucket")

    config = gcs_config(tmp_path)
    storage = Broken(objects={constants.GCS_APPLICATION_DATABASE_OBJECT: b"x"})

    with pytest.raises(StateSyncError) as excinfo:
        drive(PullStateAgent(config=config, client=storage))

    assert "application" in str(excinfo.value)
    assert excinfo.value.error_code == "STATE_SYNC_FAILED"


# ---------------------------------------------------------------------------
# Push
# ---------------------------------------------------------------------------


def write_databases(config: Config) -> None:
    for path in (config.paths.application_database, config.paths.blogwatcher_database):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"database-" + Path(path).name.encode())


def test_a_push_uploads_to_a_temp_object_then_copies_then_deletes(
    tmp_path: Path,
) -> None:
    """Plan §4.2's atomic-ish upload, asserted as an *ordering*."""
    config = gcs_config(tmp_path)
    write_databases(config)
    storage = FakeStorage()

    drive(PushStateAgent(config=config, client=storage))

    application = constants.GCS_APPLICATION_DATABASE_OBJECT
    temp = application + constants.GCS_TEMP_OBJECT_SUFFIX
    steps = [call for call in storage.calls if application in call[1]]
    assert steps[:3] == [
        ("upload", temp, config.paths.application_database),
        ("copy", temp, application),
        ("delete", temp),
    ]


def test_a_push_leaves_no_temporary_objects_behind(tmp_path: Path) -> None:
    config = gcs_config(tmp_path)
    write_databases(config)
    storage = FakeStorage()

    drive(PushStateAgent(config=config, client=storage))

    assert sorted(storage.objects) == [
        constants.GCS_APPLICATION_DATABASE_OBJECT,
        constants.GCS_BLOGWATCHER_DATABASE_OBJECT,
    ]
    assert storage.objects[constants.GCS_APPLICATION_DATABASE_OBJECT] == (
        b"database-blogbrief.db"
    )


def test_a_push_uploads_the_rendered_report_from_session_state(tmp_path: Path) -> None:
    config = gcs_config(tmp_path, prefix="p")
    write_databases(config)
    report = tmp_path / "reports" / "2026-07-27.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("# Briefing\n", encoding="utf-8")
    storage = FakeStorage()

    state = drive(
        PushStateAgent(config=config, client=storage),
        initial_state={state_keys.REPORT_PATH: str(report)},
    )

    assert storage.objects["p/reports/2026-07-27.md"] == b"# Briefing\n"
    assert state[state_keys.STATE_PUSH]["uploaded"] == 3


def test_push_report_uploads_one_report_on_its_own(tmp_path: Path) -> None:
    """`RenderReportAgent`'s early upload, without the rest of the push.

    The report has to be able to reach GCS without the databases and without
    the stage that normally carries it, because on 2026-08-14 that stage never
    got to run (see the module docstring).
    """
    config = gcs_config(tmp_path, prefix="p")
    report = tmp_path / "reports" / "2026-08-14.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("# Briefing\n", encoding="utf-8")
    storage = FakeStorage()

    object_name = push_report(config, report, client=storage)

    assert object_name == "p/reports/2026-08-14.md"
    assert storage.objects["p/reports/2026-08-14.md"] == b"# Briefing\n"
    # Same atomic dance as every other upload, not a shortcut past it.
    assert storage.names("upload") == ["p/reports/2026-08-14.md.uploading"]
    assert storage.names("delete") == ["p/reports/2026-08-14.md.uploading"]


def test_the_early_report_upload_targets_the_object_the_push_stage_uses(
    tmp_path: Path,
) -> None:
    """The two uploads must overwrite each other, not sit side by side."""
    config = gcs_config(tmp_path, prefix="p")
    write_databases(config)
    report = tmp_path / "reports" / "2026-08-14.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("# Briefing\n", encoding="utf-8")
    storage = FakeStorage()

    push_report(config, report, client=storage)
    drive(
        PushStateAgent(config=config, client=storage),
        initial_state={state_keys.REPORT_PATH: str(report)},
    )

    reports = [name for name in storage.objects if "/reports/" in name]
    assert reports == ["p/reports/2026-08-14.md"]


def test_push_report_refuses_a_report_that_is_not_there(tmp_path: Path) -> None:
    config = gcs_config(tmp_path)
    storage = FakeStorage()

    with pytest.raises(StateSyncError, match="no report to upload"):
        push_report(config, tmp_path / "reports" / "missing.md", client=storage)

    assert storage.calls == []


def test_a_push_without_a_report_still_uploads_both_databases(tmp_path: Path) -> None:
    config = gcs_config(tmp_path)
    write_databases(config)
    storage = FakeStorage()

    state = drive(PushStateAgent(config=config, client=storage))

    assert state[state_keys.STATE_PUSH]["uploaded"] == 2
    assert state[state_keys.STATE_PUSH]["skipped"] == 0


def test_a_file_that_does_not_exist_locally_is_skipped_not_failed(
    tmp_path: Path,
) -> None:
    config = gcs_config(tmp_path)
    Path(config.paths.application_database).write_bytes(b"only-this-one")
    storage = FakeStorage()

    state = drive(PushStateAgent(config=config, client=storage))

    assert state[state_keys.STATE_PUSH]["uploaded_files"] == ["application"]
    assert state[state_keys.STATE_PUSH]["skipped_files"] == ["blogwatcher"]


def test_a_failed_upload_leaves_the_previous_state_object_untouched(
    tmp_path: Path,
) -> None:
    """The property the temp-then-copy dance exists for."""
    config = gcs_config(tmp_path)
    write_databases(config)
    application = constants.GCS_APPLICATION_DATABASE_OBJECT
    storage = FakeStorage(
        objects={application: b"yesterday"}, fail_upload_of=application
    )

    with pytest.raises(StateSyncError):
        drive(PushStateAgent(config=config, client=storage))

    assert storage.objects[application] == b"yesterday"
    assert storage.names("copy") == []


def test_a_failed_copy_also_leaves_the_previous_state_object_untouched(
    tmp_path: Path,
) -> None:
    config = gcs_config(tmp_path)
    write_databases(config)
    application = constants.GCS_APPLICATION_DATABASE_OBJECT
    storage = FakeStorage(objects={application: b"yesterday"}, fail_copy_of=application)

    with pytest.raises(StateSyncError):
        drive(PushStateAgent(config=config, client=storage))

    assert storage.objects[application] == b"yesterday"


def test_a_failed_temp_delete_does_not_fail_the_run(tmp_path: Path) -> None:
    """The object is already in place; a stray temp is tomorrow's overwrite."""
    config = gcs_config(tmp_path)
    write_databases(config)
    storage = FakeStorage(fail_delete=True)

    state = drive(PushStateAgent(config=config, client=storage))

    assert state[state_keys.STATE_PUSH]["uploaded"] == 2
    assert storage.objects[constants.GCS_APPLICATION_DATABASE_OBJECT] == (
        b"database-blogbrief.db"
    )


# ---------------------------------------------------------------------------
# WAL handling
# ---------------------------------------------------------------------------


def test_the_wal_is_folded_into_the_db_file_before_it_is_uploaded(
    tmp_path: Path,
) -> None:
    """Uploading only the `.db` file has to be enough (see the module docstring)."""
    config = gcs_config(tmp_path)
    database = Path(config.paths.application_database)
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("CREATE TABLE t (v TEXT)")
    connection.execute("INSERT INTO t VALUES ('committed-into-the-wal')")
    connection.commit()
    connection.close()
    Path(config.paths.blogwatcher_database).write_bytes(b"bw")

    storage = FakeStorage()
    drive(PushStateAgent(config=config, client=storage))

    uploaded = tmp_path / "roundtrip.db"
    uploaded.write_bytes(storage.objects[constants.GCS_APPLICATION_DATABASE_OBJECT])
    restored = sqlite3.connect(uploaded)
    try:
        rows = restored.execute("SELECT v FROM t").fetchall()
    finally:
        restored.close()
    assert rows == [("committed-into-the-wal",)]


def test_a_push_does_not_leave_sidecars_for_the_next_run_to_trip_over(
    tmp_path: Path,
) -> None:
    """The other end of the 2026-07-30 fix.

    The pull is what guarantees a clean start; this is what stops the container
    this run leaves warm from carrying the trap in the first place. Safe only
    because the push is last: the checkpoint has folded the WAL into the `.db`
    file and the bytes are already in GCS by the time these are unlinked.
    """
    config = gcs_config(tmp_path)
    write_databases(config)
    application = Path(config.paths.application_database)
    for sidecar in sidecar_paths(application):
        sidecar.write_bytes(b"")
    storage = FakeStorage()

    state = drive(PushStateAgent(config=config, client=storage))

    assert state[state_keys.STATE_PUSH]["uploaded"] == 2
    assert application.read_bytes() == b"database-blogbrief.db"
    assert [sidecar for sidecar in sidecar_paths(application) if sidecar.exists()] == []


def test_checkpointing_a_missing_file_is_a_no_op(tmp_path: Path) -> None:
    assert checkpoint_wal(tmp_path / "absent.db") is False


def test_checkpointing_a_non_database_file_does_not_raise(tmp_path: Path) -> None:
    """Best-effort by design: a push must not die on a checkpoint."""
    junk = tmp_path / "not-a-database.db"
    junk.write_bytes(b"this is not SQLite")
    assert checkpoint_wal(junk) is False
