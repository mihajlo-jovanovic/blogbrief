"""`PullStateAgent` / `PushStateAgent`: GCS-synced SQLite (plan §3, §4.2).

Agent Engine's runtime is ephemeral and request-scoped, so the two SQLite
databases a run reads and writes cannot simply live on disk between runs. Plan
§4.2 resolves that with the cheapest thing that works: **download both `.db`
files at the start of a run, upload them (and the rendered report) at the end**.
It is safe because exactly one scheduled run writes per day, and it keeps the
local and deployed code paths identical -- every stage in between still talks
to ordinary local SQLite.

    PullStateAgent    gs://<bucket>/<prefix>/state/*.db  -> paths.*_database
    ... the whole pipeline, unchanged ...
    PushStateAgent    paths.*_database + report file     -> gs://<bucket>/...

### Local mode is not "a no-op", it is *absent*

`agent.build_root_agent` only constructs these stages when `gcs.bucket` is
configured. A local `blogbrief run` therefore does not merely skip the sync, it
never builds the objects, never imports `google.cloud.storage`, and never needs
credentials. That is stronger than a runtime `if` and it is what keeps M6's
local behaviour byte-identical.

### Upload is atomic-ish, in the plan's exact words

Plan §4.2: "Upload is last-step and atomic-ish (upload to temp object, then
copy over) so a mid-run crash leaves the previous day's state intact." So each
object is written in three steps -- upload to `<name>.uploading`, server-side
copy onto `<name>`, delete the temp. GCS object writes are themselves atomic,
so the only window is between the copy and the delete, and losing there leaves
a stray temp object rather than a truncated database. `PushStateAgent` runs
after `RenderReportAgent`, which finalizes the `runs` row (spec 11.15 step 6),
so what is uploaded is a closed-out database.

### WAL sidecars are checkpointed before upload

SQLAlchemy leaves `blogbrief.db-wal` and `blogbrief.db-shm` next to the
database, and BlogWatcher's Go process does the same for its own. Uploading
only `blogbrief.db` while committed pages still sit in the `-wal` file would
ship a database missing today's writes. Before each upload this stage opens a
short-lived `sqlite3` connection and runs `PRAGMA wal_checkpoint(TRUNCATE)`,
which folds the WAL back into the main file and truncates it -- after which the
single `.db` file is complete on its own and the sidecars carry nothing. The
checkpoint is best-effort: a database that is not in WAL mode, or one no
process has ever written, returns without doing anything, and a locked one
must not fail an otherwise finished run.

### ...and deleted outright before every download (2026-07-30)

Checkpointing before upload is only half of it. Agent Engine **reuses warm
containers**, so a run can start on a filesystem a *previous* run left behind:
`/tmp/blogbrief/blogbrief.db-wal` and `-shm` still sitting next to the database
the pull is about to overwrite. SQLite validates the `-shm` index against the
`.db` header when it opens, and a header from today's download beside a
shared-memory index from yesterday's run is not a mismatch it repairs -- it is
`sqlite3.DatabaseError: database disk image is malformed`, which is how the
2026-07-30 run died 1.3 seconds in, at alembic's first `PRAGMA table_info`. The
databases in GCS were fine (`PRAGMA integrity_check` said `ok` on both); the
corruption existed only in the container.

So `_pull` deletes the destination *and* both sidecars before every download,
and does it whether or not the object turns out to exist -- a stale local
database on the missing-object path would otherwise be silently reused as if it
had been pulled, which is worse than the crash. `_push` removes the sidecars
again after a successful upload, so a container this run leaves warm is not
already carrying the trap.

### The report is uploaded twice, on purpose (2026-08-14)

The push is the last thing a run does, which for sixteen days was merely a
tidy ordering and on 2026-08-14 turned out to be a liability. Both runs that
day rendered a report, logged `state push starting`, and then stopped dead --
no traceback, no temp object, `state/` untouched. Every dashboard reported
success and two finished briefs died in `/tmp`.

The cause is not in this module, and is **still open with Google** as
issuetracker 546627202. What is established: the serving container is killed
outright -- no `Shutting down`, no `Finished server process`, no traceback on
any failure -- and the kill lands at a point that has moved earlier over time
(the final upload on 08-14; two minutes in, mid-extraction, on 08-15). When it
lands after the render, the invocation's async generator is cancelled and the
cancellation surfaces at the next `await`, which at the end of this pipeline is
the push; `CancelledError` unwinds silently. That is the shape these defences
are for.

Resist the urge to write down a tidier cause here. An earlier version of this
docstring asserted that Agent Engine "tore the response stream down mid-run",
inferred from a `UNAVAILABLE: Stream removed (Socket closed)` seen by a client
consuming the stream. That is the client-side *symptom* of the container
going away, and reading it as the cause survived exactly one more day. Three
hypotheses have died here already -- instance replacement (a successful run
booted eight workers mid-flight), stream idle timeout (a longer run succeeded
the day before a shorter one failed), and OOM (the same workload peaks at
284 MB against a 4 GiB allocation).

One of those three is back, in a *narrower* form. What died was "the stream
times out on total elapsed time", which a longer successful run does refute.
What 2026-08-22 produced is evidence for a timeout on the **gap between
events**: the client's socket closed 60.7s after the last ADK event while the
container went on working and logging for another 91 seconds. Every stage emits
exactly one event, at its boundary, so a 147-second `classify` is 147 seconds of
silence. `sub_agents/base.with_heartbeat` carries the evidence, the fix, and the
caveat that one data point still cannot separate a ~60s idle gap from a ~64s
total-elapsed limit.

Two defences, because neither is sufficient alone:

1. **`RenderReportAgent` uploads the report as soon as it is written**, before
   it yields its event, via `push_report`. The brief is the one artifact a
   rerun cannot cheaply reproduce, so it stops waiting on a stage boundary and
   an event round-trip to become durable.
2. **This stage's push is shielded and both failure paths are logged.** The
   databases still upload here, and the report uploads again -- idempotently,
   onto the same object name -- so a failed early upload still has a second
   chance.

That narrows the window rather than closing it: work done inside a streamed
generator is only ever as durable as the stream. Closing it properly means not
performing the durable write inside the invocation at all -- but the right
design depends on what is killing the container, so it waits on Google.

Neither defence helps a run killed *before* the render, which is what happened
on 2026-08-15: no report existed to save. Do not read a quiet log as evidence
that these worked.

### The storage seam

Everything above is expressed against `StorageClient`, a five-method protocol.
The production implementation (`GcsStorageClient`) imports
`google.cloud.storage` **inside** its constructor, so importing this module --
which `blogbrief.agent` does unconditionally -- costs nothing and requires no
credentials. Tests inject a fake, exactly as `build_root_agent`'s `fetcher:`
parameter does for HTTP.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import AsyncGenerator, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from pydantic import PrivateAttr

from blogbrief import constants
from blogbrief.config import GCS, Config
from blogbrief.errors import StateSyncError
from blogbrief.logging_config import ensure_logging_configured, get_logger
from blogbrief.memory_probe import RUN_START, log_memory
from blogbrief.sub_agents import state_keys
from blogbrief.sub_agents.base import heartbeat_interval_seconds, stage_event, with_heartbeat

_logger = get_logger("sub_agents.state_sync")

PULL_AGENT_NAME = "pull_state"
PUSH_AGENT_NAME = "push_state"


# ---------------------------------------------------------------------------
# The storage seam
# ---------------------------------------------------------------------------


@runtime_checkable
class StorageClient(Protocol):
    """The five object-store operations these two stages need.

    Deliberately smaller than `google.cloud.storage.Bucket`: a bucket is fixed
    at construction, paths are `str` keys and local `Path`s, and nothing here
    exposes blobs, generations, or metadata. That is what makes the test fake
    twenty lines long and the production adapter thirty.
    """

    def exists(self, object_name: str) -> bool:
        """Whether an object exists. A missing state object is normal."""

    def download(self, object_name: str, destination: Path) -> None:
        """Download `object_name` onto `destination`, creating parents."""

    def upload(self, object_name: str, source: Path) -> None:
        """Upload `source` to `object_name`, overwriting it."""

    def copy(self, source_object: str, destination_object: str) -> None:
        """Server-side copy within the bucket, overwriting the destination."""

    def delete(self, object_name: str) -> None:
        """Delete an object. Deleting a missing object is not an error."""


class GcsStorageClient:
    """`StorageClient` over one Google Cloud Storage bucket.

    The `google.cloud.storage` import lives in `__init__` rather than at module
    scope on purpose: this module is imported by `blogbrief.agent` on every
    local run, and a local run has no bucket, no credentials, and no reason to
    pull in the GCS client stack.
    """

    def __init__(self, bucket_name: str, *, client: Any | None = None) -> None:
        # `import google.cloud.storage`, not `from google.cloud import
        # storage`: `google.cloud` is a namespace package, and mypy rejects the
        # attribute form on it. Both are lazy -- see the class docstring.
        import google.cloud.storage as gcs_storage  # noqa: PLC0415

        self._client = client if client is not None else gcs_storage.Client()
        self._bucket = self._client.bucket(bucket_name)
        self._bucket_name = bucket_name

    @property
    def bucket_name(self) -> str:
        return self._bucket_name

    def exists(self, object_name: str) -> bool:
        return bool(self._bucket.blob(object_name).exists(self._client))

    def download(self, object_name: str, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._bucket.blob(object_name).download_to_filename(str(destination))

    def upload(self, object_name: str, source: Path) -> None:
        self._bucket.blob(object_name).upload_from_filename(str(source))

    def copy(self, source_object: str, destination_object: str) -> None:
        self._bucket.copy_blob(
            self._bucket.blob(source_object), self._bucket, destination_object
        )

    def delete(self, object_name: str) -> None:
        self._bucket.blob(object_name).delete(if_generation_match=None)


def build_storage_client(gcs: GCS) -> StorageClient:
    """The default factory: a real GCS client for the configured bucket."""
    if not gcs.enabled:  # pragma: no cover - guarded by build_root_agent
        raise StateSyncError("gcs.bucket is not configured; there is nothing to sync with")
    return GcsStorageClient(gcs.bucket_name)


# ---------------------------------------------------------------------------
# What gets synced
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _StateFile:
    """One local file and the object name it is mirrored to."""

    label: str
    local_path: Path
    object_name: str


def state_files(config: Config) -> tuple[_StateFile, ...]:
    """The two SQLite databases, in the order they are synced.

    Both directions use this list, so a pull and a push can never disagree
    about which local path corresponds to which object.
    """
    return (
        _StateFile(
            label="application",
            local_path=Path(config.paths.application_database),
            object_name=config.gcs.object_name(constants.GCS_APPLICATION_DATABASE_OBJECT),
        ),
        _StateFile(
            label="blogwatcher",
            local_path=Path(config.paths.blogwatcher_database),
            object_name=config.gcs.object_name(constants.GCS_BLOGWATCHER_DATABASE_OBJECT),
        ),
    )


#: The two files SQLite keeps beside a WAL-mode database. They are not
#: independent caches: the `-shm` file indexes the `-wal` file, and both are
#: cross-checked against the `.db` header on open, so the three are only ever
#: valid as a set. Replacing one of them alone is what produces "database disk
#: image is malformed" (see the module docstring).
SQLITE_SIDECAR_SUFFIXES = ("-wal", "-shm")


def sidecar_paths(path: Path) -> tuple[Path, ...]:
    """`<name>-wal` and `<name>-shm` for a database at `path`.

    Suffix *appended to the whole filename*, not `Path.with_suffix`: SQLite
    names them `blogbrief.db-wal`, not `blogbrief-wal.db`.
    """
    return tuple(path.with_name(path.name + suffix) for suffix in SQLITE_SIDECAR_SUFFIXES)


def clear_database_files(path: Path, *, include_database: bool = True) -> tuple[Path, ...]:
    """Delete a SQLite database and/or its sidecars, returning what went.

    Best-effort in the same sense `checkpoint_wal` is: a file that cannot be
    unlinked is logged and stepped past rather than raised on. On the pull side
    that is the right trade because the download immediately afterwards is the
    thing that must succeed, and it will report its own failure; on the push
    side the upload has already happened by the time this runs.
    """
    targets = (path, *sidecar_paths(path)) if include_database else sidecar_paths(path)
    removed: list[Path] = []
    for target in targets:
        try:
            target.unlink()
        except FileNotFoundError:
            continue
        except OSError as exc:  # pragma: no cover - a read-only or busy /tmp
            _logger.warning("could not remove %s: %s", target, exc)
            continue
        removed.append(target)
    return tuple(removed)


def upload_atomically(client: StorageClient, item: _StateFile) -> None:
    """Upload -> server-side copy -> delete the temp (plan §4.2).

    A failure in the first two steps leaves the previous object untouched,
    which is the property the whole dance exists for. A failure in the third
    leaves a stray temp object that the next run overwrites, so it is logged
    rather than raised.

    Module-level rather than a `PushStateAgent` method because
    `RenderReportAgent` uploads the report through it too (see `push_report`).
    """
    temp_name = item.object_name + constants.GCS_TEMP_OBJECT_SUFFIX
    try:
        client.upload(temp_name, item.local_path)
        client.copy(temp_name, item.object_name)
    except Exception as exc:  # noqa: BLE001 - the GCS SDK raises anything
        raise StateSyncError(
            f"could not upload the {item.label} file to {item.object_name}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    try:
        client.delete(temp_name)
    except Exception as exc:  # noqa: BLE001 - the object is already in place
        _logger.warning("could not delete the temporary object %s: %s", temp_name, exc)
    _logger.info(
        "pushed %s -> %s (%d bytes)",
        item.local_path,
        item.object_name,
        _size_of(item.local_path),
    )


def report_state_file(config: Config, report_path: Path) -> _StateFile:
    """The object a rendered report is mirrored to.

    Shared so that the early upload in `RenderReportAgent` and the trailing one
    in `PushStateAgent` can never disagree about the object name -- the second
    must overwrite the first, not sit beside it.
    """
    return _StateFile(
        label="report",
        local_path=report_path,
        object_name=config.gcs.object_name(
            f"{constants.GCS_REPORTS_PREFIX}/{report_path.name}"
        ),
    )


def push_report(
    config: Config, report_path: Path, *, client: StorageClient | None = None
) -> str:
    """Upload one rendered report, returning the object name written.

    The report is the run's only irreplaceable artifact -- the databases can be
    rebuilt by re-running, the brief cannot without paying for the LLM stages
    again -- so it is persisted here, the instant it exists, rather than waiting
    for the trailing `PushStateAgent`. See the module docstring on 2026-08-14.
    """
    item = report_state_file(config, report_path)
    if not item.local_path.is_file():
        raise StateSyncError(f"there is no report to upload at {item.local_path}")
    upload_atomically(client or build_storage_client(config.gcs), item)
    return item.object_name


def checkpoint_wal(path: Path) -> bool:
    """Fold a SQLite database's write-ahead log back into the `.db` file.

    Returns whether the checkpoint ran. Best-effort by design (see the module
    docstring): a missing file, a database in journal mode, or one another
    process holds a write lock on all return `False` rather than raising, since
    the alternative is failing a run that has already produced its report.
    """
    if not path.is_file():
        return False
    try:
        connection = sqlite3.connect(str(path), timeout=5.0)
        try:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            connection.close()
    except sqlite3.Error as exc:
        _logger.warning("could not checkpoint %s before upload: %s", path, exc)
        return False
    return True


# ---------------------------------------------------------------------------
# The stages
# ---------------------------------------------------------------------------


class _StateSyncAgent(BaseAgent):
    """Shared construction for the two sync stages.

    Not an `IngestionStageAgent`: that base's `_activate_run` reads `run_id`
    out of session state to bind logging and run bookkeeping to a `runs` row,
    and `PullStateAgent` runs before the database holding that row has even
    been downloaded.
    """

    _config: Config = PrivateAttr()
    _client: StorageClient | None = PrivateAttr(default=None)

    def __init__(
        self,
        *,
        config: Config,
        name: str,
        client: StorageClient | None = None,
    ) -> None:
        super().__init__(name=name)
        self._config = config
        self._client = client

    @property
    def config(self) -> Config:
        return self._config

    def _storage(self) -> StorageClient:
        """The injected client, or a real one built on first use.

        Lazy so that assembling the pipeline -- which `blogbrief validate` and
        every test do -- never constructs a GCS client or looks for credentials.
        """
        if self._client is None:
            self._client = build_storage_client(self._config.gcs)
        return self._client


class PullStateAgent(_StateSyncAgent):
    """Downloads the two SQLite databases from GCS (plan §4.2)."""

    def __init__(
        self,
        *,
        config: Config,
        name: str = PULL_AGENT_NAME,
        client: StorageClient | None = None,
    ) -> None:
        super().__init__(config=config, name=name, client=client)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        # The first line of BlogBrief code a deployed run executes, and
        # therefore the only place that can make the rest of the run visible.
        # Agent Engine unpickles the agent and never imports the deployment
        # entrypoint, so there is no startup hook to configure logging from
        # (`logging_config` explains this at length). Without it, everything
        # below -- including the "pulled ... -> ... bytes" line, whose absence
        # is what made the 2026-07-30 pull failure impossible to see -- goes
        # nowhere at all.
        ensure_logging_configured()

        # Immediately after logging is configurable and before this run touches
        # anything. In a warm container this line reports what the *previous*
        # invocation left resident, which is the across-run leak measured
        # directly -- and, on the OOM hypothesis, the number that predicts
        # whether this run is one of the ones that gets killed. `memory_probe`
        # has the 2026-08-22 warm/fresh evidence this exists to test.
        log_memory(RUN_START)

        files = state_files(self.config)
        _logger.info(
            "state pull starting: bucket=%s objects=%s",
            self.config.gcs.bucket_name,
            ", ".join(item.object_name for item in files),
        )

        # Two GCS downloads, heartbeated for the same reason `stage_event` is a
        # free function: these stages are not `IngestionStageAgent`s, so they
        # call `with_heartbeat` directly rather than inheriting `_with_heartbeat`.
        work = with_heartbeat(
            self.name,
            ctx,
            asyncio.to_thread(self._pull, files),
            interval_seconds=heartbeat_interval_seconds(self.config),
        )
        async for beat in work:
            yield beat
        summary: dict[str, Any] = work.result

        _logger.info(
            "state pull finished: %d downloaded, %d missing (first deploy for those)",
            summary["downloaded"],
            summary["missing"],
        )
        yield stage_event(
            self.name,
            ctx,
            text=(
                f"Pulled {summary['downloaded']} state file(s) from "
                f"gs://{self.config.gcs.bucket_name}; {summary['missing']} not present yet."
            ),
            state_delta={state_keys.STATE_PULL: summary},
        )

    def _pull(self, files: Iterable[_StateFile]) -> dict[str, Any]:
        """The blocking half, off the event loop.

        A missing object is the documented first-deploy condition (plan §4.2)
        and is logged, counted, and stepped past: the pipeline then creates a
        fresh local database, exactly as the very first local run did.
        """
        client = self._storage()
        downloaded: list[str] = []
        missing: list[str] = []
        for item in files:
            try:
                # Before the `exists` check, not after it, and unconditionally.
                # Whatever this container holds is at best a copy of what GCS
                # is about to hand back and at worst yesterday's run left in
                # place by a warm restart -- and on the missing-object branch
                # "starting from a fresh local database" is a promise this line
                # is what keeps. Both databases need it: BlogWatcher is a
                # separate Go process and leaves WAL sidecars of its own.
                removed = clear_database_files(item.local_path)
                if removed:
                    _logger.info(
                        "cleared %d stale local file(s) before pulling %s: %s",
                        len(removed),
                        item.label,
                        ", ".join(path.name for path in removed),
                    )
                if not client.exists(item.object_name):
                    missing.append(item.label)
                    _logger.info(
                        "no %s state object at %s yet; starting from a fresh local database",
                        item.label,
                        item.object_name,
                    )
                    continue
                item.local_path.parent.mkdir(parents=True, exist_ok=True)
                client.download(item.object_name, item.local_path)
            except Exception as exc:  # noqa: BLE001 - the GCS SDK raises anything
                raise StateSyncError(
                    f"could not download the {item.label} database from "
                    f"{item.object_name}: {type(exc).__name__}: {exc}"
                ) from exc
            downloaded.append(item.label)
            _logger.info(
                "pulled %s -> %s (%d bytes)",
                item.object_name,
                item.local_path,
                _size_of(item.local_path),
            )
        return {
            "bucket": self.config.gcs.bucket_name,
            "downloaded": len(downloaded),
            "downloaded_files": downloaded,
            "missing": len(missing),
            "missing_files": missing,
        }


class PushStateAgent(_StateSyncAgent):
    """Uploads the two SQLite databases and the rendered report (plan §4.2)."""

    def __init__(
        self,
        *,
        config: Config,
        name: str = PUSH_AGENT_NAME,
        client: StorageClient | None = None,
    ) -> None:
        super().__init__(config=config, name=name, client=client)

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        report_path = _report_path(ctx.session.state)
        files = list(state_files(self.config))
        if report_path is not None:
            # Re-uploaded even though `RenderReportAgent` already pushed it: the
            # write is idempotent and overwrites the same object name, and if
            # the early upload failed this is the second chance.
            files.append(report_state_file(self.config, report_path))

        _logger.info(
            "state push starting: bucket=%s files=%d report=%s",
            self.config.gcs.bucket_name,
            len(files),
            report_path or "none",
        )

        # Shielded, and with both failure paths logged, because of 2026-08-14
        # (see the module docstring). `CancelledError` is a `BaseException`, so
        # the `except Exception` below would sail straight past the failure this
        # guard exists for -- it needs its own arm, and it needs to come first.
        # `GeneratorExit` joins it now that this stage yields heartbeats: with a
        # `yield` inside the `try`, an `aclose()` from ADK's `Aclosing` is the
        # other way the same tear-down arrives, and it is equally worth shouting
        # about. Both are re-raised untouched.
        push = asyncio.ensure_future(asyncio.to_thread(self._push, files))
        # `asyncio.shield(push)` is what the heartbeat wrapper awaits, not
        # `push` itself, so the shield still does its job: the wrapper's own
        # `finally` cancels the *shield*, never the upload behind it.
        work = with_heartbeat(
            self.name,
            ctx,
            asyncio.shield(push),
            interval_seconds=heartbeat_interval_seconds(self.config),
        )
        try:
            async for beat in work:
                yield beat
        except (asyncio.CancelledError, GeneratorExit):
            _logger.error(
                "state push CANCELLED against gs://%s -- the invocation was torn "
                "down mid-push. The upload is shielded and may still complete in "
                "its thread, but nothing here will observe it: check the bucket "
                "before assuming this run produced nothing.",
                self.config.gcs.bucket_name,
                exc_info=True,
            )
            raise
        except Exception:
            _logger.error(
                "state push FAILED against gs://%s; this run rendered a report but "
                "did not persist it",
                self.config.gcs.bucket_name,
                exc_info=True,
            )
            raise
        summary: dict[str, Any] = work.result

        _logger.info(
            "state push finished: %d uploaded, %d skipped (absent locally)",
            summary["uploaded"],
            summary["skipped"],
        )
        yield stage_event(
            self.name,
            ctx,
            text=(
                f"Pushed {summary['uploaded']} file(s) to "
                f"gs://{self.config.gcs.bucket_name}."
            ),
            state_delta={state_keys.STATE_PUSH: summary},
        )

    def _push(self, files: Iterable[_StateFile]) -> dict[str, Any]:
        """Checkpoint, then upload each file through its temp object."""
        client = self._storage()
        uploaded: list[str] = []
        skipped: list[str] = []
        for item in files:
            if not item.local_path.is_file():
                skipped.append(item.label)
                _logger.warning(
                    "not uploading the %s file: %s does not exist", item.label, item.local_path
                )
                continue
            if item.local_path.suffix == ".db":
                checkpoint_wal(item.local_path)
            self._upload_atomically(client, item)
            uploaded.append(item.label)
            if item.local_path.suffix == ".db":
                # Defence in depth against the 2026-07-30 outage. The pull is
                # what *guarantees* a clean start (it cannot assume the run
                # before it was well-behaved, or was even this code), but a
                # container this run leaves warm should not be carrying the
                # trap either. Safe here specifically because this is the last
                # stage of the last thing the process does: the checkpoint
                # above already folded the WAL into the `.db` file, the bytes
                # are already in GCS, and nothing downstream writes. Deleting a
                # `-shm` file out from under a *live* writer would be a real
                # hazard, which is why this is here and not anywhere earlier.
                clear_database_files(item.local_path, include_database=False)
        return {
            "bucket": self.config.gcs.bucket_name,
            "uploaded": len(uploaded),
            "uploaded_files": uploaded,
            "skipped": len(skipped),
            "skipped_files": skipped,
        }

    def _upload_atomically(self, client: StorageClient, item: _StateFile) -> None:
        upload_atomically(client, item)


def _report_path(state: dict[str, Any]) -> Path | None:
    """`state["report_path"]`, which `RenderReportAgent` wrote.

    Absent means the render stage did not run or produced nothing; the two
    databases are still worth uploading, so this is a `None`, not an error.
    """
    value = state.get(state_keys.REPORT_PATH)
    if isinstance(value, str) and value.strip():
        return Path(value)
    return None


def _size_of(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:  # pragma: no cover - raced away between write and stat
        return 0


__all__ = [
    "PULL_AGENT_NAME",
    "PUSH_AGENT_NAME",
    "SQLITE_SIDECAR_SUFFIXES",
    "GcsStorageClient",
    "PullStateAgent",
    "PushStateAgent",
    "StorageClient",
    "build_storage_client",
    "checkpoint_wal",
    "clear_database_files",
    "sidecar_paths",
    "state_files",
]
