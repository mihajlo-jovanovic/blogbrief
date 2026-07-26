"""Minimal `runs` row lifecycle (spec 9.2, 11.1 step 7, 11.3).

Candidate discovery cannot work without run records: `articles` rows carry
`first_seen_run_id`, and "is this the first successful run?" (spec 11.4) is
answered by querying `runs.status`. So M3 owns just enough of the lifecycle
to support ingestion:

    start_run(...)            -> a `running` row
    record_scan_output(...)   -> bounded BlogWatcher stdout/stderr on it
    record_candidate_count(...)
    finalize_run(...)         -> `succeeded` / `failed`

The rest of spec 11.1 -- the exclusive process lock, environment checks, and
the `blogbrief run` command that drives all of it -- is deliberately absent;
that is M6. Nothing here acquires a lock or assumes it holds one.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from blogbrief import constants

# Reused rather than reimplemented so the truncation marker and the bound
# are identical wherever BlogWatcher output is stored (spec 11.3).
from blogbrief.blogwatcher.client import _bounded_tail
from blogbrief.config import Config
from blogbrief.db.models import Run
from blogbrief.errors import BlogBriefError
from blogbrief.logging_config import get_logger

_logger = get_logger("ingestion.runs")


@dataclass(frozen=True)
class RunFailure:
    """The error detail stored on a failed run (spec 9.2)."""

    error_code: str
    error_message: str

    @classmethod
    def from_exception(cls, exc: BaseException) -> RunFailure:
        code = getattr(exc, "error_code", None) or type(exc).__name__
        message = getattr(exc, "message", None) or str(exc)
        return cls(error_code=str(code), error_message=_bounded_tail(str(message)))


def effective_config_hash(config: Config) -> str:
    """Stable hash of the whole effective configuration (spec 11.2).

    Distinct from `blogwatcher.sync.source_config_hash`, which hashes one
    source's ingestion-relevant fields for the `sources` table. This one
    covers everything -- editorial weights and thresholds included -- because
    `runs.config_hash` exists to answer "was this report produced under the
    settings I am looking at now?".

    Unresolved environment-variable placeholders serialize via `repr`, so a
    run recorded before a model env var was exported hashes differently from
    one recorded after.
    """
    with warnings.catch_warnings():
        # `llm.*_model` may hold an `UnresolvedPlaceholder`, which pydantic
        # warns about when dumping. The `default=repr` below handles it.
        warnings.simplefilter("ignore")
        payload = config.model_dump(mode="python")

    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=repr)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def has_successful_run(session: Session, *, exclude_run_id: str | None = None) -> bool:
    """Whether any `runs.status = 'succeeded'` row exists (spec 11.4).

    `exclude_run_id` leaves the current run out of the question, so the
    answer stays correct if it is ever asked after the current run has been
    finalized.
    """
    statement = select(Run.id).where(Run.status == constants.RUN_STATUS_SUCCEEDED).limit(1)
    if exclude_run_id is not None:
        statement = statement.where(Run.id != exclude_run_id)
    return session.scalars(statement).first() is not None


def start_run(
    session: Session,
    *,
    config_hash: str,
    trigger: str = constants.RUN_TRIGGER_MANUAL,
    now: datetime | None = None,
) -> Run:
    """Create and flush a `running` run row (spec 11.1 step 7).

    `first_successful_run` records what this run *would* be: true when no
    earlier succeeded run exists. Discovery re-derives the same fact from
    `runs` directly (spec 11.4 phrases it as a query), so the column is a
    record rather than an input.
    """
    started_at = now or datetime.now(UTC)
    run = Run(
        started_at=_naive(started_at),
        status=constants.RUN_STATUS_RUNNING,
        trigger=trigger,
        config_hash=config_hash,
        first_successful_run=not has_successful_run(session),
        candidate_count=0,
        selected_count=0,
    )
    session.add(run)
    session.flush()

    _logger.info(
        "run started: id=%s trigger=%s first_successful_run=%s",
        run.id,
        run.trigger,
        run.first_successful_run,
    )
    return run


def get_run(session: Session, run_id: str) -> Run:
    """Load a run row by ID, or fail with a typed error."""
    run = session.get(Run, run_id)
    if run is None:
        raise BlogBriefError(f"run {run_id!r} does not exist in the application database")
    return run


def record_scan_output(
    session: Session,
    run: Run | str,
    *,
    stdout: str | None,
    stderr: str | None,
) -> Run:
    """Store bounded BlogWatcher stdout/stderr on the run (spec 11.3).

    Values arriving from `CommandResult` are already bounded and redacted;
    they are passed through `_bounded_tail` again anyway so that callers
    handing over a raw exception message cannot blow the column up.
    """
    row = run if isinstance(run, Run) else get_run(session, run)
    if stdout is not None:
        row.blogwatcher_stdout = _bounded_tail(stdout)
    if stderr is not None:
        row.blogwatcher_stderr = _bounded_tail(stderr)
    session.flush()
    return row


def record_candidate_count(session: Session, run: Run | str, count: int) -> Run:
    """Store the number of candidates persisted by this run (spec 9.2)."""
    row = run if isinstance(run, Run) else get_run(session, run)
    row.candidate_count = count
    session.flush()
    return row


def finalize_run(
    session: Session,
    run: Run | str,
    *,
    status: str,
    failure: RunFailure | None = None,
    now: datetime | None = None,
) -> Run:
    """Close a run out as `succeeded` or `failed` (spec 15.1)."""
    if status not in constants.RUN_STATUSES:
        raise BlogBriefError(f"unknown run status {status!r}")

    row = run if isinstance(run, Run) else get_run(session, run)
    row.status = status
    row.completed_at = _naive(now or datetime.now(UTC))
    if failure is not None:
        row.error_code = failure.error_code
        row.error_message = failure.error_message
    session.flush()

    _logger.info(
        "run finished: id=%s status=%s candidates=%d%s",
        row.id,
        row.status,
        row.candidate_count,
        f" error={row.error_code}" if row.error_code else "",
    )
    return row


def _naive(value: datetime) -> datetime:
    """Store timestamps as naive UTC, matching `db.repositories`."""
    if value.tzinfo is None:
        return value
    return value.astimezone(UTC).replace(tzinfo=None)
