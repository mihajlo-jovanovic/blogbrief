"""Unit tests for `blogbrief.ingestion.runs` (spec 9.2, 11.1 step 7, 11.3)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from blogbrief import constants
from blogbrief.config import UnresolvedPlaceholder
from blogbrief.db.models import Run
from blogbrief.errors import BlogBriefError, BlogWatcherProcessError
from blogbrief.ingestion.runs import (
    RunFailure,
    effective_config_hash,
    finalize_run,
    get_run,
    has_successful_run,
    last_successful_run_completed_at,
    record_candidate_count,
    record_scan_output,
    start_run,
)
from tests.conftest import make_config

NOW = datetime(2026, 7, 25, 12, 0, tzinfo=UTC)


def test_first_run_is_flagged_and_later_runs_are_not(
    session_factory: Callable[[], Session],
) -> None:
    """Spec 11.4: a run is the first successful run when no earlier
    `runs.status = 'succeeded'` row exists.
    """
    with session_factory() as session:
        first = start_run(session, config_hash="hash-1")
        assert first.first_successful_run is True
        assert first.status == constants.RUN_STATUS_RUNNING
        assert first.trigger == constants.RUN_TRIGGER_MANUAL
        assert first.completed_at is None

        # A run that failed does not count as history.
        finalize_run(session, first, status=constants.RUN_STATUS_FAILED)
        second = start_run(session, config_hash="hash-1")
        assert second.first_successful_run is True

        finalize_run(session, second, status=constants.RUN_STATUS_SUCCEEDED)
        third = start_run(session, config_hash="hash-1")
        assert third.first_successful_run is False
        session.commit()


def test_has_successful_run_can_exclude_the_current_run(
    session_factory: Callable[[], Session],
) -> None:
    with session_factory() as session:
        run = start_run(session, config_hash="h")
        finalize_run(session, run, status=constants.RUN_STATUS_SUCCEEDED)

        assert has_successful_run(session) is True
        assert has_successful_run(session, exclude_run_id=run.id) is False


# ---------------------------------------------------------------------------
# `R`, the boundary candidate discovery measures a later run against
# (spec 11.4 as amended by `ingestion.discovery._incremental_reason`).
#
# This is the value that was falsified twice against live data: first by being
# absent (the later-run rule was unbounded), then by being `started_at`. The
# tests below pin the timestamp it reads and the two edges its docstring
# commits to, since a permissive answer here silently re-opens the flood.
# ---------------------------------------------------------------------------


def _succeeded_run(session: Session, *, started_at: datetime, completed_at: datetime) -> Run:
    run = start_run(session, config_hash="h", now=started_at)
    finalize_run(session, run, status=constants.RUN_STATUS_SUCCEEDED, now=completed_at)
    return run


def test_the_boundary_is_the_previous_runs_completion_not_its_start(
    session_factory: Callable[[], Session],
) -> None:
    """A run's scan subprocess starts *after* the run does (spec 11.3 runs it to
    exit before spec 11.4 reads BlogWatcher), so `started_at` would classify
    every article that run discovered as "new since it" and re-admit the whole
    backlog on the following run. `completed_at` is the instant after which
    nothing was offered to a successful run.
    """
    started_at = NOW - timedelta(hours=2)
    completed_at = NOW - timedelta(hours=1)

    with session_factory() as session:
        run = _succeeded_run(session, started_at=started_at, completed_at=completed_at)

        boundary = last_successful_run_completed_at(session)

        # Naive UTC, matching the column, and unambiguously *not* the start.
        assert boundary == completed_at.replace(tzinfo=None)
        assert boundary != run.started_at


def test_the_boundary_ignores_runs_that_did_not_succeed(
    session_factory: Callable[[], Session],
) -> None:
    """A failed run processed nothing, and a still-`running` one has not
    finished, so neither may move the boundary forward.
    """
    with session_factory() as session:
        _succeeded_run(
            session, started_at=NOW - timedelta(hours=6), completed_at=NOW - timedelta(hours=5)
        )
        failed = start_run(session, config_hash="h", now=NOW - timedelta(hours=2))
        finalize_run(
            session, failed, status=constants.RUN_STATUS_FAILED, now=NOW - timedelta(hours=1)
        )
        start_run(session, config_hash="h", now=NOW)

        assert last_successful_run_completed_at(session) == (NOW - timedelta(hours=5)).replace(
            tzinfo=None
        )


def test_the_boundary_is_the_most_recent_success(session_factory: Callable[[], Session]) -> None:
    with session_factory() as session:
        for hours in (200, 48, 3):
            _succeeded_run(
                session,
                started_at=NOW - timedelta(hours=hours, minutes=5),
                completed_at=NOW - timedelta(hours=hours),
            )

        assert last_successful_run_completed_at(session) == (NOW - timedelta(hours=3)).replace(
            tzinfo=None
        )


def test_the_boundary_can_exclude_the_current_run(
    session_factory: Callable[[], Session],
) -> None:
    """The counterpart of `has_successful_run`'s `exclude_run_id`: discovery may
    be asked after the current run has already been finalized, and must not
    measure against itself.
    """
    with session_factory() as session:
        earlier = _succeeded_run(
            session, started_at=NOW - timedelta(hours=6), completed_at=NOW - timedelta(hours=5)
        )
        current = _succeeded_run(session, started_at=NOW, completed_at=NOW + timedelta(minutes=1))

        assert last_successful_run_completed_at(session) == (NOW + timedelta(minutes=1)).replace(
            tzinfo=None
        )
        assert last_successful_run_completed_at(session, exclude_run_id=current.id) == (
            NOW - timedelta(hours=5)
        ).replace(tzinfo=None)
        assert (
            last_successful_run_completed_at(
                session, exclude_run_id=earlier.id, before=earlier.started_at
            )
            is None
        )


def test_the_boundary_ignores_runs_that_started_after_the_reference_instant(
    session_factory: Callable[[], Session],
) -> None:
    """`before` keeps the answer stable when a stray later-started run row
    exists -- without it, such a row would push the boundary into the future and
    reject every article.
    """
    with session_factory() as session:
        _succeeded_run(
            session, started_at=NOW - timedelta(hours=6), completed_at=NOW - timedelta(hours=5)
        )
        _succeeded_run(
            session, started_at=NOW + timedelta(days=1), completed_at=NOW + timedelta(days=1)
        )
        current = start_run(session, config_hash="h", now=NOW)

        assert last_successful_run_completed_at(
            session, exclude_run_id=current.id, before=current.started_at
        ) == (NOW - timedelta(hours=5)).replace(tzinfo=None)


def test_no_successful_run_means_no_boundary(session_factory: Callable[[], Session]) -> None:
    """`None` here is precisely when `has_successful_run` says `False`, which is
    the invariant discovery relies on to know it is on the first-run path.
    """
    with session_factory() as session:
        run = start_run(session, config_hash="h", now=NOW)
        finalize_run(session, run, status=constants.RUN_STATUS_FAILED, now=NOW)

        assert has_successful_run(session) is False
        assert last_successful_run_completed_at(session) is None


def test_a_succeeded_run_without_a_completion_timestamp_is_a_corrupt_record(
    session_factory: Callable[[], Session],
) -> None:
    """`finalize_run` always stamps `completed_at`, so a succeeded run lacking
    one is corruption. Defaulting to a permissive value would re-open the
    unbounded later-run rule, so it raises instead.
    """
    with session_factory() as session:
        run = start_run(session, config_hash="h", now=NOW)
        run.status = constants.RUN_STATUS_SUCCEEDED
        run.completed_at = None
        session.flush()

        with pytest.raises(BlogBriefError, match="no completed_at"):
            last_successful_run_completed_at(session)


def test_finalize_records_status_completion_and_error(
    session_factory: Callable[[], Session],
) -> None:
    """Spec 15.1: a run-level failure is recorded on the run row."""
    with session_factory() as session:
        run = start_run(session, config_hash="h")

        finalize_run(
            session,
            run,
            status=constants.RUN_STATUS_FAILED,
            failure=RunFailure.from_exception(BlogWatcherProcessError("scan exited 2")),
            now=datetime(2026, 7, 25, 12, 0, tzinfo=UTC),
        )
        session.commit()

    with session_factory() as session:
        stored = get_run(session, run.id)
        assert stored.status == constants.RUN_STATUS_FAILED
        assert stored.completed_at == datetime(2026, 7, 25, 12, 0)
        assert stored.error_code == "BLOGWATCHER_PROCESS_FAILED"
        assert "scan exited 2" in (stored.error_message or "")


def test_finalize_rejects_an_unknown_status(session_factory: Callable[[], Session]) -> None:
    with session_factory() as session:
        run = start_run(session, config_hash="h")
        with pytest.raises(BlogBriefError):
            finalize_run(session, run, status="halfway")


def test_get_run_raises_for_an_unknown_id(session_factory: Callable[[], Session]) -> None:
    with session_factory() as session:
        with pytest.raises(BlogBriefError, match="does not exist"):
            get_run(session, "no-such-run")


def test_scan_output_is_stored_bounded_keeping_the_tail(
    session_factory: Callable[[], Session],
) -> None:
    """Spec 11.3: bound stored stdout/stderr, retaining the final portion."""
    overflow = "".join(f"line {index}\n" for index in range(20_000))
    assert len(overflow) > constants.MAX_CAPTURED_OUTPUT_CHARS

    with session_factory() as session:
        run = start_run(session, config_hash="h")
        record_scan_output(session, run, stdout=overflow, stderr="boom")
        session.commit()

    with session_factory() as session:
        stored = get_run(session, run.id)
        assert stored.blogwatcher_stdout is not None
        assert len(stored.blogwatcher_stdout) <= constants.MAX_CAPTURED_OUTPUT_CHARS + 100
        assert "truncated" in stored.blogwatcher_stdout
        assert stored.blogwatcher_stdout.endswith("line 19999\n")
        assert stored.blogwatcher_stderr == "boom"


def test_scan_output_accepts_a_run_id_and_leaves_none_alone(
    session_factory: Callable[[], Session],
) -> None:
    with session_factory() as session:
        run = start_run(session, config_hash="h")
        record_scan_output(session, run.id, stdout="out", stderr="err")
        record_scan_output(session, run.id, stdout=None, stderr="later")

        stored = get_run(session, run.id)
        assert stored.blogwatcher_stdout == "out"
        assert stored.blogwatcher_stderr == "later"


def test_candidate_count_is_recorded(session_factory: Callable[[], Session]) -> None:
    with session_factory() as session:
        run = start_run(session, config_hash="h")
        record_candidate_count(session, run, 7)
        session.commit()

    with session_factory() as session:
        assert get_run(session, run.id).candidate_count == 7


def test_run_failure_falls_back_to_the_exception_type(
    session_factory: Callable[[], Session],
) -> None:
    failure = RunFailure.from_exception(RuntimeError("unexpected"))

    assert failure.error_code == "RuntimeError"
    assert failure.error_message == "unexpected"


def test_started_at_is_stored_as_naive_utc(session_factory: Callable[[], Session]) -> None:
    """Spec 9.1: timestamps are stored in UTC."""
    with session_factory() as session:
        run = start_run(session, config_hash="h", now=datetime(2026, 7, 25, 23, 30, tzinfo=UTC))
        session.commit()

    with session_factory() as session:
        stored = session.get(Run, run.id)
        assert stored is not None
        assert stored.started_at == datetime(2026, 7, 25, 23, 30)
        assert stored.started_at.tzinfo is None


def test_effective_config_hash_is_stable_and_sensitive(tmp_path: Path) -> None:
    """Spec 11.2: the run records the effective configuration hash."""
    config = make_config(tmp_path, interests=["ai"])
    same = make_config(tmp_path, interests=["ai"])
    different = make_config(tmp_path, interests=["ai", "security"])
    different_weights = make_config(
        tmp_path,
        interests=["ai"],
        editorial={"technical_weight": 0.6, "commentary_weight": 0.4},
    )

    assert effective_config_hash(config) == effective_config_hash(same)
    assert effective_config_hash(config) != effective_config_hash(different)
    # Unlike the per-source hash, this one covers editorial settings too.
    assert effective_config_hash(config) != effective_config_hash(different_weights)


def test_effective_config_hash_survives_unresolved_placeholders(tmp_path: Path) -> None:
    """`llm.*_model` may still hold an `UnresolvedPlaceholder` (spec 7.4);
    hashing must not blow up on it.
    """
    config = make_config(tmp_path)
    unresolved = make_config(tmp_path)
    unresolved.llm.classification_model = UnresolvedPlaceholder("${MODEL}", "MODEL")

    assert len(effective_config_hash(unresolved)) == 64
    assert effective_config_hash(unresolved) != effective_config_hash(config)
