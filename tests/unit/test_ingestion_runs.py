"""Unit tests for `blogbrief.ingestion.runs` (spec 9.2, 11.1 step 7, 11.3)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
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
    record_candidate_count,
    record_scan_output,
    start_run,
)
from tests.conftest import make_config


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
