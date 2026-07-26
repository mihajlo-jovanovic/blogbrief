"""Unit tests for `blogbrief.ingestion.timestamps`.

The first parametrized case is the load-bearing one: those two strings were
copied out of a real database produced by the pinned BlogWatcher binary
(v0.0.3, `60a413a`) scanning a localhost feed fixture. Everything else is
defensive breadth over shapes the external database could plausibly hold.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest

from blogbrief.ingestion.timestamps import parse_blogwatcher_timestamp, to_naive_utc

_PARSER_LOGGER = "blogbrief.ingestion.timestamps"


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def parser_warnings() -> Iterator[list[logging.LogRecord]]:
    """Capture warnings straight off the parser's logger.

    Not `caplog`: `logging_config.configure_logging` sets
    `propagate = False` on the `blogbrief` logger, so anything relying on
    records reaching the root logger is order-dependent.
    """
    logger = logging.getLogger(_PARSER_LOGGER)
    handler = _Capture()
    logger.addHandler(handler)
    try:
        yield handler.records
    finally:
        logger.removeHandler(handler)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Exactly what the pinned binary writes (RFC 3339).
        ("2026-07-20T09:30:00Z", datetime(2026, 7, 20, 9, 30, tzinfo=UTC)),
        (
            "2026-07-25T21:01:15.348016-04:00",
            datetime(2026, 7, 26, 1, 1, 15, 348016, tzinfo=UTC),
        ),
        # SQLite's own CURRENT_TIMESTAMP default, which is naive UTC.
        ("2026-07-25 21:01:15", datetime(2026, 7, 25, 21, 1, 15, tzinfo=UTC)),
        ("2026-07-25 21:01", datetime(2026, 7, 25, 21, 1, tzinfo=UTC)),
        # Go's time.Time.String(), with and without a monotonic suffix.
        (
            "2026-07-25 21:01:15.348016 -0400 EDT",
            datetime(2026, 7, 26, 1, 1, 15, 348016, tzinfo=UTC),
        ),
        (
            "2026-07-25 21:01:15.348016 -0400 EDT m=+0.004512334",
            datetime(2026, 7, 26, 1, 1, 15, 348016, tzinfo=UTC),
        ),
        ("2026-07-25 21:01:15 +0000 UTC", datetime(2026, 7, 25, 21, 1, 15, tzinfo=UTC)),
        # Nanosecond precision truncates to microseconds rather than failing.
        (
            "2026-07-25T21:01:15.123456789Z",
            datetime(2026, 7, 25, 21, 1, 15, 123456, tzinfo=UTC),
        ),
        # Bare date.
        ("2026-07-20", datetime(2026, 7, 20, tzinfo=UTC)),
        # RFC 2822, as feeds themselves use.
        ("Mon, 20 Jul 2026 09:30:00 GMT", datetime(2026, 7, 20, 9, 30, tzinfo=UTC)),
        ("Mon, 20 Jul 2026 11:30:00 +0200", datetime(2026, 7, 20, 9, 30, tzinfo=UTC)),
        # Unix epoch seconds and milliseconds.
        ("1784539800", datetime(2026, 7, 20, 9, 30, tzinfo=UTC)),
        ("1784539800000", datetime(2026, 7, 20, 9, 30, tzinfo=UTC)),
        # Surrounding whitespace is not a parse failure.
        ("  2026-07-20T09:30:00Z  ", datetime(2026, 7, 20, 9, 30, tzinfo=UTC)),
    ],
)
def test_parses_every_shape_the_external_database_can_hold(raw: str, expected: datetime) -> None:
    parsed = parse_blogwatcher_timestamp(raw)

    assert parsed == expected
    assert parsed is not None
    assert parsed.tzinfo is not None
    assert parsed.utcoffset() == expected.utcoffset()


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_absent_values_are_none_without_a_warning(
    raw: str | None, parser_warnings: list[logging.LogRecord]
) -> None:
    """A NULL `published_date` is entirely normal, not a data problem."""
    assert parse_blogwatcher_timestamp(raw) is None

    assert parser_warnings == []


@pytest.mark.parametrize(
    "raw",
    [
        "not a date",
        "yesterday",
        "0000-00-00",
        "2026-13-45T99:99:99Z",
        "2026-07-20T09:30:00+99:00",
        "{}",
    ],
)
def test_garbage_is_none_with_a_warning_instead_of_an_exception(
    raw: str, parser_warnings: list[logging.LogRecord]
) -> None:
    """Spec 15.2: one unreadable row from an external tool is an item-level
    problem, never a crash.
    """
    assert parse_blogwatcher_timestamp(raw, field="published_date") is None

    assert any("could not parse" in record.getMessage() for record in parser_warnings)


@pytest.mark.parametrize("raw", ["0", "1899-01-01", "3000-01-01"])
def test_implausible_values_are_rejected(
    raw: str, parser_warnings: list[logging.LogRecord]
) -> None:
    """A Unix epoch of 0, or a year outside [1990, 2200), is a mis-parse --
    accepting it would poison the backfill window comparison.
    """
    assert parse_blogwatcher_timestamp(raw) is None

    assert parser_warnings


def test_warning_names_the_field_and_context(parser_warnings: list[logging.LogRecord]) -> None:
    """Diagnostics have to say which column and which article (spec 16.1)."""
    parse_blogwatcher_timestamp(
        "nonsense", field="discovered_date", context="https://alpha.example/post"
    )

    message = parser_warnings[-1].getMessage()
    assert "discovered_date" in message
    assert "https://alpha.example/post" in message


def test_to_naive_utc_normalizes_for_storage() -> None:
    """Spec 9.1: timestamps are stored in UTC; the columns are naive."""
    aware = datetime(2026, 7, 25, 21, 1, 15, tzinfo=UTC).astimezone(
        datetime.now().astimezone().tzinfo
    )

    stored = to_naive_utc(aware)

    assert stored.tzinfo is None
    assert stored == datetime(2026, 7, 25, 21, 1, 15)
    assert to_naive_utc(stored) == stored
