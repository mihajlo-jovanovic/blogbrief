"""Tolerant parsing of BlogWatcher's timestamp strings (spec 9.1, 11.4).

`blogwatcher.repository` deliberately returns `published_date`,
`discovered_date`, and `last_scanned` as the raw strings BlogWatcher wrote,
because the semantics of those columns only matter here, in candidate
discovery.

What the pinned binary (v0.0.3, `60a413a`) actually writes was determined
empirically -- it was scanned against a localhost feed fixture and the
resulting rows inspected:

    published_date   2026-07-20T09:30:00Z
    discovered_date  2026-07-25T21:01:15.348016-04:00
    last_scanned     2026-07-25T21:01:15.348418-04:00

i.e. RFC 3339, `Z` for feed-supplied UTC times and a **local** numeric
offset for times the binary generates itself. Both are timezone-aware, so
nothing here has to guess for the common case.

Other shapes are still accepted, because the database is owned by another
tool (spec 3.4) and may contain rows written by a different BlogWatcher
build or by SQLite itself:

- SQLite's `CURRENT_TIMESTAMP` default on `articles.discovered_date`
  (`2026-07-25 21:01:15`, naive UTC by SQLite's definition);
- Go's `time.Time.String()` (`2026-07-25 21:01:15.34 -0400 EDT`, optionally
  with a ` m=+0.0042` monotonic-clock suffix) -- the format
  `modernc.org/sqlite` falls back to when a `time.Time` is bound directly
  without the `_time_format` DSN parameter;
- a bare date (`2026-07-20`);
- RFC 2822, as feeds themselves use;
- integer Unix epoch seconds or milliseconds.

Naive values are interpreted as UTC (spec 9.1 stores UTC everywhere), and
every successful parse is returned as an aware UTC `datetime`. Anything
unrecognized yields `None` with a warning rather than raising: one badly
written row from an external tool must never abort a run (spec 15.2).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

from blogbrief.logging_config import get_logger

_logger = get_logger("ingestion.timestamps")

# Go's `time.Time.String()` appends a monotonic-clock reading, e.g.
# "2026-07-25 21:01:15.3 -0400 EDT m=+0.004512334".
_MONOTONIC_SUFFIX = re.compile(r"\s+m=[+-][0-9.]+$")

# A trailing zone abbreviation after a numeric offset ("... -0400 EDT").
# Only stripped when a numeric offset is already present, so the value never
# silently loses its zone.
_TRAILING_ZONE_NAME = re.compile(r"([+-]\d{2}:?\d{2})\s+[A-Za-z][A-Za-z0-9_/+-]*$")

# `datetime.fromisoformat` accepts at most 6 fractional digits; Go emits up
# to 9. Truncation (not rounding) is intentional -- sub-microsecond
# precision is meaningless for daily-brief scheduling.
_FRACTIONAL_SECONDS = re.compile(r"\.(\d+)")

_EPOCH_SECONDS = re.compile(r"^-?\d{1,11}$")
_EPOCH_MILLISECONDS = re.compile(r"^-?\d{12,14}$")

_STRPTIME_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d %H:%M:%S %z",
    "%Y-%m-%dT%H:%M:%S %z",
    "%Y-%m-%d %H:%M:%S.%f %z",
    "%Y-%m-%d %H:%M",
    "%Y/%m/%d %H:%M:%S",
    "%Y-%m-%d",
)

# Sanity bounds: a value outside these is a mis-parse (a Unix epoch read as a
# year, say), not a real publication date.
_MIN_PLAUSIBLE = datetime(1990, 1, 1, tzinfo=UTC)
_MAX_PLAUSIBLE = datetime(2200, 1, 1, tzinfo=UTC)


def parse_blogwatcher_timestamp(
    raw: str | None,
    *,
    field: str = "timestamp",
    context: str | None = None,
) -> datetime | None:
    """Parse one BlogWatcher timestamp string into an aware UTC `datetime`.

    Args:
        raw: The stored string, or `None`/empty for a missing value.
        field: Column name, used only in the warning message.
        context: Optional identifier (an article URL, say) for the warning.

    Returns:
        An aware UTC `datetime`, or `None` when the value is absent or
        cannot be understood. Never raises.
    """
    if raw is None:
        return None

    text = raw.strip()
    if not text:
        return None

    parsed = _parse(text)
    if parsed is None:
        _logger.warning(
            "could not parse BlogWatcher %s %r%s; treating it as unknown",
            field,
            raw,
            f" for {context}" if context else "",
        )
        return None

    if not (_MIN_PLAUSIBLE <= parsed <= _MAX_PLAUSIBLE):
        _logger.warning(
            "BlogWatcher %s %r%s parses to %s, outside the plausible range; treating it as unknown",
            field,
            raw,
            f" for {context}" if context else "",
            parsed.isoformat(),
        )
        return None

    return parsed


def to_naive_utc(value: datetime) -> datetime:
    """Convert an aware (or naive-UTC) datetime to the naive UTC form stored
    in the application database.

    The SQLAlchemy models use `DateTime` without `timezone=True`, and SQLite
    has no timezone type: spec 9.1's "store timestamps in UTC" is satisfied
    by normalizing to UTC and dropping the offset, which is the convention
    `db.repositories` already follows.
    """
    if value.tzinfo is None:
        return value
    return value.astimezone(UTC).replace(tzinfo=None)


def _parse(text: str) -> datetime | None:
    """Try every accepted shape; return `None` if none of them fit."""
    cleaned = _MONOTONIC_SUFFIX.sub("", text).strip()
    cleaned = _TRAILING_ZONE_NAME.sub(r"\1", cleaned).strip()
    cleaned = _truncate_fraction(cleaned)

    for parser in (_parse_iso, _parse_strptime, _parse_rfc2822, _parse_epoch):
        parsed = parser(cleaned)
        if parsed is not None:
            return _as_utc(parsed)

    return None


def _truncate_fraction(text: str) -> str:
    def _trim(match: re.Match[str]) -> str:
        return "." + match.group(1)[:6]

    return _FRACTIONAL_SECONDS.sub(_trim, text)


def _parse_iso(text: str) -> datetime | None:
    # Python 3.11+ `fromisoformat` accepts the RFC 3339 forms BlogWatcher
    # writes, including a trailing "Z" and a space date/time separator.
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _parse_strptime(text: str) -> datetime | None:
    for fmt in _STRPTIME_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _parse_rfc2822(text: str) -> datetime | None:
    # Feed dates are RFC 2822; a BlogWatcher build that stored the raw feed
    # string rather than a parsed time would land here.
    if "," not in text and not text[:1].isalpha():
        return None
    try:
        return parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None


def _parse_epoch(text: str) -> datetime | None:
    if _EPOCH_MILLISECONDS.fullmatch(text):
        divisor = 1000.0
    elif _EPOCH_SECONDS.fullmatch(text):
        divisor = 1.0
    else:
        return None
    try:
        return datetime.fromtimestamp(int(text) / divisor, tz=UTC)
    except (OverflowError, OSError, ValueError):
        return None


def _as_utc(value: datetime) -> datetime:
    """Attach UTC to a naive value, or convert an aware one to UTC."""
    if value.tzinfo is None:
        # Spec 9.1 stores UTC; a value with no offset (SQLite's
        # `CURRENT_TIMESTAMP`, a bare date) is taken at face value as UTC
        # rather than as machine-local time, which would make discovery
        # non-reproducible across hosts.
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
