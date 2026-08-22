"""Always-on resident-memory logging (2026-08-22).

Agent Engine kills the serving container mid-invocation -- no traceback, no
`Shutting down`, nothing in Cloud Logging -- and root cause is still open with
Google as issuetracker 546627202 (`sub_agents/state_sync` has the full
history). What the logs *did* yield on 2026-08-22 is a correlation: reading
`cleared N stale local file(s)` as "this container was reused", the six runs
since the schedule went weekly split cleanly by container rather than by
duration.

    08-15   67s  fresh   complete
    08-16  261s  fresh   complete
    08-17  189s  warm    killed
    08-18  324s  fresh   report written, state never pushed
    08-19  183s  warm    killed
    08-22  348s  warm    killed

Fresh containers reached the report 3/3; warm containers were killed 3/3. The
leading hypothesis for a silent, tracebackless death that only happens in a
reused container is a memory leak *across* invocations ending in an OOM
`SIGKILL`. It is a hypothesis and nothing more -- the same shape would be
produced by anything the platform does to a container it has already used --
and the platform cannot settle it: Agent Engine publishes no memory-utilization
metric in Cloud Monitoring (`reasoning_engine/` has `cpu/allocation_time`,
`memory/allocation_time`, `request_count` and `request_latencies`, all of which
describe what was *allocated*, not what was used). So the process measures
itself, on every run, and the answer either shows up in the next warm run's
first log line or the hypothesis dies.

Note that an earlier OOM hypothesis is recorded as dead in `state_sync`'s
docstring, on the grounds that "the same workload peaks at 284 MB against a
4 GiB allocation". That measurement was of a *single* run in a fresh container,
which is exactly the case this module cannot see from the outside: what is
being asked here is whether the figure a warm container *starts* at has grown.

### What it reports, and what each number means

- `rss` -- resident set size right now, from `/proc/self/status`'s `VmRSS`.
- `peak` -- the high-water mark for the *process*, from `getrusage`'s
  `ru_maxrss`. In a warm container the process outlives the invocation, so this
  is the peak across every run the container has served, not across this one.

The run-start line is the important one. On a reused container it reports what
the *previous* invocation left behind, which is the leak measured directly; the
stage-boundary lines only say where within a run the growth happened.

### It must never raise, and it must run on a laptop

A diagnostic that can fail the pipeline is worse than no diagnostic, so every
public function here swallows everything and degrades to "unknown".

`/proc` does not exist on macOS, where this is developed, so `rss` is simply
unavailable there and the line still logs its peak. `ru_maxrss` is worse than
unavailable off Linux -- it is in *different units* (bytes on Darwin and the
BSDs, kilobytes on Linux; POSIX does not specify), which is handled explicitly
below. Only the Linux figures are worth interpreting: the deployed container is
what this exists to measure, and a local number is only ever a smoke test that
the probe works.

### The line is meant to be parsed

    memory: rss=412.3MB peak=580.1MB stage=summarize

Both values are always present as `key=value` and always in MB, so
`awk -F'rss=' '{print $2+0}'` over a log export gets a column of numbers.
An unavailable value is the literal `unknown` (no unit), which such an
extraction reads as zero rather than as a parse error.
"""

from __future__ import annotations

import resource
import sys
from pathlib import Path

from blogbrief.logging_config import get_logger

_logger = get_logger("memory")

#: Linux's per-process status file, the only portable-enough source of a
#: *current* RSS that does not add a dependency. Absent on macOS, which is why
#: every reader here treats "no such file" as an ordinary outcome.
PROC_SELF_STATUS = Path("/proc/self/status")

_VM_RSS_PREFIX = "VmRSS:"

#: `ru_maxrss` is bytes on Darwin and the BSDs and kilobytes on Linux. The
#: kernel does not tell you which, so the platform has to.
_PEAK_RSS_IS_BYTES = sys.platform == "darwin" or "bsd" in sys.platform

_KIB = 1024.0
_MIB = 1024.0 * 1024.0

#: What a value that could not be read prints as. Deliberately not `0`, which
#: would be a plausible-looking measurement, and deliberately without a `MB`
#: suffix, so a reader cannot mistake it for one.
UNKNOWN = "unknown"

#: The `stage=` label for the run-start probe (`PullStateAgent`). Named here
#: rather than at the call site so the greps and the code agree.
RUN_START = "run_start"


def current_rss_mb() -> float | None:
    """Resident set size right now in MB, or `None` where it cannot be read.

    `VmRSS` is reported in KiB despite the `kB` label the kernel prints, which
    is the conversion used here; the difference is under 5% and this is a
    trend measurement, not an accounting one.
    """
    try:
        with PROC_SELF_STATUS.open(encoding="utf-8") as status:
            for line in status:
                if line.startswith(_VM_RSS_PREFIX):
                    return float(line.split()[1]) * _KIB / _MIB
    except Exception:  # noqa: BLE001 - a probe may never break a run
        return None
    return None


def peak_rss_mb() -> float | None:
    """Peak RSS for this *process* in MB, or `None` if `getrusage` fails.

    Process-wide and monotonic, so in a warm container this covers every
    invocation the container has served. That is a feature here: a peak far
    above the current RSS at run start is what a previous run's high-water mark
    looks like.
    """
    try:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:  # noqa: BLE001 - a probe may never break a run
        return None
    if peak <= 0:
        return None
    return peak / _MIB if _PEAK_RSS_IS_BYTES else peak * _KIB / _MIB


def memory_line(stage: str) -> str:
    """The greppable line, built without logging it (which is what tests want)."""
    return (
        f"memory: rss={_megabytes(current_rss_mb())} "
        f"peak={_megabytes(peak_rss_mb())} stage={stage}"
    )


def log_memory(stage: str) -> None:
    """Log one `memory:` line at INFO. Never raises, for any reason.

    INFO rather than DEBUG because the deployed container logs at INFO and a
    diagnostic nobody can see in Cloud Logging is not a diagnostic. One line
    per stage boundary is around a dozen lines per run.
    """
    try:
        _logger.info("%s", memory_line(stage))
    except Exception:  # noqa: BLE001 - not even a logging failure may propagate
        pass


def _megabytes(value: float | None) -> str:
    return UNKNOWN if value is None else f"{value:.1f}MB"


__all__ = [
    "PROC_SELF_STATUS",
    "RUN_START",
    "UNKNOWN",
    "current_rss_mb",
    "log_memory",
    "memory_line",
    "peak_rss_mb",
]
