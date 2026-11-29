"""Timing helpers and a description of the machine the experiments ran on."""

from __future__ import annotations

import gc
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, TypeVar

T = TypeVar("T")


def time_it(fn: Callable[..., T], *args: Any, repeats: int = 5) -> tuple[T, float, list[float]]:
    """Run ``fn(*args)`` ``repeats`` times and time each run.

    The garbage collector is run before every run so that one run does not pay
    for the garbage of the previous one. Callers pass relations that are already
    loaded, so loading time is never included.

    Returns:
        ``(result of the last run, median seconds, list of all run times)``.
    """
    times = []
    result = None
    for _ in range(repeats):
        result = None  # drop the previous result before collecting
        gc.collect()
        start = time.perf_counter()
        result = fn(*args)
        times.append(time.perf_counter() - start)
    return result, statistics.median(times), times


def timed(fn: Callable[..., T], *args: Any, repeats: int, warmup: bool = True) -> tuple[T, dict]:
    """Like :func:`time_it`, with an optional untimed warm-up run first.

    Returns:
        ``(result, {"median": seconds, "all": [seconds, ...]})``, the format
        stored in ``results/analysis/*.json``.
    """
    if warmup:
        fn(*args)
    result, median, times = time_it(fn, *args, repeats=repeats)
    return result, {"median": median, "all": times}


def machine_info() -> dict[str, str]:
    """Return the OS, architecture, Python version and (on macOS) the CPU name."""
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
    }
    cpu = ""
    try:  # macOS reports the chip name (e.g. "Apple M1 Pro") through sysctl
        cpu = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    info["cpu"] = cpu or platform.processor()
    return info
