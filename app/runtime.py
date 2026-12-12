"""This process's memory and uptime, so the hub can tell a bot that keeps restarting because it runs out of memory
(the container's limit is too low) from one that's merely busy."""
from __future__ import annotations

import resource
import time

STARTED_AT = time.time()


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _mb(raw: str | None) -> float | None:
    if not raw or raw == "max":
        return None
    try:
        v = int(raw) / 2 ** 20
    except ValueError:
        return None
    return None if v > 2 ** 40 / 2 ** 20 else round(v, 1)  # "no limit" shows up as a huge number on cgroup v1


def info() -> dict:
    limit = _mb(_read("/sys/fs/cgroup/memory.max")) or _mb(_read("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
    used = _mb(_read("/sys/fs/cgroup/memory.current")) or _mb(_read("/sys/fs/cgroup/memory/memory.usage_in_bytes"))
    peak = _mb(_read("/sys/fs/cgroup/memory.peak")) or _mb(_read("/sys/fs/cgroup/memory/memory.max_usage_in_bytes"))
    return {"started_at": round(STARTED_AT), "uptime_s": round(time.time() - STARTED_AT),
            "mem_limit_mb": limit, "mem_used_mb": used, "mem_peak_mb": peak,
            "rss_peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}


MIN_LIMIT_MB = 1500   # training with every candle size and the 1-minute history needs about this much
