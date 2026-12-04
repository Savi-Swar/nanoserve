"""Per-row quiet gate for the studies (BENCH-PROTOCOL v2).

Set NANOSERVE_MAX_LOAD (e.g. 2.5) and every timed row waits, before it
starts, until the 1-minute load is at or under it and no foreign process is
above 50% CPU or 1 GB resident (bench.compare.wait_quiet), for up to
NANOSERVE_MAX_WAIT seconds (default 1800). Each row records the load it
actually started at, how long it waited, and whether the gate was met, so a
row that ran anyway after the wait is visible in the file. Unset: no wait,
the load is still recorded.
"""

from __future__ import annotations

import os


def gate(label: str) -> dict:
    lim = os.environ.get("NANOSERVE_MAX_LOAD")
    if not lim:
        return {"load_1m_at_start": os.getloadavg()[0]}
    from bench.compare import wait_quiet

    limit = float(lim)
    waited = wait_quiet(
        limit, 50.0, 1024.0, float(os.environ.get("NANOSERVE_MAX_WAIT", "1800")), label
    )
    load = os.getloadavg()[0]
    return {
        "load_1m_at_start": load,
        "waited_s": round(waited, 1),
        "max_load": limit,
        "gate_met": load <= limit,
    }
