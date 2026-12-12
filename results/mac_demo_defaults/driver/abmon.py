"""Sidecar for one bench.compare session (docs/mac_demo_defaults.md, addendum).

Every second: perf_counter (mach_absolute_time, the clock compare's samples use),
UTC, swap used, vm_stat swap-ins/outs, AC. Aborts the session (kills only the
job's own process tree) when:
  - AC is lost or the lid is closed, at any time;
  - inside a timed window, swap-outs rise above 0 or swap used grows by more
    than 256 MB. A cell's timed window runs from its run 0's first request to
    its last run's last token, read from compare's partial --out JSON (written
    after every run). Each cell starts a fresh server, so the time before a
    cell's window (server load and warmup) is startup: recorded, not aborted on.
Writes a per-second log (jsonl) and a summary JSON with, per cell, swap used at the
start of startup and of the timed window, and the startup and timed swap deltas.

usage: python abmon.py JOB_PID OUT_JSON LOG_JSONL SUMMARY_JSON
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

SWAP_GROWTH_MB = 256


def swap_mb() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    return float(out.split("used =")[1].split("M")[0])


def vm() -> dict:
    out = subprocess.check_output(["vm_stat"], text=True)
    d = {}
    for line in out.splitlines():
        for k in ("Swapins", "Swapouts"):
            if line.startswith(k + ":"):
                d[k.lower()] = int(line.split()[-1].rstrip("."))
    return d


def on_ac() -> bool:
    out = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    return "AC Power" in out.splitlines()[0]


def lid_closed() -> bool:
    out = subprocess.check_output(
        ["ioreg", "-r", "-k", "AppleClamshellState", "-d", "4"], text=True
    )
    return '"AppleClamshellState" = Yes' in out


def sample() -> dict:
    s = {"perf": time.perf_counter(), "utc": time.strftime("%H:%M:%S", time.gmtime())}
    s["swap_mb"] = swap_mb()
    s.update(vm())
    s["ac"] = on_ac()
    s["lid_closed"] = lid_closed()
    return s


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # a zombie child of the shell still answers kill 0; check its state
    st = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    )
    return bool(st.stdout.strip()) and not st.stdout.strip().startswith("Z")


def tree(pid: int) -> list[int]:
    out = subprocess.run(
        ["pgrep", "-P", str(pid)], capture_output=True, text=True
    ).stdout
    pids = []
    for c in out.split():
        pids += tree(int(c))
    return pids + [pid]


def kill_tree(pid: int) -> None:
    pids = tree(pid)
    for p in pids:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass
    time.sleep(5)
    for p in pids:
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass


def windows(out_json: str, runs_per_cell: int) -> list[dict]:
    """[(cell, start, end|None)] from compare's partial result."""
    try:
        with open(out_json) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return []
    res = []
    for c in d.get("cells", []):
        runs = c.get("runs", [])
        if not runs:
            continue
        r0 = runs[0]["samples"]
        start = min(s["t_send"] for s in r0)
        end = None
        if len(runs) >= runs_per_cell:
            last = runs[-1]["samples"]
            end = max((s["t_end"] or s["t_first"] or s["t_send"]) for s in last)
        res.append(
            {"cell": f"{c['server']} c{c['concurrency']}", "start": start, "end": end}
        )
    return res


def before(log: list[dict], t: float) -> dict:
    prior = [s for s in log if s["perf"] <= t]
    return prior[-1] if prior else log[0]


def check(log: list[dict], wins: list[dict]) -> str | None:
    now = log[-1]["perf"]
    for w in wins:
        b = before(log, w["start"])
        end = w["end"] if w["end"] is not None else now
        for s in log:
            if w["start"] < s["perf"] <= end:
                if s["swapouts"] > b["swapouts"]:
                    return (
                        f"{w['cell']}: swap-outs {s['swapouts'] - b['swapouts']} "
                        f"at {s['utc']} inside the timed window"
                    )
                if s["swap_mb"] - b["swap_mb"] > SWAP_GROWTH_MB:
                    return (
                        f"{w['cell']}: swap grew {s['swap_mb'] - b['swap_mb']:.0f} MB "
                        f"at {s['utc']} inside the timed window"
                    )
    return None


def summarize(log: list[dict], wins: list[dict]) -> list[dict]:
    rows = []
    prev = log[0]
    for w in wins:
        b = before(log, w["start"])
        end = w["end"] if w["end"] is not None else log[-1]["perf"]
        e = before(log, end)
        rows.append(
            {
                "cell": w["cell"],
                "startup": {
                    "from_utc": prev["utc"],
                    "to_utc": b["utc"],
                    "swap_mb_at_start": prev["swap_mb"],
                    "swap_mb_delta": round(b["swap_mb"] - prev["swap_mb"], 1),
                    "swapouts_delta": b["swapouts"] - prev["swapouts"],
                    "swapins_delta": b["swapins"] - prev["swapins"],
                },
                "timed": {
                    "from_utc": b["utc"],
                    "to_utc": e["utc"],
                    "swap_mb_at_start": b["swap_mb"],
                    "swap_mb_delta": round(e["swap_mb"] - b["swap_mb"], 1),
                    "swapouts_delta": e["swapouts"] - b["swapouts"],
                    "swapins_delta": e["swapins"] - b["swapins"],
                    "ac_throughout": all(
                        s["ac"] for s in log if b["perf"] <= s["perf"] <= e["perf"]
                    ),
                },
            }
        )
        prev = e
    return rows


def main() -> int:
    pid, out_json, log_path, summary_path = (
        int(sys.argv[1]),
        sys.argv[2],
        sys.argv[3],
        sys.argv[4],
    )
    runs_per_cell = 3
    log: list[dict] = []
    reason = None
    with open(log_path, "w") as lf:
        while alive(pid):
            s = sample()
            log.append(s)
            lf.write(json.dumps(s) + "\n")
            lf.flush()
            if not s["ac"]:
                reason = f"AC lost at {s['utc']}"
            elif s["lid_closed"]:
                reason = f"lid closed at {s['utc']}"
            else:
                reason = check(log, windows(out_json, runs_per_cell))
            if reason:
                lf.write(json.dumps({"abort": reason}) + "\n")
                kill_tree(pid)
                break
            time.sleep(1)
        log.append(sample())
    wins = windows(out_json, runs_per_cell)
    summary = {
        "aborted": reason,
        "first": log[0],
        "last": log[-1],
        "ac_throughout": all(s["ac"] for s in log),
        "lid_open_throughout": not any(s.get("lid_closed") for s in log),
        "cells": summarize(log, wins) if wins else [],
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({"aborted": reason, "cells": len(summary["cells"])}))
    return 90 if reason else 0


if __name__ == "__main__":
    raise SystemExit(main())
