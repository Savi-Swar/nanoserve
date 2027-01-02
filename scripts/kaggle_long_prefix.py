"""Kaggle GPU kernel (one T4 used, internet on): shared-prefix serving against
vLLM 0.34.0 with about 300, 800 and 1,500 shared tokens, 32 requests at once
(docs/long_prefix_t4.md; scored by bench/long_prefix_summary.py).

Clones nanoserve at SHA and runs its scripts/repro_t4.py with

    NANOSERVE_PARTS = PARTS (below), in that order, each under repro_t4's
    own caps:
      setup       the checkout at SHA, uv sync, vLLM 0.34.0 in its own venv
      cuda        tests/test_fused_rope_attention.py on the GPU (a skip
                  fails the part): the kernel the engine serves with unless
                  NANOSERVE_FUSED_ATTN says otherwise, and nothing here does
      long_prefix bench.compare at each length: vLLM, vLLM tuned as its guide
                  says, and nanoserve. MODE "rehearsal" is one order with 2
                  runs a cell and is not scored; "scored" is both orders with 3

Every file lands in OUT (repro_t4 writes its own tar.gz next to it). The
session stops itself at SESSION_S, counted from the start of this script, so
the clone is under it too. The stop kills every process whose parent chain
leads to this one (repro_t4 and the command it is running; repro_t4 starts
each command in its own session, so a group kill would miss it) and exits
124. Either way vLLM's venv, which setup builds under /kaggle/working, is
removed: Kaggle would save it as output.
__SHA__ and __MODE__ are replaced at push time:

    NANOSERVE_SHA=<commit> NANOSERVE_LONG_MODE=<rehearsal|scored> \\
        python scripts/kaggle_long_prefix.py
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")
MODE = os.environ.get("NANOSERVE_LONG_MODE", "__MODE__")
SRC = "/tmp/nanoserve-src"
OUT = "/kaggle/working/out"
PARTS = "setup,cuda,long_prefix"
# the environment repro_t4 runs with; no variable here reaches the engine
ENV = {
    "NANOSERVE_PARTS": PARTS,
    "NANOSERVE_OUT": OUT,
    "NANOSERVE_REPO": "/tmp/nanoserve-repro",
    "NANOSERVE_CUDA_TESTS": "tests/test_fused_rope_attention.py",
}
MODES = {
    "rehearsal": {
        "NANOSERVE_LONG_ORDERS": "vllm_first",
        "NANOSERVE_LONG_RUNS": "2",
    },
    "scored": {
        "NANOSERVE_LONG_ORDERS": "vllm_first nanoserve_first",
        "NANOSERVE_LONG_RUNS": "3",
    },
}
SESSIONS = {"rehearsal": 2880, "scored": 5400}
SESSION_S = SESSIONS.get(MODE, 0)
CLONE_S = 300  # the clone and checkout
# where repro_t4's setup builds vLLM's venv on Kaggle (its BASE/venv-vllm)
VLLM_VENV = "/kaggle/working/venv-vllm"
T0 = time.time()


def remove_venv() -> None:
    shutil.rmtree(VLLM_VENV, ignore_errors=True)


STOPPED = threading.Event()


def descendants(root: int, proc: str = "/proc") -> list[int]:
    """Every process whose parent chain leads to root, parents before
    children. Read from /proc, or from ps where there is no /proc."""
    kids: dict[int, list[int]] = {}
    if os.path.isdir(proc):
        for name in os.listdir(proc):
            if not name.isdigit():
                continue
            try:
                with open(f"{proc}/{name}/stat") as f:
                    stat = f.read()
            except OSError:
                continue  # gone since the listing
            # the name field may hold spaces and brackets: read after the last ")"
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
            kids.setdefault(ppid, []).append(int(name))
    else:
        out = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True
        ).stdout
        for line in out.splitlines():
            pid, ppid = line.split()
            kids.setdefault(int(ppid), []).append(int(pid))
    found, todo, seen = [], [root], {root}
    while todo:
        for k in kids.get(todo.pop(0), []):
            if k not in seen:  # a pid read twice, or its own ancestor
                seen.add(k)
                found.append(k)
                todo.append(k)
    return found


def kill_tree(root: int) -> list[int]:
    """SIGKILL every descendant of root, listed before the first kill (a
    killed parent's children would no longer lead to root). Not root."""
    pids = descendants(root)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass  # already gone
    return pids


def hard_stop() -> None:
    """SESSION_S reached: kill every process descended from this one, drop
    the venv, and exit 124."""
    STOPPED.set()
    print(f"\nSESSION_S {SESSION_S} reached: stopping", flush=True)
    kill_tree(os.getpid())
    remove_venv()
    os._exit(124)


def run_capped(cmd: str, cap_s: float) -> int:
    """A shell command in its own session, its whole group killed at cap_s.
    The exit code, 124 at the cap."""
    p = subprocess.Popen(cmd, shell=True, start_new_session=True)
    try:
        return p.wait(timeout=cap_s)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {cap_s} s: {cmd}", flush=True)
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        p.wait()
        return 124


def run_env(sha: str) -> dict:
    """The environment repro_t4 runs under: this process's, minus any
    NANOSERVE_ or UV_ variable it did not set, plus ENV and the SHA."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("NANOSERVE_", "UV_")) and k not in ("VIRTUAL_ENV",)
    }
    return {**env, **ENV, **MODES[MODE], "NANOSERVE_SHA": sha}


def main() -> int:
    if not re.fullmatch(r"[0-9a-f]{40}", SHA):
        raise SystemExit(f"SHA must be a full 40-hex commit, got {SHA!r}")
    if MODE not in MODES:
        raise SystemExit(f"MODE must be rehearsal or scored, got {MODE!r}")
    # the stop first: the clone below is under it too
    stop = threading.Timer(max(SESSION_S - (time.time() - T0), 0), hard_stop)
    stop.daemon = True
    stop.start()
    os.makedirs(OUT, exist_ok=True)
    rc = run_capped(
        f"rm -rf {SRC} && git clone -q https://github.com/Savi-Swar/nanoserve.git {SRC}"
        f" && git -C {SRC} checkout -q {SHA}",
        CLONE_S,
    )
    if rc:
        stop.cancel()
        raise SystemExit(f"clone or checkout failed: rc {rc}")
    proc = subprocess.Popen(
        [sys.executable, f"{SRC}/scripts/repro_t4.py"], env=run_env(SHA), cwd="/tmp"
    )
    try:
        rc = proc.wait()
    finally:
        if not STOPPED.is_set():
            stop.cancel()
            remove_venv()
    if STOPPED.is_set():
        # the stop killed repro_t4 and is ending this process: its code, 124
        stop.join()
        return 124
    print(f"\nrepro_t4 rc={rc} in {(time.time() - T0) / 60:.1f} min", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
