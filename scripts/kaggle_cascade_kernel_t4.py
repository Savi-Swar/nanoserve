"""Kaggle GPU kernel (one T4, internet on): does a candidate attention
kernel take what 1.15x needs off a shared-prefix decode step, timed alone
(docs/cascade_kernel_t4.md, "The prediction"; scored by
bench/cascade_kernel_summary.py).

Clones nanoserve at SHA and runs its scripts/repro_t4.py with

    NANOSERVE_PARTS = PARTS (below), in that order, each under repro_t4's
    own caps:
      setup            the checkout at SHA, uv sync, vLLM 0.34.0 in its own
                       venv (not served here; setup installs it for every
                       session)
      cuda             the cascade kernel's tests on the GPU that are not
                       one reference check a tile shape and do not run the
                       fp16-dot mode, which is no candidate here (CUDA_TESTS;
                       a skip fails the part). The sweep checks every
                       candidate it times against the torch reference itself
      cascade_sweep    bench.fused_attn_bench micro at the 1.5B attention
                       shape, batch 32: contexts 80 and 396, rows unshared
                       and sharing a 320-token prefix, the served kernels
                       and the 18 candidates
      cascade_confirm  the same cells in a new process: the served kernels
                       and the one candidate the scorer's pick rule reads
                       out of the sweep, 15 repeats

Every file lands in OUT (repro_t4 writes its own tar.gz next to it). The
session stops itself at SESSION_S, counted from the start of this script, so
the clone is under it too. The stop kills every process whose parent chain
leads to this one (repro_t4 and the command it is running; repro_t4 starts
each command in its own session, so a group kill would miss it) and exits
124. Either way vLLM's venv, which setup builds under /kaggle/working, is
removed: Kaggle would save it as output. From remove_venv down this file is
scripts/kaggle_prefix_ceiling_t4.py's text, which
tests/test_prefix_ceiling_t4.py covers.
__SHA__ is replaced at push time:

    NANOSERVE_SHA=<commit> python scripts/kaggle_cascade_kernel_t4.py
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
SRC = "/tmp/nanoserve-src"
OUT = "/kaggle/working/out"
PARTS = "setup,cuda,cascade_sweep,cascade_confirm"
# the kernel tests off the parametrized reference checks (each of those
# compiles its own tile shape, and the sweep checks what it times) and off
# the two that run the fp16-dot mode, which no candidate uses
CUDA_TESTS = (
    "tests/test_cascade_kernel.py "
    "-k 'not matches_the_reference and not low_precision and not prefix_modes'"
)
ENV = {
    "NANOSERVE_PARTS": PARTS,
    "NANOSERVE_OUT": OUT,
    "NANOSERVE_REPO": "/tmp/nanoserve-repro",
    "NANOSERVE_CUDA_TESTS": CUDA_TESTS,
}
SESSION_S = 4500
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
    return {**env, **ENV, "NANOSERVE_SHA": sha}


def main() -> int:
    if not re.fullmatch(r"[0-9a-f]{40}", SHA):
        raise SystemExit(f"SHA must be a full 40-hex commit, got {SHA!r}")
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
