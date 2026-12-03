"""bench.compare's quiet-machine checks: what counts as a foreign process."""

from __future__ import annotations

import os
import subprocess
import sys
import time

from bench import compare


def _comm(pid: int) -> str:
    out = subprocess.check_output(["ps", "-o", "comm=", "-p", str(pid)], text=True)
    return os.path.basename(out.strip())


def test_foreign_processes_excludes_our_pids_by_pid_not_name():
    # a child that burns CPU; the old filter excluded by name ("python"), which
    # also hid Ollama's runner because it is called llama-server like ours
    child = subprocess.Popen([sys.executable, "-c", "while True: pass"])
    try:
        time.sleep(1.5)
        name = _comm(child.pid)
        before, _ = compare.foreign_processes(min_cpu=20.0)
        assert name in [n for n, _ in before], (name, before)
        compare.OUR_PIDS.add(child.pid)
        after, _ = compare.foreign_processes(min_cpu=20.0)
        n_before = sum(1 for n, _ in before if n == name)
        n_after = sum(1 for n, _ in after if n == name)
        assert n_after == n_before - 1, (before, after)
    finally:
        compare.OUR_PIDS.discard(child.pid)
        child.kill()
        child.wait()


def test_self_is_never_foreign():
    assert os.getpid() in compare.OUR_PIDS
    cpu, mem = compare.foreign_processes(min_cpu=0.0, min_mem_mb=0.0)
    me = _comm(os.getpid())
    # thresholds of 0 list every other process; ours is filtered by pid, so the
    # count of processes sharing our executable name is one less than ps shows
    out = subprocess.check_output(["ps", "-Ao", "comm="], text=True)
    n_ps = sum(1 for line in out.splitlines() if os.path.basename(line.strip()) == me)
    assert sum(1 for n, _ in mem if n == me) == n_ps - 1
    assert all(isinstance(n, str) and n == os.path.basename(n) for n, _ in cpu + mem)
    assert mem == sorted(mem, key=lambda x: -x[1])


def test_memory_state_returns_megabytes():
    swap, avail = compare.memory_state()
    assert swap >= 0.0 and avail >= 0.0
    if sys.platform == "darwin":
        # a running Mac always has some pages free or inactive
        assert avail > 0.0
