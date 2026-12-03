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


def _args(**kw):
    import argparse

    base = dict(
        max_load=4.0,
        max_foreign_cpu=50.0,
        max_foreign_mem_mb=1024.0,
        max_swap_gb=2.0,
        refuse_foreign_mem_gb=4.0,
        max_tokens=128,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def _run(run, load=1.0, cpu=(), mem=()):
    return compare.RunResult(
        run=run,
        wall=10.0,
        load_1m_before=load,
        load_1m_after=load,
        foreign_cpu=list(cpu),
        foreign_mem=list(mem),
        swap_used_mb=512.0,
        mem_available_mb=4096.0,
        requests=8,
        errors=0,
        completion_tokens=1024,
        tokens_per_s=100.0,
        ttft_p50_ms=50.0,
        ttft_p99_ms=60.0,
        tpot_p50_ms=10.0,
        samples=[],
    )


def test_footer_names_the_process_that_tripped_each_run():
    cells = [
        compare.Cell(
            "nanoserve/paged",
            32,
            64,
            [
                _run(0),
                _run(1, cpu=[("raft_sim-5a85", 199.6), ("WindowServer", 21.0)]),
                _run(2, load=5.1, mem=[("llama-server", 2037)]),
            ],
            ["serve.py"],
        )
    ]
    footer = compare.render_footer(cells, None, 3, _args())
    assert "CONTENTION: 2 run(s)" in footer
    assert "- nanoserve/paged concurrency 32 run 1: raft_sim-5a85 199.6% CPU" in footer
    assert (
        "- nanoserve/paged concurrency 32 run 2: load 5.1; llama-server 2037 MB resident"
        in footer
    )
    assert "WindowServer" not in footer  # below the CPU threshold, not a trip
    assert "run 0" not in footer


def test_footer_quiet_when_nothing_trips():
    cells = [compare.Cell("nanoserve/paged", 1, 8, [_run(0), _run(1)], ["serve.py"])]
    footer = compare.render_footer(cells, None, 2, _args())
    assert "Machine was quiet" in footer and "CONTENTION" not in footer
    assert "swap used at most 0.5 GB" in footer


def test_preflight_refuses_on_swap_or_large_foreign_process(monkeypatch):
    monkeypatch.setattr(compare, "memory_state", lambda: (3 * 1024.0, 2048.0))
    monkeypatch.setattr(compare, "foreign_processes", lambda: ([], []))
    reason = compare.preflight(_args())
    assert reason and "swap in use is 3.0 GB" in reason
    assert compare.preflight(_args(max_swap_gb=0)) is None

    monkeypatch.setattr(compare, "memory_state", lambda: (0.0, 8192.0))
    monkeypatch.setattr(
        compare, "foreign_processes", lambda: ([], [("llama-server", 9800)])
    )
    reason = compare.preflight(_args())
    assert reason and "llama-server" in reason and "9800" in reason
    assert compare.preflight(_args(refuse_foreign_mem_gb=16)) is None
