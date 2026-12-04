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
    # a CPU burner that is NOT our descendant (the shell exits, so launchd
    # adopts it; our own children count as ours, see own_tree). The old
    # filter excluded by name ("python"), which also hid Ollama's runner
    # because it is called llama-server like ours
    pid = int(
        subprocess.check_output(
            [
                "sh",
                "-c",
                f"'{sys.executable}' -c 'while True: pass' >/dev/null 2>&1 & echo $!",
            ],
            text=True,
        )
    )
    try:
        time.sleep(1.5)
        name = _comm(pid)
        before, _ = compare.foreign_processes(min_cpu=20.0)
        assert name in [n for n, _ in before], (name, before)
        compare.OUR_PIDS.add(pid)
        after, _ = compare.foreign_processes(min_cpu=20.0)
        n_before = sum(1 for n, _ in before if n == name)
        n_after = sum(1 for n, _ in after if n == name)
        assert n_after == n_before - 1, (before, after)
    finally:
        compare.OUR_PIDS.discard(pid)
        os.kill(pid, 9)


def test_self_is_never_foreign():
    assert os.getpid() in compare.OUR_PIDS
    cpu, mem = compare.foreign_processes(min_cpu=0.0, min_mem_mb=0.0)
    me = _comm(os.getpid())
    # thresholds of 0 list every other process; ours and our descendants are
    # filtered by pid, so the count sharing our executable name is what ps
    # shows minus our own tree's members of that name
    out = subprocess.check_output(["ps", "-Ao", "pid=,ppid=,comm="], text=True)
    rows = [line.split(None, 2) for line in out.splitlines()]
    pairs = [(int(p), int(pp)) for p, pp, _ in rows]
    ours = compare.own_tree(compare.OUR_PIDS, pairs)
    named = [int(p) for p, _, c in rows if os.path.basename(c.strip()) == me]
    assert os.getpid() in ours
    expect = sum(1 for pid in named if pid not in ours)
    # a process may start or exit between the two ps calls: allow one either way
    assert abs(sum(1 for n, _ in mem if n == me) - expect) <= 1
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
        min_free_pct=30.0,
        max_swap_growth_gb=1.0,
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
    monkeypatch.setattr(compare, "memory_free_pct", lambda: 50.0)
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


def test_our_children_are_ours():
    # vLLM runs its engine in a child process; a child of ours is never foreign
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        out = subprocess.check_output(["ps", "-Ao", "pid=,ppid="], text=True)
        pairs = [tuple(map(int, line.split())) for line in out.splitlines()]
        assert child.pid in compare.own_tree(compare.OUR_PIDS, pairs)
    finally:
        child.kill()
        child.wait()


def test_own_tree_includes_every_descendant():
    from bench.compare import own_tree

    # 10 -> 11 -> 12 (a server's engine core and its worker), 20 unrelated
    pairs = [(10, 1), (11, 10), (12, 11), (20, 1), (21, 20)]
    assert own_tree({10}, pairs) == {10, 11, 12}


def test_preflight_uses_free_memory_not_stale_swap(monkeypatch):
    # 4.2 GB of stale swap with half the memory free: start (swap gate off)
    monkeypatch.setattr(compare, "memory_state", lambda: (4.2 * 1024, 8000.0))
    monkeypatch.setattr(compare, "foreign_processes", lambda: ([], []))
    monkeypatch.setattr(compare, "memory_free_pct", lambda: 50.0)
    assert compare.preflight(_args(max_swap_gb=0)) is None
    # short of memory: refuse, whatever the swap gate says
    monkeypatch.setattr(compare, "memory_free_pct", lambda: 22.0)
    reason = compare.preflight(_args(max_swap_gb=0))
    assert reason and "22% free" in reason and "30%" in reason


def test_memory_free_pct_reads_the_system():
    v = compare.memory_free_pct()
    assert v is None or 0.0 <= v <= 100.0
