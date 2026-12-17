"""bench.compare's quiet-machine checks: what counts as a foreign process."""

from __future__ import annotations

import os
import subprocess
import sys

from bench import compare

# A fixed process table (`ps -Ao pid,ppid,pcpu,rss,comm`): reading the live
# one twice raced other busy processes of the same name, such as a second
# pytest run (failed twice on 2026-12-16). 100 is "us", 101 our child, 102 a
# grandchild; the rest are foreign, two of them with our names.
ME = 100
PS = """  PID  PPID  %CPU      RSS COMM
  100     1  95.0  2097152 /usr/bin/python3.12
  101   100  90.0  3145728 /opt/llama/llama-server
  102   101  50.0     1024 /usr/bin/python3.12
  200     1  97.0     2048 /usr/bin/python3.12
  201     1  60.0  4194304 /opt/ollama/llama-server
  202     1   5.0  1572864 /System/mds_stores
  203     1  25.0      512 /usr/sbin/WindowServer
  bad   row
"""


def _foreign(ours, **kw):
    saved = set(compare.OUR_PIDS)
    compare.OUR_PIDS.clear()
    compare.OUR_PIDS.update(ours)
    try:
        return compare.foreign_processes(ps_output=PS, **kw)
    finally:
        compare.OUR_PIDS.clear()
        compare.OUR_PIDS.update(saved)


def test_foreign_processes_excludes_our_pids_by_pid_not_name():
    cpu, mem = _foreign({ME})
    # ours and our descendants (101, 102) are out; the foreign python and the
    # foreign llama-server, named like ours, are in. Sorted by CPU, basenames
    assert cpu == [("python3.12", 97.0), ("llama-server", 60.0), ("WindowServer", 25.0)]
    assert mem == [("llama-server", 4096), ("mds_stores", 1536)]
    # a foreign pid made ours leaves; the same name elsewhere stays out only
    # by pid: excluding by name would also drop 201
    cpu, _ = _foreign({ME, 200})
    assert cpu == [("llama-server", 60.0), ("WindowServer", 25.0)]
    cpu, mem = _foreign({ME, 201})
    assert cpu == [("python3.12", 97.0), ("WindowServer", 25.0)]
    assert mem == [("mds_stores", 1536)]


def test_self_is_never_foreign():
    assert os.getpid() in compare.OUR_PIDS
    # thresholds of 0 list every foreign row; nothing in our tree appears
    cpu, mem = _foreign({ME}, min_cpu=0.0, min_mem_mb=0.0)
    assert sorted(n for n, _ in cpu) == sorted(
        ["python3.12", "llama-server", "mds_stores", "WindowServer"]
    )
    assert len(mem) == 4 and mem == sorted(mem, key=lambda x: -x[1])
    # with no pid of ours in the table, every row is foreign
    cpu, _ = _foreign({999}, min_cpu=0.0)
    assert len(cpu) == 7


def test_the_thresholds_are_inclusive():
    # rows exactly on min_cpu (20.0%) and min_mem_mb (1024 MB = 1048576 KB)
    # count; a hair under does not
    edge = """  PID  PPID  %CPU      RSS COMM
  300     1  20.0  1048576 /usr/bin/on_both
  301     1  19.9  1048575 /usr/bin/under_both
"""
    saved = set(compare.OUR_PIDS)
    compare.OUR_PIDS.clear()
    try:
        cpu, mem = compare.foreign_processes(ps_output=edge)
    finally:
        compare.OUR_PIDS.update(saved)
    assert cpu == [("on_both", 20.0)]
    assert mem == [("on_both", 1024)]


def test_a_failed_ps_reads_as_no_foreign_process(monkeypatch):
    for err in (OSError("no ps"), subprocess.CalledProcessError(1, "ps")):

        def boom(*a, _err=err, **kw):
            raise _err

        monkeypatch.setattr(compare.subprocess, "check_output", boom)
        assert compare.foreign_processes() == ([], [])


def test_the_live_table_parses():
    # the real ps, read once: it parses into basenames, sorted (no counts:
    # the live table changes under the test)
    cpu, mem = compare.foreign_processes(min_cpu=0.0, min_mem_mb=0.0)
    assert cpu and all(
        isinstance(n, str) and n == os.path.basename(n) for n, _ in cpu + mem
    )
    assert cpu == sorted(cpu, key=lambda x: -x[1]) and mem == sorted(
        mem, key=lambda x: -x[1]
    )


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
