"""bench.compare's per-cell settle (docs/mac_demo_defaults.md, addendum 4): before
a cell's first timed run, wait for a window with 0 swap-outs, and optionally count
the swap-growth abort from there instead of from the session's start."""

from __future__ import annotations

import json

import pytest

from bench import compare


class Fake:
    """A swap-out counter that advances by a scripted delta per window, and a
    clock that moves only when the settle sleeps."""

    def __init__(self, deltas, start=1000):
        self.deltas, self.n, self.t, self.reads = list(deltas), start, 0.0, 0

    def read(self):
        self.reads += 1
        if self.reads % 2 == 0 and self.deltas:  # the read that closes a window
            self.n += self.deltas.pop(0)
        return self.n

    def sleep(self, s):
        self.t += s

    def clock(self):
        return self.t


def test_settles_on_the_first_window_with_no_swap_outs():
    f = Fake([5, 0, 7])
    got = compare.settle_swapouts(60, 600, "x", f.read, f.sleep, f.clock)
    assert got == {"settled": True, "windows": [5, 0], "waited_s": 120.0}


def test_gives_up_after_the_timeout_with_every_window_recorded():
    f = Fake([1] * 20)
    got = compare.settle_swapouts(60, 600, "x", f.read, f.sleep, f.clock)
    assert got["settled"] is False
    assert got["windows"] == [1] * 10 and got["waited_s"] == 600.0
    assert got["reason"] == "no 60s window with 0 swap-outs within 600s"


def test_fails_closed_without_a_counter():
    got = compare.settle_swapouts(
        60, 600, "x", lambda: None, lambda s: None, lambda: 0.0
    )
    assert got["settled"] is False
    assert got["reason"] == "the swap-out counter could not be read"


def test_the_counter_reads_this_machine():
    n = compare.swapouts_count()
    if n is None:
        pytest.skip("no vm_stat or /proc/vmstat here")
    assert isinstance(n, int) and n >= 0


def _harness(monkeypatch, swap_mb, settle=None):
    """main() with fake servers and runs; memory_state returns swap_mb in turn."""

    class FakeServer:
        def __init__(self, spec, log):
            self.info, self.spec = {}, spec

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def spec_counters(self):
            return {}

    def fake_summarize(r, *a):
        lists = {"foreign_cpu": [], "foreign_mem": [], "samples": []}
        zeros = {f: 0 for f in compare.RunResult.__dataclass_fields__}
        return compare.RunResult(**zeros | lists | {"run": r, "gpu": None})

    seq = iter(swap_mb)
    last = [swap_mb[0]]

    def mem():
        last[0] = next(seq, last[0])
        return last[0], 4000.0

    loops = []
    monkeypatch.setattr(compare, "Server", FakeServer)
    monkeypatch.setattr(
        compare, "closed_loop", lambda *a, **k: loops.append(a) or ([], 1.0)
    )
    monkeypatch.setattr(compare, "summarize", fake_summarize)
    monkeypatch.setattr(compare, "preflight", lambda a: None)
    monkeypatch.setattr(compare, "gpu_state", lambda: None)
    monkeypatch.setattr(compare, "wait_quiet", lambda *a: None)
    monkeypatch.setattr(compare, "memory_state", mem)
    settles = []
    if settle is not None:

        def fake_settle(w, t, label):
            settles.append((w, t, label))
            return dict(settle)

        monkeypatch.setattr(compare, "settle_swapouts", fake_settle)
    return loops, settles


def _argv(tmp_path, *extra):
    return [
        "--servers",
        "nanoserve",
        "--concurrency",
        "1",
        "--runs",
        "2",
        "--warmup",
        "0",
        "--out",
        str(tmp_path / "r.json"),
        "--md",
        str(tmp_path / "r.md"),
        *extra,
    ]


def test_an_unsettled_cell_aborts_before_any_timed_run(tmp_path, monkeypatch):
    no = {"settled": False, "reason": "no 60s window", "windows": [3] * 10}
    loops, settles = _harness(monkeypatch, [5000.0], settle=no)
    rc = compare.main(_argv(tmp_path, "--settle-swapouts-s", "60"))
    assert rc == 4 and loops == []
    assert settles == [(60.0, 600.0, "nanoserve/paged c1")]
    got = json.loads((tmp_path / "r.json").read_text())
    assert got["complete"] is False
    (cell,) = got["cells"]
    assert cell["runs"] == [] and cell["pre_run"]["settle"] == no


def test_growth_counts_from_the_cell_after_its_settle(tmp_path, monkeypatch):
    ok = {"settled": True, "windows": [9, 0], "waited_s": 120.0}
    # session start 5,000 MB; startup pages to 6,500 (+1.5 GB); the timed runs
    # add 100 MB. From the cell's first timed run that is +0.1 GB: no abort
    loops, _ = _harness(monkeypatch, [5000.0, 6500.0, 6550.0, 6600.0], settle=ok)
    argv = _argv(tmp_path, "--settle-swapouts-s", "60", "--swap-growth-from", "cell")
    assert compare.main(argv) == 0
    (cell,) = json.loads((tmp_path / "r.json").read_text())["cells"]
    assert len(cell["runs"]) == 2
    assert cell["pre_run"] == {"settle": ok, "swap_growth_base_mb": 6500.0}


def test_growth_from_the_session_still_counts_startup(tmp_path, monkeypatch):
    ok = {"settled": True, "windows": [0], "waited_s": 60.0}
    loops, _ = _harness(monkeypatch, [5000.0, 6500.0, 6550.0], settle=ok)
    rc = compare.main(_argv(tmp_path, "--settle-swapouts-s", "60"))
    assert rc == 3 and len(loops) == 1


def test_defaults_are_unchanged(tmp_path, monkeypatch):
    loops, settles = _harness(monkeypatch, [5000.0, 5100.0, 5200.0, 5300.0])
    args = compare.parse_args(_argv(tmp_path))
    assert args.settle_swapouts_s == 0.0 and args.swap_growth_from == "session"
    assert args.settle_timeout_s == 600.0
    assert compare.main(_argv(tmp_path)) == 0 and len(loops) == 2
    (cell,) = json.loads((tmp_path / "r.json").read_text())["cells"]
    assert cell["pre_run"] == {"swap_growth_base_mb": 5000.0}
