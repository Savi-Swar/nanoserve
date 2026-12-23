"""bench/weight_quant_served.py on CPU: round orders, the paired ratio and
its split by run order on a stand-in clock, a mode that fails to load, and
the tiny model through the real service."""

from __future__ import annotations

import argparse
import json
import threading

import pytest

from bench import weight_quant_served as wq


def test_six_rounds_run_every_order_of_three_arms_once():
    perms = wq.orders(("fp16", "int8", "int4"))
    assert len(perms) == 6 and len(set(perms)) == 6
    assert perms[0] == ("fp16", "int8", "int4")
    # every arm takes every position twice
    for arm in ("fp16", "int8", "int4"):
        assert sorted(p.index(arm) for p in perms) == [0, 0, 1, 1, 2, 2]


class Svc:
    """A service on a clock the test owns: each token costs `cost` seconds,
    plus `first` once per round for whichever arm the clock sees first."""

    def __init__(self, clock, cost):
        self.clock, self.cost = clock, cost
        self.lock = threading.Lock()

    def generate(self, prompt, max_tokens=8, ignore_eos=False):
        assert ignore_eos
        with self.lock:
            self.clock[0] += max_tokens * self.cost
        return {"status": "done", "tokens": max_tokens}


@pytest.fixture
def clock(monkeypatch):
    t = [0.0]
    monkeypatch.setattr(wq.time, "perf_counter", lambda: t[0])
    return t


def _a(**kw):
    base = {"rounds": 6, "waves": 4, "max_tokens": 8}
    return argparse.Namespace(**{**base, **kw})


def test_the_ratio_is_mode_over_fp16_per_round(clock):
    svcs = {"fp16": Svc(clock, 2.0), "int8": Svc(clock, 1.0), "int4": Svc(clock, 4.0)}
    rs = wq.rounds_for(svcs, _a(), 1, wq.PROMPTS)
    assert [x["order"] for x in rs] == [list(p) for p in wq.orders(tuple(svcs))]
    r8, r4 = wq.ratios(rs, "int8"), wq.ratios(rs, "int4")
    assert (r8["mean"], r8["min"], r8["max"]) == (2.0, 2.0, 2.0)
    assert (r4["mean"], r4["min"], r4["max"]) == (0.5, 0.5, 0.5)
    assert r8["n_mode_first"] == 3 and r4["n_mode_first"] == 3
    for x in rs:
        assert x["arms"]["fp16"]["tokens"] == 4 * 8


def test_the_split_by_order_keeps_the_orders_apart():
    # int8 twice as fast as fp16 when it runs first, half as fast after
    def rnd(r, order, i8):
        return {
            "round": r,
            "order": order,
            "arms": {"fp16": {"tok_s": 100.0}, "int8": {"tok_s": i8}},
        }

    rs = [
        rnd(0, ["int8", "fp16"], 200.0),
        rnd(1, ["fp16", "int8"], 50.0),
        rnd(2, ["int8", "fp16"], 200.0),
        rnd(3, ["fp16", "int8"], 50.0),
    ]
    r = wq.ratios(rs, "int8")
    assert (r["mode_first"], r["mode_second"], r["n_mode_first"]) == (2.0, 0.5, 2)
    assert (r["mean"], r["min"], r["max"]) == (1.25, 0.5, 2.0)
    assert [p["mode_first"] for p in r["per_round"]] == [True, False, True, False]


def test_a_mode_that_fails_to_load_is_recorded_and_left_out(monkeypatch, tmp_path):
    real = wq._runner

    def runner(a, mode):
        if mode == "int4":
            raise RuntimeError("_weight_int4pack_mm needs sm80")
        return real(a, mode)

    monkeypatch.setattr(wq, "_runner", runner)
    out = tmp_path / "w.json"
    argv = ["--tiny", "--device", "cpu", "--rounds", "2", "--waves", "2",
            "--max-tokens", "4", "--concurrency", "1", "--out", str(out)]  # fmt: skip
    assert wq.main(argv) == 0
    d = json.loads(out.read_text())
    assert d["arms"] == ["fp16", "int8"]
    assert "sm80" in d["errors"]["int4"]
    assert list(d["cells"]["1"]["ratio"]) == ["int8"]


def test_the_tiny_model_through_the_service(tmp_path):
    out = tmp_path / "w.json"
    argv = ["--tiny", "--device", "cpu", "--rounds", "6", "--waves", "1",
            "--max-tokens", "6", "--concurrency", "1", "3", "--out", str(out)]  # fmt: skip
    assert wq.main(argv) == 0
    d = json.loads(out.read_text())
    assert d["arms"] == ["fp16", "int8", "int4"] and not d["errors"]
    assert d["info"]["int8"]["quant"] == "int8" and d["info"]["fp16"]["quant"] is None
    assert d["info"]["fp16"]["dtype"] == "torch.float32"  # the tiny model on CPU
    for c in ("1", "3"):
        cell = d["cells"][c]
        assert len(cell["rounds"]) == 6 and cell["not_done"] == 0
        for x in cell["rounds"]:
            assert all(v["tokens"] == int(c) * 6 for v in x["arms"].values())
        assert set(cell["ratio"]) == {"int8", "int4"}
        assert cell["ratio"]["int8"]["n_mode_first"] == 3


def test_a_run_cut_short_leaves_the_rounds_it_finished(monkeypatch, tmp_path, capsys):
    real = wq.run_arm
    calls = {"n": 0}

    def run_arm(svc, prompts, n, c, mt):
        # warm rounds use at most 16 tokens; count timed arms at c=2 only
        if c == 2 and mt == 20:
            calls["n"] += 1
            if calls["n"] == 5:  # the third round's first arm
                raise KeyboardInterrupt("the cap")
        return real(svc, prompts, n, c, mt)

    monkeypatch.setattr(wq, "run_arm", run_arm)
    out = tmp_path / "w.json"
    argv = ["--tiny", "--device", "cpu", "--modes", "int8", "--rounds", "6",
            "--waves", "1", "--max-tokens", "20", "--concurrency", "1", "2",
            "--out", str(out)]  # fmt: skip
    with pytest.raises(KeyboardInterrupt):
        wq.main(argv)
    d = json.loads(out.read_text())
    assert d["complete"] is False and d["arms"] == ["fp16", "int8"]
    assert len(d["cells"]["1"]["rounds"]) == 6
    assert len(d["cells"]["2"]["rounds"]) == 2
    assert d["cells"]["2"]["ratio"]["int8"]["n_mode_first"] == 1
    printed = capsys.readouterr().out
    assert printed.count("] c1 round ") == 6 and printed.count("] c2 round ") == 2
    assert "] built fp16" in printed and "] built int8" in printed
    assert "] c2 warm round done" in printed
    assert not (tmp_path / "w.json.tmp").exists()


def test_a_finished_run_is_marked_complete(tmp_path):
    out = tmp_path / "w.json"
    argv = ["--tiny", "--device", "cpu", "--modes", "int8", "--rounds", "2",
            "--waves", "1", "--max-tokens", "4", "--concurrency", "1",
            "--out", str(out)]  # fmt: skip
    assert wq.main(argv) == 0
    d = json.loads(out.read_text())
    assert d["complete"] is True and d["seconds"] > 0
    assert len(d["cells"]["1"]["rounds"]) == 2


def test_the_file_records_the_int8_gemv_launches(tmp_path, monkeypatch):
    """Off CUDA the kernel never runs, so the CPU file says 0 launches in the
    run, whatever the process launched before it (the scored T4 session's
    tests part failed when the CUDA tests ran first and this read the
    process's total, 27); the T4 scorer needs the field above 0."""
    from server.kernels import int8_gemv

    monkeypatch.setattr(int8_gemv, "KERNEL_CALLS", 27)
    out = tmp_path / "w.json"
    wq.main(
        "--tiny --device cpu --rounds 2 --modes int8 --concurrency 1 "
        f"--waves 1 --max-tokens 4 --out {out}".split()
    )
    d = json.loads(out.read_text())
    assert d["int8_gemv"] == {"kernel_calls": 0, "table_entries": 0}


def test_the_file_counts_every_launch_inside_the_run(tmp_path, monkeypatch):
    """The kernel launching inside the run (a stand-in for the Triton call on
    the CPU) is counted: every launch from build, warm-up and the rounds,
    none from before the run."""
    from server.kernels import int8_gemv as ig

    seen = []

    def fake(x, q, scale, bias, cfg):
        seen.append(x.shape[0])
        ig.KERNEL_CALLS += 1
        return ig.reference(x, q, scale, bias).to(scale.dtype)

    monkeypatch.setattr(ig, "KERNEL_CALLS", 27)
    monkeypatch.setattr(ig, "enabled", lambda x: True)
    monkeypatch.setattr(ig, "int8_gemv", fake)
    # a loaded table: the file records its size (the scorer's kernel_ran
    # needs it above 0)
    table = {(1, 8, 16): {"block_n": 16}, (4, 8, 16): {"block_n": 16}}
    monkeypatch.setattr(ig, "_TABLE", dict(table))
    monkeypatch.setattr(ig, "_TABLE_ENV_READ", True)
    out = tmp_path / "w.json"
    wq.main(
        "--tiny --device cpu --rounds 2 --modes int8 --concurrency 1 "
        f"--waves 1 --max-tokens 4 --out {out}".split()
    )
    d = json.loads(out.read_text())
    assert len(seen) > 0 and all(m <= ig.MAX_M for m in seen)
    assert d["int8_gemv"]["kernel_calls"] == len(seen)
    assert d["int8_gemv"]["table_entries"] == len(table)
    assert ig.KERNEL_CALLS == 27 + len(seen)
