"""The fair-baseline rerun of the decode kernel: the bench's arms, the frozen
scorer and the Kaggle wrapper (docs/kernel_fair_t4.md)."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from bench import kernel_fair as kf
from bench import kernel_fair_summary as ks

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "kernel_fair_t4.md"
SHA = "a" * 40
SMALL = {"heads": 14, "kv_heads": 2, "head_dim": 8, "seq_len": 33}


def wrapper():
    spec = importlib.util.spec_from_file_location(
        "kaggle_kernel_fair", ROOT / "scripts" / "kaggle_kernel_fair.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def exact(q, k, v):
    """Attention written out, one query head at a time."""
    g = q.shape[1] // k.shape[1]
    out = torch.empty_like(q)
    for h in range(q.shape[1]):
        w = torch.einsum("bd,btd->bt", q[:, h], k[:, h // g]) * q.shape[-1] ** -0.5
        out[:, h] = torch.einsum("bt,btd->bd", w.softmax(-1), v[:, h // g])
    return out


def small_calls():
    q, k, v = kf.tensors(3, "cpu", torch.float32, SMALL)
    return q, k, v, kf.build(q, k, v, exact)


def test_every_arm_computes_the_same_attention():
    q, k, v, calls = small_calls()
    assert tuple(calls) == kf.ARMS
    want = exact(q, k, v)
    for n in set(kf.ARMS) - {"copies"}:
        torch.testing.assert_close(calls[n]().reshape(q.shape), want)
    diffs = kf.check(calls, q)
    assert set(diffs) == set(kf.ARMS) - {"repeat_sdpa", "copies"}
    assert max(diffs.values()) < 1e-5
    calls["sdpa_gqa"] = lambda: want + 1
    assert kf.check(calls, q)["sdpa_gqa"] > 0.9


def test_only_the_arms_that_should_copy_do(monkeypatch):
    """The no-copy arms hand SDPA the stored tensors; the copies of
    sdpa_repeated are made before the call; repeat_sdpa makes two in it."""
    q, k, v, calls = small_calls()
    real, made = torch.Tensor.repeat_interleave, []

    def spy(self, *a, **kw):
        made.append(1)
        return real(self, *a, **kw)

    monkeypatch.setattr(torch.Tensor, "repeat_interleave", spy)
    n = {}
    for name, fn in calls.items():
        made.clear()
        fn()
        n[name] = len(made)
    assert n == {
        "kernel": 0,
        "repeat_sdpa": 2,
        "copies": 2,
        "sdpa_repeated": 0,
        "sdpa_grouped": 0,
        "sdpa_gqa": 0,
    }
    seen = []

    def sdpa(a, b, c, **kw):
        seen.append((a.data_ptr(), b.data_ptr(), c.data_ptr(), b.shape[1], kw))
        return torch.zeros(a.shape)

    monkeypatch.setattr(kf.F, "scaled_dot_product_attention", sdpa)
    calls = kf.build(q, k, v, exact)
    calls["sdpa_grouped"]()
    calls["sdpa_gqa"]()
    ptrs = (q.data_ptr(), k.data_ptr(), v.data_ptr(), 2)
    assert seen == [(*ptrs, {}), (*ptrs, {"enable_gqa": True})]


def test_every_arm_is_timed_in_every_position():
    s = kf.schedule(kf.ARMS, 12, "forward")
    for pos in range(len(kf.ARMS)):
        assert sorted(r[pos] for r in s) == sorted(kf.ARMS * 2)
    r = kf.schedule(kf.ARMS, 12, "reverse")
    assert r[0] == s[0][::-1]
    assert all(sorted(x) == sorted(kf.ARMS) for x in r)


def test_the_inputs_shape_and_clock_are_kernel_benchs():
    src = (ROOT / "bench" / "kernel_bench.py").read_text()
    lines = [
        "torch.manual_seed(B)",
        "q = torch.randn(B, H, D,",
        "k = torch.randn(B, Hkv, T, D,",
        "v = torch.randn(B, Hkv, T, D,",
    ]
    for text in (src, (ROOT / "bench" / "kernel_fair.py").read_text()):
        at = [text.index(x) for x in lines]
        assert at == sorted(at)
    d = json.loads((ROOT / "results" / "kernel_bench.json").read_text())
    assert d["heads"] == kf.SHAPE["heads"] and d["kv_heads"] == kf.SHAPE["kv_heads"]
    assert d["head_dim"] == kf.SHAPE["head_dim"]
    assert d["seq_len"] == kf.SHAPE["seq_len"]
    assert tuple(r["batch"] for r in d["rows"]) == kf.BATCHES


def test_a_cell_times_each_arm_once_a_round_and_keeps_every_time(monkeypatch):
    monkeypatch.setattr(kf, "smi", lambda: "x")
    q, _, _, calls = small_calls()
    log = []

    def timer(fn, warm, iters):
        log.append((next(n for n, f in calls.items() if f is fn), warm, iters))
        return float(len(log))

    c = kf.cell(3, calls, q, "reverse", 4, 10, 50, timer)
    assert [x[0] for x in log] == sum(kf.schedule(kf.ARMS, 4, "reverse"), [])
    assert {x[1:] for x in log} == {(10, 50)}
    assert all(len(x) == 4 for x in c["ms"].values())
    assert sorted(sum(c["ms"].values(), [])) == [float(i) for i in range(1, 25)]
    assert set(c["backends"]) == {n for n in kf.ARMS if "sdpa" in n}


# ---------------------------------------------------------------- the scorer


def a_pass(order, ms):
    """ms(batch) -> the arms' times; each round adds up to 1%."""
    return {
        "order": order,
        "session": "s1",
        "sha": SHA,
        "dirty": "",
        "rounds": 12,
        "warm": 10,
        "iters": 50,
        "shape": dict(kf.SHAPE),
        "environment": {"gpu": "Tesla T4"},
        "complete": True,
        "cells": [
            {
                "batch": B,
                "ms": {
                    n: [x * (1 + 0.01 * r / 11) for r in range(12)]
                    for n, x in ms(B).items()
                },
                "max_abs_diff": {
                    n: 0.001 for n in kf.ARMS if n not in ("repeat_sdpa", "copies")
                },
            }
            for B in kf.BATCHES
        ],
    }


def expected(B):
    """Every item holds: 5x and 7x the old way, 3x repeated, level or slower
    against the no-copy arms."""
    return {
        "kernel": 1.0,
        "repeat_sdpa": 5.0 if B == 1 else 7.0,
        "copies": 4.0,
        "sdpa_repeated": 3.0,
        "sdpa_grouped": 0.5,
        "sdpa_gqa": 0.6,
    }


def session(ms=expected):
    return {
        "setup": {"session": "s1", "sha": SHA, "dirty": "", "rc_sync": 0},
        "cuda": {
            "kernel": {"rc": 0, "passed": 18, "skipped": 0},
            "fair": {"rc": 0, "passed": 50, "skipped": 0},
        },
        "forward": a_pass("forward", ms),
        "reverse": a_pass("reverse", ms),
    }


def test_the_expected_session_scores_six_of_six():
    s = ks.score(session(), SHA)
    assert s["verdict"] == "scored" and s["items_held"] == 6, s["items"]
    assert s["claim"]["kind"] == "not_faster"
    assert s["claim"]["slower_at"] == list(kf.BATCHES)
    b32 = s["rows"][-1]
    assert b32["fair"]["baseline"] == "sdpa_grouped"
    assert b32["copies_share"] == pytest.approx([4 / 7, 4 / 7])


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["setup"].update(sha="b" * 40),
        lambda d: d["setup"].update(dirty=" M x"),
        lambda d: d["setup"].update(rc_sync=1),
        lambda d: d.update(setup=None),
        lambda d: d["setup"].pop("session"),
        lambda d: [d[x].pop("session") for x in ("setup", "forward", "reverse")],
        lambda d: d["forward"].update(session="s2"),
        lambda d: d["reverse"].update(session="s2"),
        lambda d: d["forward"].update(sha="b" * 40),
        lambda d: d["reverse"].update(sha="b" * 40),
        lambda d: d["forward"].update(dirty=" M x"),
        lambda d: d["reverse"].update(dirty=None),
        lambda d: d["reverse"]["environment"].update(torch="2.14.0"),
        lambda d: d.update(cuda=None),
        lambda d: d["cuda"].pop("kernel"),
        lambda d: d["cuda"].pop("fair"),
        lambda d: d["cuda"]["kernel"].update(rc=1),
        lambda d: d["cuda"]["kernel"].update(passed=17),
        lambda d: d["cuda"]["kernel"].update(skipped=1),
        lambda d: d["cuda"]["fair"].update(rc=1),
        lambda d: d["cuda"]["fair"].update(passed=0),
        lambda d: d["cuda"]["fair"].update(skipped=1),
        lambda d: d.update(reverse=None),
        lambda d: d.update(reverse=copy.deepcopy(d["forward"])),
        lambda d: d["forward"].update(complete=False),
        lambda d: d["forward"].update(rounds=11),
        lambda d: d["forward"].update(iters=5),
        lambda d: d["forward"].update(warm=0),
        lambda d: d["reverse"]["cells"][1]["ms"]["copies"].__setitem__(4, 0.0),
        lambda d: d["forward"]["shape"].update(seq_len=512),
        lambda d: d["forward"]["environment"].update(gpu="Tesla P100"),
        lambda d: d["forward"]["cells"].pop(),
        lambda d: d["forward"]["cells"][2]["ms"].pop("sdpa_gqa"),
        lambda d: d["forward"]["cells"][2]["ms"]["kernel"].pop(),
        lambda d: d["reverse"]["cells"][0]["max_abs_diff"].update(kernel=0.03),
        lambda d: d["reverse"]["cells"][0]["max_abs_diff"].update(kernel=float("nan")),
        lambda d: d["reverse"]["cells"][0]["max_abs_diff"].pop("sdpa_grouped"),
    ],
)
def test_an_incomplete_or_wrong_session_is_void(change):
    d = session()
    change(d)
    s = ks.score(d, SHA)
    assert s["verdict"] == "void"
    assert not s.get("claim")


def test_the_pin_must_be_a_full_commit():
    d = session()
    d["setup"]["sha"] = "aaaaaaa"
    assert ks.score(d, "aaaaaaa")["verdict"] == "void"


@pytest.mark.parametrize(
    "arm,batch,ms,item",
    [
        ("repeat_sdpa", 1, 2.9, "3_old_baseline_reproduces"),
        ("repeat_sdpa", 1, 6.6, "3_old_baseline_reproduces"),
        ("repeat_sdpa", 32, 5.4, "3_old_baseline_reproduces"),
        ("repeat_sdpa", 32, 10.1, "3_old_baseline_reproduces"),
        ("sdpa_repeated", 32, 1.7, "4_repeated_outside_the_clock_b32"),
        ("sdpa_repeated", 32, 5.1, "4_repeated_outside_the_clock_b32"),
    ],
)
def test_a_band_missed_in_one_pass_loses_its_item(arm, batch, ms, item):
    d = session()
    d["reverse"] = a_pass(
        "reverse", lambda B: {**expected(B), **({arm: ms} if B == batch else {})}
    )
    s = ks.score(d, SHA)
    assert [k for k, v in s["items"].items() if not v] == [item]


def test_a_lead_over_the_no_copy_arms_loses_items_5_and_6():
    fast = {"sdpa_grouped": 1.4, "sdpa_gqa": 1.5}
    s = ks.score(session(lambda B: {**expected(B), **fast}), SHA)
    lost = [k for k, v in s["items"].items() if not v]
    assert lost == ["5_no_copy_under_1_3x_everywhere", "6_pytorch_faster_at_b32"]
    assert s["claim"]["kind"] == "faster_everywhere"
    assert s["claim"]["faster_lowest"] == pytest.approx(1.395, abs=0.006)


def test_the_fair_baseline_is_the_faster_no_copy_arm_at_each_batch():
    def ms(B):
        return {**expected(B), "sdpa_gqa": 0.3 if B == 8 else 0.6}

    s = ks.score(session(ms), SHA)
    got = {r["batch"]: r["fair"]["baseline"] for r in s["rows"]}
    assert got == {b: "sdpa_gqa" if b == 8 else "sdpa_grouped" for b in kf.BATCHES}


def test_faster_needs_ranges_apart_in_both_passes():
    def ms(x):
        return lambda B: {**expected(B), "sdpa_grouped": x, "sdpa_gqa": 9.0}

    d = session(ms(1.2))
    assert ks.score(d, SHA)["rows"][0]["fair"]["verdict"] == "kernel"
    # one slow round of the kernel's in one pass: the ranges touch
    d["reverse"]["cells"][0]["ms"]["kernel"][3] = 1.2
    s = ks.score(d, SHA)
    assert s["rows"][0]["fair"]["verdict"] == "level"
    assert s["claim"]["kind"] == "mixed" and s["claim"]["level_at"] == [1]
    # the same the other way: PyTorch ahead, then one slow round of its own
    d = session(ms(0.8))
    assert ks.score(d, SHA)["rows"][0]["fair"]["verdict"] == "pytorch"
    d["reverse"]["cells"][0]["ms"]["sdpa_grouped"][3] = 1.0
    assert ks.score(d, SHA)["rows"][0]["fair"]["verdict"] == "level"
    # the passes disagree
    d = session(ms(1.2))
    d["reverse"] = a_pass("reverse", ms(0.8))
    assert ks.score(d, SHA)["rows"][0]["fair"]["verdict"] == "level"


def test_items_5_and_6_read_both_passes_and_level_is_not_a_win():
    def ms(x):
        return lambda B: {**expected(B), "sdpa_grouped": x, "sdpa_gqa": 9.0}

    lost = {}
    for name, fwd, rev in (
        ("slow forward", 1.4, 0.5),
        ("slow reverse", 0.5, 1.4),
        ("level", 1.0, 1.0),
    ):
        d = session(ms(fwd))
        d["reverse"] = a_pass("reverse", ms(rev))
        s = ks.score(d, SHA)
        assert s["verdict"] == "scored"
        lost[name] = [k[0] for k, v in s["items"].items() if not v]
    assert lost == {
        "slow forward": ["5", "6"],
        "slow reverse": ["5", "6"],
        "level": ["6"],
    }


def test_a_mixed_claims_range_covers_only_the_faster_batches():
    at = {1: 2.0, 4: 1.5, 8: 1.25, 16: 1.0, 32: 0.5}
    c = ks.score(
        session(lambda B: {**expected(B), "sdpa_grouped": at[B], "sdpa_gqa": 9.0}), SHA
    )["claim"]
    assert c["kind"] == "mixed"
    assert (c["faster_at"], c["level_at"], c["slower_at"]) == ([1, 4, 8], [16], [32])
    assert (c["faster_lowest"], c["faster_highest"]) == (1.25, 2.0)
    none = ks.score(session(), SHA)["claim"]
    assert none["kind"] == "not_faster"
    assert none["faster_lowest"] is None and none["faster_highest"] is None


def test_a_claimed_speedup_rounds_down_and_takes_the_worse_pass():
    d = session(lambda B: {**expected(B), "sdpa_grouped": 1.299, "sdpa_gqa": 9.0})
    d["reverse"] = a_pass(
        "reverse", lambda B: {**expected(B), "sdpa_grouped": 1.259, "sdpa_gqa": 9.0}
    )
    f = ks.score(d, SHA)["rows"][0]["fair"]
    assert (f["speedup_at_least"], f["speedup_at_most"]) == (1.25, 1.3)


def test_the_cli_reads_a_session_directory(tmp_path, capsys):
    for n, x in session().items():
        (tmp_path / f"{n}.json").write_text(json.dumps(x))
    out = tmp_path / "summary.json"
    assert ks.main([str(tmp_path), "--pinned", SHA, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["items_held"] == 6
    (tmp_path / "reverse.json").unlink()
    assert ks.main([str(tmp_path), "--pinned", SHA]) == 1


# ------------------------------------------------------- the doc, the wrapper


def test_the_doc_states_the_scorers_constants():
    t = " ".join(DOC.read_text().split())
    (a1, b1), (a32, b32) = ks.OLD_BAND[1], ks.OLD_BAND[32]
    assert f"{a1}x to {b1}x at batch 1 and {a32}x to {b32}x at batch 32" in t
    lo, hi = ks.REPEATED_BAND
    assert f"Over sdpa_repeated at batch 32 the kernel is {lo}x to {hi}x" in t
    assert f"the kernel is under {ks.FAIR_MAX}x at every batch" in t
    assert f"within {ks.ATOL} of repeat_sdpa's output" in t
    assert (
        f"timed {ks.ROUNDS} times at each batch, {ks.ITERS} calls a time after "
        f"{ks.WARM} to warm up"
    ) in t
    for n in kf.ARMS:
        assert f"**{n}:**" in t
    for kind in ("faster_everywhere", "mixed", "not_faster"):
        assert f"**{kind}:**" in t
    assert set(ks.NO_COPY) == {"sdpa_grouped", "sdpa_gqa"}


def test_the_docs_estimate_follows_from_the_committed_files():
    cells = json.loads((ROOT / "results" / "verify_attn_bench_t4.json").read_text())
    (c,) = [c for c in cells["cells"] if (c["B"], c["rows"], c["ctx"]) == (4, 9, 640)]
    assert round(c["us"]["sdpa"]["median_us"]) == 99
    assert 4 * 12 * 640 * 128 * 2 * 2 / 1e6 == pytest.approx(15.7, abs=0.1)
    s = kf.SHAPE
    mb = 32 * s["kv_heads"] * s["seq_len"] * s["head_dim"] * 2 * 2 / 1e6
    assert f"reads {mb:.1f} MB here" in DOC.read_text()
    rows = json.loads((ROOT / "results" / "kernel_bench.json").read_text())["rows"]
    assert round(rows[-1]["triton_split_ms"], 2) == 0.42
    assert int(rows[0]["triton_split_ms"] * 1000) == 97


def test_the_wrapper_runs_both_orders_with_the_scorers_settings(monkeypatch, tmp_path):
    w = wrapper()
    cmds = []

    def run(cmd, cap_s, cwd=None):
        cmds.append((cmd, cap_s))
        return 0, {"git rev-parse HEAD": SHA + "\n"}.get(
            cmd, "" if "status" in cmd else "18 passed, 22 deselected in 2s"
        )

    monkeypatch.setattr(w, "run", run)
    monkeypatch.setattr(w, "SHA", SHA)
    monkeypatch.setattr(w, "OUT", str(tmp_path))
    assert w.main() == 0
    benches = [c for c, _ in cmds if "-m bench.kernel_fair" in c]
    assert [re.search(r"--order (\w+)", c)[1] for c in benches] == list(ks.PASSES)
    assert all(f"--out {tmp_path}/{p}.json" in c for p, c in zip(ks.PASSES, benches))
    assert not any(re.search(r"--(rounds|warm|iters)", c) for c in benches)
    src = (ROOT / "bench" / "kernel_fair.py").read_text()
    for name, want in (("rounds", 12), ("warm", 10), ("iters", 50)):
        assert f'"--{name}", type=int, default={want}' in src
    setup = json.loads((tmp_path / "setup.json").read_text())
    ids = {re.search(r"--session (\w+)", c)[1] for c in benches}
    assert ids == {setup["session"]} and len(setup["session"]) == 32
    assert setup["sha"] == SHA and setup["dirty"] == "" and setup["rc_sync"] == 0
    cuda = json.loads((tmp_path / "cuda.json").read_text())
    assert ks.tests_ran(cuda)
    ran = [c for c, _ in cmds if "-m pytest" in c]
    assert len(ran) == 2 and all("-rfEs" in c for c in ran)
    assert ran[0].endswith("tests/test_kernel_equivalence.py -k kernel_matches_sdpa")
    assert ran[1].endswith("tests/test_kernel_fair.py")


def test_the_kernel_test_count_is_what_the_wrapper_selects(tmp_path):
    which = wrapper().TESTS["kernel"].split()
    cmd = [sys.executable, "-B", "-m", "pytest", "--collect-only", "-q", *which]
    cmd += ["-p", "no:cacheprovider", f"--basetemp={tmp_path / 't'}"]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    got = [x for x in out.stdout.splitlines() if "::" in x]
    assert len(got) == ks.KERNEL_TESTS, out.stdout[-800:]
    t = " ".join(DOC.read_text().split())
    assert f"exactly {ks.KERNEL_TESTS} passed, none skipped" in t


def test_a_pass_records_its_commit_and_tree(tmp_path, monkeypatch):
    repo = tmp_path / "r"
    (repo / "bench").mkdir(parents=True)
    monkeypatch.setattr(kf, "__file__", str(repo / "bench" / "kernel_fair.py"))
    assert kf.git("rev-parse", "HEAD") is None
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    assert kf.git("status", "--porcelain") == ""
    (repo / "x").write_text("1")
    assert kf.git("status", "--porcelain") == "?? x"
    src = (ROOT / "bench" / "kernel_fair.py").read_text()
    assert '"sha": git("rev-parse", "HEAD")' in src
    assert '"dirty": git("status", "--porcelain")' in src


def test_the_pushed_prediction_is_unchanged():
    """The text as first pushed at 3c2cb972; anything later is an addendum."""
    first, sep, added = DOC.read_text().partition("\n## Addendum, 2027-01-01")
    assert sep and "No band, arm or rule" in " ".join(added.split())
    assert hashlib.sha256(first.encode()).hexdigest() == (
        "8c254a427f1af452f978ef457d8c7acc9ab8f65bb5bd399f3e58f9e407df3019"
    )


def test_the_wrapper_refuses_an_unpinned_commit(monkeypatch):
    w = wrapper()
    monkeypatch.setattr(w, "SHA", "__SHA__")
    with pytest.raises(SystemExit):
        w.main()


def test_the_wrapper_kills_a_command_and_its_children_at_the_cap(tmp_path):
    w = wrapper()
    mark = tmp_path / "late"
    t = time.time()
    rc, _ = w.run(f"(sleep 4; touch {mark}) & wait", 1)
    assert rc == 124 and time.time() - t < 3.5
    time.sleep(4)
    assert not mark.exists()


def test_no_command_starts_after_the_sessions_end(monkeypatch):
    w = wrapper()
    monkeypatch.setattr(w, "T0", time.time() - w.SESSION_S - 1)
    assert w.run("echo x", 60)[0] == 124
    assert w.SESSION_S == 25 * 60
