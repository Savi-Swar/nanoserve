"""The T4 cascade-kernel session (docs/cascade_kernel_t4.md): its scorer
(bench/cascade_kernel_summary.py), the two repro_t4 parts it reads, the
Kaggle wrapper, the micro benchmark's candidate path on CPU with the GPU
pieces faked, and the doc's figures against the files they come from."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import types

import pytest
import torch

from bench import cascade_kernel_compile as cc
from bench import cascade_kernel_summary as s
from bench import fused_attn_bench as fab
from server.kernels import cascade_attention as ca
from server.kernels import fused_rope_attention as fra
from server.kernels.paged_attention_triton import HAS_TRITON

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "cascade_kernel_t4.md"
PIN = "ab" * 20
SERVED_MS = {(0, 80): 2.0, (0, 396): 6.3, (320, 396): 5.4}
OTHERS = ("unfused_s1", "fused_gqa_s1", "attn_only_s1")
PICKED = "cb_M16_L32_p5_w8"


def _t(mean, spread=0.05):
    return {"mean": mean, "min": mean - spread, "max": mean + spread, "runs": [mean]}


def _check(**over):
    return {
        "shared": 0,
        "max_abs_vs_per_head": 0.001,
        "max_abs_vs_torch_ref": 0.0015,
        "per_head_max_abs_vs_torch_ref": 0.001,
        "pools_bitexact": True,
        **over,
    }


def micro_doc(variants, saves, repeats=7, errors=()):
    """A bench.fused_attn_bench micro file: every variant `saves[kind]`
    (default 0.2) ms under the served kernel in the shared cell and 0.3 over
    it elsewhere; the kinds in `errors` recorded and not timed."""
    rows = []
    for (shared, ctx), served in SERVED_MS.items():
        ms = {"fused_s1": _t(served)} | {k: _t(served + 1.0) for k in OTHERS}
        errs, checks = {}, {}
        for kind in variants:
            if kind in errors:
                errs[f"{kind}_s1"] = "OutOfResources: out of resource: shared memory"
                continue
            off = -saves.get(kind, 0.2) if shared else 0.3
            ms[f"{kind}_s1"] = _t(served + off)
            checks[f"{kind}_s1"] = _check(shared=shared)
        row = {"ctx": ctx, "B": 32, "shared": shared, "ms_per_step": ms}
        row["candidate_errors"], row["candidate_check"] = errs, checks
        rows.append(row)
    return {"args": {"variants": list(variants), "repeats": repeats}, "rows": rows}


def session(saves=None, confirm_saves=1.1, errors=()):
    saves = {PICKED: 1.3} if saves is None else saves
    sweep = micro_doc(s.CANDIDATES, saves, errors=errors)
    picked = s.pick(sweep)
    setup = {
        "sha": PIN,
        "dirty": "",
        "rc_checkout": 0,
        "rc_sync": 0,
        "nvidia_smi": "Tesla T4, 15360 MiB",
    }
    d = {"setup.result": setup, "cascade_sweep": sweep}
    for n in ("cuda", "cascade_sweep", "cascade_confirm"):
        d[f"{n}.result"] = {"rc": 0}
    d["cascade_confirm"] = (
        micro_doc([picked], {picked: confirm_saves}, repeats=s.CONFIRM_REPEATS)
        if picked
        else None
    )
    return d


def _row(doc, shared, ctx):
    return s.cell(doc, shared, ctx)


# ------------------------------------------------------------------ the pick


def test_the_pick_is_the_lowest_checked_mean_in_the_shared_cell():
    sweep = micro_doc(s.CANDIDATES, {PICKED: 1.3, "gb_L64_w8": 1.2})
    assert s.pick(sweep) == PICKED
    # faster, but its check fails in the shared cell: passed over
    bad = copy.deepcopy(sweep)
    row = _row(bad, *s.SCORED)
    row["ms_per_step"]["cs_M16_L32_p2_w4_s1"] = _t(1.0)
    row["candidate_check"]["cs_M16_L32_p2_w4_s1"]["pools_bitexact"] = False
    assert s.pick(bad) == PICKED
    # faster in an unshared cell only: the pick reads the shared cell
    other = copy.deepcopy(sweep)
    _row(other, 0, 80)["ms_per_step"]["gb_L32_w4_s1"] = _t(0.5)
    assert s.pick(other) == PICKED
    # a tie goes to the earlier name
    tie = micro_doc(s.CANDIDATES, {"gb_L64_w8": 1.3, "cs_M16_L64_p5_w4": 1.3})
    assert s.pick(tie) == "cs_M16_L64_p5_w4"
    # a candidate recorded with an error is not a pick
    err = micro_doc(s.CANDIDATES, {PICKED: 1.3, "gb_L64_w8": 1.2}, errors=[PICKED])
    assert s.pick(err) == "gb_L64_w8"
    # a name outside the list is never picked, however fast
    extra = copy.deepcopy(sweep)
    row = _row(extra, *s.SCORED)
    row["ms_per_step"]["cb_M4_L32_p5_w4_s1"] = _t(0.1)
    row["candidate_check"]["cb_M4_L32_p5_w4_s1"] = _check()
    assert s.pick(extra) == PICKED
    assert s.pick(micro_doc(s.CANDIDATES, {}, errors=s.CANDIDATES)) is None
    assert s.pick(None) is None and s.pick({}) is None


def test_the_pick_goes_by_the_mean_not_the_fastest_run():
    sweep = micro_doc(s.CANDIDATES, {PICKED: 1.3, "gb_L64_w8": 1.2})
    row = _row(sweep, *s.SCORED)
    served = SERVED_MS[s.SCORED]
    # a lower mean, a slower fastest run: the mean wins
    row["ms_per_step"]["gb_L64_w8_s1"] = {
        "mean": served - 1.4, "min": served - 1.45, "max": served - 1.35,
        "runs": [served - 1.4],
    }  # fmt: skip
    row["ms_per_step"][f"{PICKED}_s1"] = {
        "mean": served - 1.3, "min": served - 2.0, "max": served - 1.0,
        "runs": [served - 1.3],
    }  # fmt: skip
    assert s.pick(sweep) == "gb_L64_w8"


def _check_case():
    c = fab.make_case(
        4, 12, 2, 64, [40, 45, 50, 55], "cpu", torch.float16, 3, shared=32
    )
    c["shared_n"] = fab.shared_tokens(c)
    return c


def _mirrors(monkeypatch, out_delta=0.0, k_delta=0.0, v_delta=0.0, head_delta=0.0):
    """The per-head kernel and the cascade pair as their torch mirrors, the
    cascade's output and pool writes or the per-head output moved by the
    given amounts: a wrong candidate the check must refuse."""

    def fused(c, S, **cfg):
        out = fra.reference_fused_rope_kv_attention(
            c["q"], c["k"], c["v"], c["cos"], c["sin"], c["k_pool"], c["v_pool"],
            c["tables"], c["lens"], c["slots"], fab.BS,
        )  # fmt: skip
        out[0, 0, 0] += head_delta
        return out

    def cascade(c, **cfg):
        out = ca.reference_cascade_attention(
            c["q"], c["k"], c["v"], c["cos"], c["sin"], c["k_pool"], c["v_pool"],
            c["tables"], c["lens"], c["slots"], c["shared_n"], fab.BS,
            prefix_splits=cfg["prefix_splits"], prefix_l=cfg["prefix_l"],
        )  # fmt: skip
        slot = int(c["slots"][1])  # the pools are [slots, H_kv, D]
        c["k_pool"][slot, 0, 0] += k_delta
        c["v_pool"][slot, 1, 3] += v_delta
        out[1, 5, 7] += out_delta
        return out

    monkeypatch.setattr(fab, "fused", fused)
    monkeypatch.setattr(fab, "cascade", cascade)


def _run_check(monkeypatch, **deltas):
    _mirrors(monkeypatch, **deltas)
    c = _check_case()
    ref, _ = fab.reference(fab._clone(c))
    got = fab.candidate_check(c, "cs_M16_L32_p2_w4", ref)
    row = {"candidate_check": {"cs_M16_L32_p2_w4_s1": got}}
    return got, s.checked(row, "cs_M16_L32_p2_w4")


def test_the_check_passes_the_mirror_and_leaves_the_case_alone(monkeypatch):
    c = _check_case()
    before = {k: v.clone() for k, v in c.items()}
    _mirrors(monkeypatch)
    ref, _ = fab.reference(fab._clone(c))
    got = fab.candidate_check(c, "cs_M16_L32_p2_w4", ref)
    assert got["shared"] == 32 and got["pools_bitexact"] is True
    assert got["max_abs_vs_per_head"] <= s.TOL
    assert got["max_abs_vs_torch_ref"] <= s.TOL
    assert got["per_head_max_abs_vs_torch_ref"] <= s.TOL
    assert s.checked(
        {"candidate_check": {"cs_M16_L32_p2_w4_s1": got}}, "cs_M16_L32_p2_w4"
    )
    # it worked on copies
    assert all(torch.equal(before[k], c[k]) for k in before)


def test_the_check_refuses_a_wrong_output(monkeypatch):
    got, ok = _run_check(monkeypatch, out_delta=0.01)
    assert not ok
    # measured against the per-head kernel, not against itself
    assert got["max_abs_vs_per_head"] > s.TOL
    assert got["max_abs_vs_torch_ref"] > s.TOL
    # the per-head kernel's own error is its own
    assert got["per_head_max_abs_vs_torch_ref"] <= s.TOL
    assert got["pools_bitexact"] is True


@pytest.mark.parametrize("pool", ["k_delta", "v_delta"])
def test_the_check_refuses_a_different_pool_write(monkeypatch, pool):
    got, ok = _run_check(monkeypatch, **{pool: 0.5})
    assert not ok and got["pools_bitexact"] is False
    assert got["max_abs_vs_per_head"] <= s.TOL


def test_the_check_compares_the_per_head_kernel_with_the_reference(monkeypatch):
    got, ok = _run_check(monkeypatch, head_delta=0.01)
    assert got["per_head_max_abs_vs_torch_ref"] > s.TOL
    assert got["max_abs_vs_torch_ref"] <= s.TOL
    # a wrong per-head output makes the two kernels disagree
    assert got["max_abs_vs_per_head"] > s.TOL and not ok


@pytest.mark.parametrize(
    "key,value",
    [
        ("max_abs_vs_per_head", 0.0041),
        ("max_abs_vs_torch_ref", 0.0041),
        ("max_abs_vs_torch_ref", None),
        ("max_abs_vs_per_head", float("nan")),
        ("max_abs_vs_per_head", True),
        ("max_abs_vs_torch_ref", -0.001),
        ("pools_bitexact", False),
        ("pools_bitexact", 1),
    ],
)
def test_a_failing_check_is_not_checked(key, value):
    row = {"candidate_check": {"x_s1": _check()}}
    assert s.checked(row, "x")
    row["candidate_check"]["x_s1"][key] = value
    assert not s.checked(row, "x")


def test_checked_needs_the_record_and_both_differences():
    assert not s.checked(None, "x") and not s.checked({}, "x")
    for gone in ("max_abs_vs_per_head", "max_abs_vs_torch_ref", "pools_bitexact"):
        c = _check()
        del c[gone]
        assert not s.checked({"candidate_check": {"x_s1": c}}, "x")
    assert s.checked(
        {"candidate_check": {"x_s1": _check(max_abs_vs_per_head=s.TOL)}}, "x"
    )
    assert s.checked({"candidate_check": {"x_s1": _check(max_abs_vs_per_head=0)}}, "x")


@pytest.mark.parametrize(
    "t",
    [
        None,
        3.0,
        {"mean": 1.0, "min": 0.9},
        {"mean": True, "min": 0.9, "max": 1.1},
        {"mean": float("nan"), "min": 0.9, "max": 1.1},
        {"mean": 1.0, "min": 0.0, "max": 1.1},
        {"mean": 1.0, "min": 0.9, "max": float("inf")},
        {"mean": "1.0", "min": 0.9, "max": 1.1},
    ],
)
def test_timed_takes_three_finite_positive_numbers(t):
    assert s.timed({"ms_per_step": {"x_s1": t}}, "x") is None


def test_timed_reads_the_served_kernel_by_its_own_name():
    row = {"ms_per_step": {"fused_s1": _t(2.0), "x_s1": _t(1.0)}}
    assert s.timed(row, s.SERVED) == {"mean": 2.0, "min": 1.95, "max": 2.05}
    assert s.timed(row, "x")["mean"] == 1.0
    assert s.timed(row, "fused") == s.timed(row, s.SERVED)  # fused_s1 either way
    assert s.timed(row, "y") is None and s.timed(None, "x") is None


# ----------------------------------------------------------------- the score


def test_a_go():
    r = s.score(session(), PIN)
    assert r["verdict"] == "go" and r["narrow"] is True
    assert r["pick"] == PICKED and r["pick_family"] == "cb"
    assert r["items"] == {"1": True, "2": True, "3": True, "4": True, "5": True}
    assert r["items_held"] == 5
    assert r["saving"]["saves_ms"] == pytest.approx(1.1)
    assert r["saving"]["apart"] is True
    # the confirm part is what is scored, not the sweep's 1.3
    assert r["pick_in_sweep"]["saves_ms"] == pytest.approx(1.3)
    assert r["cost_unshared_ctx80"]["saves_ms"] == pytest.approx(-0.3)
    assert r["cost_unshared_ctx396"]["saves_ms"] == pytest.approx(-0.3)
    assert r["needed_ms"] == 0.94 and r["narrow_ms"] == 1.20
    assert r["sha"] == r["pinned"] == PIN
    assert [c["kind"] for c in r["candidates"]] == list(s.CANDIDATES)
    # the kernels timed next to the candidates, under the benchmark's names
    assert r["others"]["confirm"]["shared320_ctx396"] == {
        "fused_s1": 5.4,
        "unfused": 6.4,
        "fused_gqa": 6.4,
        "attn_only": 6.4,
    }
    assert r["others"]["sweep"]["shared0_ctx80"]["fused_s1"] == 2.0


@pytest.mark.parametrize(
    "confirm_saves,verdict,narrow,item3",
    [
        (1.25, "go", False, True),
        (1.2001, "go", False, True),
        (1.1999, "go", True, True),
        (0.9401, "go", True, True),
        (0.9399, "no_go", False, True),
        (0.4001, "no_go", False, True),
        (0.3999, "no_go", False, False),
        (1.9999, "go", False, True),
        (2.0001, "go", False, False),
        (-0.5, "no_go", False, False),
    ],
)
def test_the_go_line_the_narrow_line_and_item_3s_band(
    confirm_saves, verdict, narrow, item3
):
    r = s.score(session(confirm_saves=confirm_saves), PIN)
    assert (r["verdict"], r["narrow"], r["items"]["3"]) == (verdict, narrow, item3)
    assert r["items"]["1"] is True


def test_overlapping_ranges_are_a_no_go_whatever_the_means():
    d = session(confirm_saves=1.1)
    row = _row(d["cascade_confirm"], *s.SCORED)
    row["ms_per_step"][f"{PICKED}_s1"]["max"] = row["ms_per_step"]["fused_s1"]["min"]
    r = s.score(d, PIN)
    assert r["verdict"] == "no_go" and r["items"]["3"] is False
    assert r["saving"]["apart"] is False and r["items"]["1"] is True


def test_a_pick_that_fails_its_check_in_the_confirm_part_is_a_no_go():
    for cell in s.CELLS:
        d = session()
        _row(d["cascade_confirm"], *cell)["candidate_check"][f"{PICKED}_s1"][
            "max_abs_vs_torch_ref"
        ] = 0.01
        r = s.score(d, PIN)
        assert r["verdict"] == "no_go" and r["items"]["2"] is False, cell
        assert r["items"]["1"] is True and r["items"]["3"] is True


def test_item_4_is_the_picks_family():
    for kind, held in (("cs_M16_L32_p5_w4", True), ("cb_M8_L32_p2_w4", True),
                       ("gb_L64_w8", False)):  # fmt: skip
        r = s.score(session(saves={kind: 1.3}), PIN)
        assert r["pick"] == kind and r["items"]["4"] is held
        assert r["verdict"] == "go"  # the kind is a prediction, not the go rule


@pytest.mark.parametrize(
    "cost,held",
    [
        (0.3, True),
        (0.0501, True),
        (0.8999, True),
        (0.0499, False),
        (0.9001, False),
        (-0.2, False),
    ],
)
def test_item_5_is_the_cost_at_80_tokens_with_nothing_shared(cost, held):
    d = session()
    _row(d["cascade_confirm"], 0, 80)["ms_per_step"][f"{PICKED}_s1"] = _t(2.0 + cost)
    r = s.score(d, PIN)
    assert r["items"]["5"] is held and r["verdict"] == "go"
    assert r["cost_unshared_ctx80"]["saves_ms"] == pytest.approx(-cost)


def _void(d, pinned=PIN):
    r = s.score(d, pinned)
    assert r["verdict"] == "void" and r["items"]["1"] is False and not r["narrow"]
    return r


def test_void_on_the_commit_the_tree_the_card_or_a_part():
    _void(session(), "cd" * 20)
    _void(session(), None)
    for key, value in (("dirty", " M x.py"), ("rc_checkout", 1), ("rc_sync", 1),
                       ("nvidia_smi", "NVIDIA L4, 23034 MiB"), ("sha", PIN[:12])):  # fmt: skip
        d = session()
        d["setup.result"][key] = value
        _void(d, d["setup.result"]["sha"])
    for part in ("cuda", "cascade_sweep", "cascade_confirm"):
        d = session()
        d[f"{part}.result"] = {"rc": 1}
        _void(d)
        d[f"{part}.result"] = None
        _void(d)
    assert s.score({}, PIN)["verdict"] == "void"


def test_void_when_the_sweep_is_not_the_frozen_sweep():
    d = session()
    d["cascade_sweep"]["args"]["variants"] = list(s.CANDIDATES[:-1])
    _void(d)
    d = session()
    d["cascade_sweep"]["args"]["variants"] = list(s.CANDIDATES[::-1])
    _void(d)
    # a cell missing
    d = session()
    d["cascade_sweep"]["rows"] = d["cascade_sweep"]["rows"][1:]
    _void(d)
    # the served kernel untimed in a cell
    d = session()
    del _row(d["cascade_sweep"], 0, 396)["ms_per_step"]["fused_s1"]
    _void(d)
    # a candidate with neither a time nor an error in one cell
    d = session()
    del _row(d["cascade_sweep"], 0, 80)["ms_per_step"]["gb_L32_w4_s1"]
    _void(d)
    # and with both
    d = session()
    _row(d["cascade_sweep"], 0, 80)["candidate_errors"]["gb_L32_w4_s1"] = "boom"
    _void(d)


def test_a_candidate_the_card_refused_does_not_void_the_session():
    d = session(errors=["cs_M64_L32_p10_w4", "gb_L128_w8"])
    r = s.score(d, PIN)
    assert r["verdict"] == "go" and r["items"]["1"] is True
    by = {c["kind"]: c for c in r["candidates"]}
    assert "shared memory" in by["gb_L128_w8"]["shared320_ctx396"]["error"]
    assert by[PICKED]["shared320_ctx396"] == {
        "ms": pytest.approx(4.1), "saves_ms": pytest.approx(1.3), "check": True,
    }  # fmt: skip
    assert by["gb_L32_w4"]["shared0_ctx80"]["saves_ms"] == pytest.approx(-0.3)


def test_void_when_no_candidate_could_be_picked():
    d = session(errors=s.CANDIDATES)
    assert d["cascade_confirm"] is None
    r = _void(d)
    assert r["pick"] is None and r["saving"] is None and r["pick_in_sweep"] is None


def test_void_when_the_confirm_part_is_not_the_picks():
    d = session()
    d["cascade_confirm"] = micro_doc(["gb_L64_w8"], {"gb_L64_w8": 1.5}, repeats=15)
    _void(d)
    d = session()
    d["cascade_confirm"] = micro_doc([PICKED, "gb_L64_w8"], {PICKED: 1.1}, repeats=15)
    _void(d)
    d = session()
    d["cascade_confirm"]["args"]["repeats"] = 7
    _void(d)
    d = session()
    d["cascade_confirm"]["rows"] = d["cascade_confirm"]["rows"][:2]
    _void(d)
    d = session()
    del _row(d["cascade_confirm"], 0, 80)["ms_per_step"][f"{PICKED}_s1"]
    _void(d)
    d = session()
    _row(d["cascade_confirm"], 0, 80)["candidate_errors"]["x_s1"] = "boom"
    _void(d)
    d = session()
    d["cascade_confirm"] = None
    _void(d)


def test_cells_are_read_at_batch_32_only():
    d = session()
    for row in d["cascade_confirm"]["rows"]:
        row["B"] = 8
    _void(d)


# ------------------------------------------------------------------ the CLI


def test_pick_cli_prints_the_pick_or_fails(tmp_path, capsys):
    f = tmp_path / "cascade_sweep.json"
    f.write_text(json.dumps(micro_doc(s.CANDIDATES, {PICKED: 1.3})))
    assert s.main(["--pick", str(f)]) == 0
    assert capsys.readouterr().out == PICKED + "\n"
    f.write_text(json.dumps(micro_doc(s.CANDIDATES, {}, errors=s.CANDIDATES)))
    assert s.main(["--pick", str(f)]) == 1
    got = capsys.readouterr()
    assert got.out == "" and "no candidate" in got.err
    assert s.main(["--pick", str(tmp_path / "absent.json")]) == 1
    f.write_text("{not json")
    assert s.main(["--pick", str(f)]) == 1


def test_score_cli_reads_the_part_files(tmp_path, capsys):
    d = session()
    for name, obj in d.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(obj))
    out = tmp_path / "summary.json"
    assert s.main([str(tmp_path), "--pinned", PIN, "--out", str(out)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(out.read_text()) and printed["verdict"] == "go"
    assert s.score(s.load_dir(str(tmp_path)), PIN) == printed
    # a directory with nothing in it is void, not an exception
    empty = tmp_path / "empty"
    empty.mkdir()
    assert s.main([str(empty), "--pinned", PIN]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "void"
    for argv in ([str(tmp_path)], ["--pinned", PIN], []):
        with pytest.raises(SystemExit):
            s.main(argv)


# ---------------------------------------------------------- the frozen lists


def test_the_candidates_are_18_names_the_benchmark_parses():
    assert len(s.CANDIDATES) == len(set(s.CANDIDATES)) == 18
    fams = [c.split("_")[0] for c in s.CANDIDATES]
    assert (fams.count("cs"), fams.count("cb"), fams.count("gb")) == (7, 7, 4)
    assert fab.micro_kinds([4], s.CANDIDATES)[2:-2] == s.CANDIDATES
    for kind in s.CANDIDATES:
        if kind.startswith("gb"):
            cfg = fab.parse_groupb(kind)
            # 8 rows for a group of 6: elements a thread, as the doc counts them
            assert 8 * cfg["block_l"] * 128 // (32 * cfg["num_warps"]) in (256, 512)
            continue
        cfg = fab.parse_cascade(kind)
        # 320 shared tokens split into whole, equal stretches of K/V tiles
        per = 320 // cfg["prefix_splits"]
        assert per * cfg["prefix_splits"] == 320 and per % cfg["prefix_l"] == 0, kind
        # batch 32, 6 heads a KV head: 192 queries, so no tile is padded
        assert 192 % cfg["mq"] == 0, kind
        if cfg["mode"] == "dot":
            assert cfg["mq"] in (16, 32, 64)
            assert ca.dot_tile_bytes(cfg["mq"], cfg["prefix_l"], 128) <= 65_536, kind
        else:
            assert cfg["mode"] == "bcast"
    assert any(fab.parse_cascade(c)["mq"] == 8 for c in s.CANDIDATES if c[:2] == "cb")
    assert s.CELLS == ((0, 80), (0, 396), (320, 396)) and s.SCORED == (320, 396)
    assert (s.B, s.SERVED, s.TOL, s.CONFIRM_REPEATS) == (32, "fused_s1", 4e-3, 15)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _repro_shells(tmp_path, parts):
    code = f"""
import importlib.util, json, sys
s = importlib.util.spec_from_file_location('r', {str(ROOT / "scripts" / "repro_t4.py")!r})
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
shells = []
m.shutil.which = lambda name: "/usr/bin/" + name
m.sh = lambda cmd, *a, **k: shells.append([cmd, a[0] if a else None]) or 0
m.compare = lambda *a: 0
m.cleanup = lambda: None
assert m.main() == 0
print(json.dumps({{"shells": shells, "sweep": m.CASCADE_SWEEP, "out": m.OUT}}))
"""
    env = {
        "NANOSERVE_PARTS": parts,
        "NANOSERVE_OUT": str(tmp_path / "out"),
        "PATH": "/usr/bin:/bin",
    }
    got = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert got.returncode == 0, got.stderr
    return json.loads(got.stdout.strip().splitlines()[-1])


def test_repro_runs_the_two_parts(tmp_path):
    res = _repro_shells(tmp_path, "cascade_sweep,cascade_confirm")
    assert tuple(res["sweep"].split()) == s.CANDIDATES
    out = res["out"]
    cmds = [(c, cap) for c, cap in res["shells"] if "tee " in c]
    assert len(cmds) == 2
    (sweep, cap_s), (confirm, cap_c) = cmds
    assert (cap_s, cap_c) == (2400, 1200)
    cells = "--shape 1.5b --ctx 80 396 --shared 320 0 --batches 32"
    assert sweep.startswith(
        f".venv/bin/python -m bench.fused_attn_bench micro {cells} "
        f"--variants {res['sweep']} --out {out}/cascade_sweep.json 2>&1 | tee "
    )
    assert "--repeats" not in sweep and "--splits" not in sweep
    assert confirm.startswith(
        "{ PICK=$(.venv/bin/python -m bench.cascade_kernel_summary "
        f'--pick {out}/cascade_sweep.json) && echo "pick: $PICK" && '
        f".venv/bin/python -m bench.fused_attn_bench micro {cells} "
        f'--variants "$PICK" --repeats 15 --out {out}/cascade_confirm.json; }} 2>&1 | tee '
    )
    for cmd, name in ((sweep, "cascade_sweep"), (confirm, "cascade_confirm")):
        assert cmd.endswith(f"tee {out}/{name}.log; exit ${{PIPESTATUS[0]}}")
        res_file = json.loads((tmp_path / "out" / f"{name}.result.json").read_text())
        assert res_file["rc"] == 0 and res_file["env"] == {}
    # the benchmark's defaults are what the doc says the sweep runs
    # (read from the source: how an int constant sits in compiled code
    # differs between Python versions, and CI's is not this Mac's)
    src = (ROOT / "bench" / "fused_attn_bench.py").read_text()
    assert 'p.add_argument("--repeats", type=int, default=7)' in src
    assert 'p.add_argument("--replays", type=int, default=20)' in src


def test_neither_part_is_in_the_default_parts():
    m = _load("repro_t4")
    assert "cascade_sweep" not in m.PARTS and "cascade_confirm" not in m.PARTS


@pytest.mark.parametrize(
    "pick_rc,micro_rc,want_rc", [(0, 0, 0), (1, 0, 1), (0, 3, 3), (0, 124, 124)]
)
def test_the_confirm_command_fails_when_the_pick_or_the_timing_does(
    tmp_path, pick_rc, micro_rc, want_rc
):
    """The command as bash runs it, with a stand-in for .venv/bin/python:
    the part's exit code is the pick's when there is no pick (and nothing
    is timed), else the benchmark's; the pick reaches --variants."""
    res = _repro_shells(tmp_path, "cascade_confirm")
    (cmd,) = [c for c, _ in res["shells"] if "tee " in c]
    work = tmp_path / "work"
    (work / ".venv" / "bin").mkdir(parents=True)
    fake = work / ".venv" / "bin" / "python"
    fake.write_text(
        "#!/bin/bash\n"
        'if [ "$2" = bench.cascade_kernel_summary ]; then\n'
        f"  [ {pick_rc} = 0 ] && echo {PICKED}\n"
        f"  exit {pick_rc}\n"
        "fi\n"
        'echo "ARGS $*" >> calls.txt\n'
        f"exit {micro_rc}\n"
    )
    fake.chmod(0o755)
    got = subprocess.run(
        ["/bin/bash", "-c", cmd], cwd=work, capture_output=True, text=True
    )
    assert got.returncode == want_rc, (got.stdout, got.stderr)
    calls = work / "calls.txt"
    if pick_rc:
        assert not calls.exists()
        return
    assert f"pick: {PICKED}" in got.stdout
    assert f"--variants {PICKED} --repeats 15" in calls.read_text()
    assert f"pick: {PICKED}" in (tmp_path / "out" / "cascade_confirm.log").read_text()


def test_the_wrapper_runs_the_four_parts_with_the_kernel_tests():
    w = _load("kaggle_cascade_kernel_t4")
    assert w.PARTS == "setup,cuda,cascade_sweep,cascade_confirm"
    assert w.ENV == {
        "NANOSERVE_PARTS": w.PARTS,
        "NANOSERVE_OUT": "/kaggle/working/out",
        "NANOSERVE_REPO": "/tmp/nanoserve-repro",
        "NANOSERVE_CUDA_TESTS": "tests/test_cascade_kernel.py -k 'not "
        "matches_the_reference and not low_precision and not prefix_modes'",
    }
    assert w.SESSION_S == 4500 and w.CLONE_S == 300
    env = w.run_env("ab" * 20)
    assert env["NANOSERVE_SHA"] == "ab" * 20 and env["NANOSERVE_PARTS"] == w.PARTS
    assert "NANOSERVE_STEPPROF_FLAGS" not in env
    # the selection leaves four tests, none of them on the fp16-dot mode
    # (no cl_ candidate is timed, so its compile must not be able to void
    # the session)
    src = (ROOT / "tests" / "test_cascade_kernel.py").read_text()
    names = re.findall(r"^def (test_\w+)", src, re.M)
    out = ("matches_the_reference", "low_precision", "prefix_modes")
    left = [n for n in names if not any(o in n for o in out)]
    assert len(names) == 8 and len(left) == 4
    assert not any(c.startswith("cl_") for c in s.CANDIDATES)
    for n in left:
        body = src.split(f"def {n}(")[1].split("\ndef ")[0]
        assert '"low"' not in body and "ca.MODES" not in body, n
    assert all(n.startswith("test_kernel_") for n in names)


def test_the_wrapper_shares_the_prefix_wrappers_stop_code():
    """Everything from remove_venv down is the prefix profile wrapper's
    text, which tests/test_prefix_ceiling_t4.py covers: the stop, the tree
    kill, the capped clone, the environment, main."""

    def tail(name):
        text = (ROOT / "scripts" / f"{name}.py").read_text()
        return text[text.index("def remove_venv() -> None:") :]

    assert tail("kaggle_cascade_kernel_t4") == tail("kaggle_prefix_ceiling_t4")
    assert len(tail("kaggle_cascade_kernel_t4")) > 4000


def test_the_wrapper_refuses_a_placeholder_sha(monkeypatch):
    w = _load("kaggle_cascade_kernel_t4")
    assert w.SHA == os.environ.get("NANOSERVE_SHA", "__SHA__")
    monkeypatch.setattr(w, "SHA", "__SHA__")
    with pytest.raises(SystemExit, match="full 40-hex commit"):
        w.main()


# ------------------------------------------- the benchmark's candidate path


class _Graph:
    def __init__(self, clock, ms):
        self.clock, self.ms = clock, ms

    def replay(self):
        self.clock[0] += self.ms


class _Event:
    clock = None

    def __init__(self, *a):
        self.at = 0.0

    def record(self):
        self.at = self.clock[0]

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return other.at - self.at


def _fake_gpu(monkeypatch, fail=()):
    """bench.fused_attn_bench micro on CPU: the kernels are their torch
    mirrors, a captured graph is a counter that advances a clock by a time
    set from the order of capture, and the events read that clock."""
    clock, captured, ran = [0.0], [], []
    _Event.clock = clock
    monkeypatch.setattr(fab, "LAYERS", 2)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    real_case = fab.make_case

    def case(B, h, hkv, d, lens, device="cpu", dtype=torch.float32, seed=0, **k):
        return real_case(B, h, hkv, d, lens, "cpu", torch.float16, seed, **k)

    monkeypatch.setattr(fab, "make_case", case)

    def fused(c, S, **cfg):
        ran.append(("fused", S, cfg))
        return fra.reference_fused_rope_kv_attention(
            c["q"], c["k"], c["v"], c["cos"], c["sin"], c["k_pool"], c["v_pool"],
            c["tables"], c["lens"], c["slots"], fab.BS,
        )  # fmt: skip

    def cascade(c, **cfg):
        ran.append(("cascade", int(c["shared_n"][0]), cfg))
        if cfg["mq"] in fail:
            raise RuntimeError("out of resource: shared memory, Required: 73728")
        return ca.reference_cascade_attention(
            c["q"], c["k"], c["v"], c["cos"], c["sin"], c["k_pool"], c["v_pool"],
            c["tables"], c["lens"], c["slots"], c["shared_n"], fab.BS,
            prefix_splits=cfg["prefix_splits"], prefix_l=cfg["prefix_l"],
        )  # fmt: skip

    monkeypatch.setattr(fab, "fused", fused)
    monkeypatch.setattr(fab, "cascade", cascade)
    monkeypatch.setattr(fab, "unfused_triton", lambda c, S: ran.append(("unfused", S)))
    from server.kernels import paged_attention_triton as pat

    monkeypatch.setattr(
        pat, "paged_decode_attention", lambda *a, **k: ran.append(("attn_only",))
    )

    def capture(fn, layers):
        fn(layers)  # the variant's launches, once, as a capture would run them
        captured.append(len(captured))
        return _Graph(clock, float(len(captured)))

    monkeypatch.setattr(fab, "_capture", capture)
    return ran


def _micro_args(variants, repeats=3):
    return types.SimpleNamespace(
        shape="12,2,64", shared=[0, 32], ctx=[20, 60], batches=[4], splits=[1],
        warps=[4], variants=list(variants), repeats=repeats, replays=2,
    )  # fmt: skip


def test_micro_checks_and_times_each_candidate(monkeypatch):
    ran = _fake_gpu(monkeypatch)
    variants = ["cs_M16_L16_p2_w4", "gb_L32_w8", "cb_M8_L32_p1_w4"]
    res = fab.micro(_micro_args(variants))
    cells = [(r["shared"], r["ctx"], r["B"]) for r in res["rows"]]
    assert cells == [(0, 20, 4), (0, 60, 4), (32, 60, 4)]
    names = ["unfused_s1", "fused_s1", *(f"{v}_s1" for v in variants),
             "fused_gqa_s1", "attn_only_s1"]  # fmt: skip
    for row in res["rows"]:
        assert list(row["ms_per_step"]) == names
        assert row["candidate_errors"] == {}
        assert sorted(row["candidate_check"]) == sorted(f"{v}_s1" for v in variants)
        for chk in row["candidate_check"].values():
            # the mirrors agree with the reference; the K/V they write is equal
            assert chk["pools_bitexact"] is True and chk["shared"] == row["shared"]
            assert chk["max_abs_vs_per_head"] < 1e-3
            assert chk["max_abs_vs_torch_ref"] < 1e-3
            assert chk["per_head_max_abs_vs_torch_ref"] == 0.0
        # the captured graph's time is what lands under its own name: the
        # k-th capture of the run replays k ms, whatever the rotation
        first = res["rows"].index(row) * len(names)
        for k, name in enumerate(names, start=first + 1):
            t = row["ms_per_step"][name]
            assert t["mean"] == t["min"] == t["max"] == float(k), name
            assert len(t["runs"]) == 3
        assert s.checked(row, variants[0]) and s.timed(row, variants[0])
    # each cascade launch got the cell's shared length and its own shape
    shapes = {(n, c["mq"], c["mode"]) for kind, n, c in
              (r for r in ran if r[0] == "cascade")}  # fmt: skip
    assert shapes == {
        (0, 16, "dot"),
        (32, 16, "dot"),
        (0, 8, "bcast"),
        (32, 8, "bcast"),
    }
    gb = [r[2] for r in ran if r[0] == "fused" and r[2].get("bcast")]
    assert gb and all(
        c == {"grouped": True, "bcast": True, "block_l": 32, "num_warps": 8} for c in gb
    )
    # the scorer reads this file's shape: a pick comes out of it
    doc = {"args": {"variants": variants}, "rows": res["rows"]}
    monkeypatch.setattr(s, "CANDIDATES", tuple(variants))
    monkeypatch.setattr(s, "B", 4)
    monkeypatch.setattr(s, "SCORED", (32, 60))
    assert s.pick(doc) == "cs_M16_L16_p2_w4"  # the first candidate captured


def test_micro_records_a_candidate_that_cannot_compile_and_goes_on(monkeypatch):
    _fake_gpu(monkeypatch, fail=(16,))
    variants = ["cs_M16_L16_p2_w4", "cb_M8_L32_p1_w4"]
    res = fab.micro(_micro_args(variants))
    for row in res["rows"]:
        assert list(row["candidate_errors"]) == ["cs_M16_L16_p2_w4_s1"]
        assert row["candidate_errors"]["cs_M16_L16_p2_w4_s1"].startswith(
            "RuntimeError: out of resource: shared memory"
        )
        assert "cs_M16_L16_p2_w4_s1" not in row["ms_per_step"]
        assert "cs_M16_L16_p2_w4_s1" not in row["candidate_check"]
        assert "cb_M8_L32_p1_w4_s1" in row["ms_per_step"]
        assert row["best"] in row["ms_per_step"]


def test_micro_without_candidates_writes_the_rows_it_always_wrote(monkeypatch):
    _fake_gpu(monkeypatch)
    res = fab.micro(_micro_args([]))
    for row in res["rows"]:
        assert "candidate_errors" not in row and "candidate_check" not in row
        assert list(row["ms_per_step"]) == [
            "unfused_s1", "fused_s1", "fused_gqa_s1", "attn_only_s1",
        ]  # fmt: skip


def test_candidates_are_timed_at_split_1_only(monkeypatch):
    _fake_gpu(monkeypatch)
    a = _micro_args(["gb_L32_w8"])
    a.splits = [1, 2]
    res = fab.micro(a)
    names = list(res["rows"][0]["ms_per_step"])
    assert "gb_L32_w8_s1" in names and "gb_L32_w8_s2" not in names
    assert "fused_s2" in names


def test_micro_hands_over_the_rows_after_each_cell(monkeypatch):
    _fake_gpu(monkeypatch)
    seen = []
    res = fab.micro(
        _micro_args(["gb_L32_w8"]),
        on_row=lambda rows: seen.append([(r["shared"], r["ctx"]) for r in rows]),
    )
    assert seen == [[(0, 20)], [(0, 20), (0, 60)], [(0, 20), (0, 60), (32, 60)]]
    assert len(res["rows"]) == 3


def test_main_writes_each_finished_cell_and_marks_the_file_partial(
    monkeypatch, tmp_path
):
    """A run that dies in a later cell (a cap, a stop, a fault that is not
    one candidate's) leaves the cells before it on disk, marked partial; a
    finished run's file carries no mark."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "Tesla T4")
    out = tmp_path / "sweep.json"
    argv = ["micro", "--variants", "gb_L32_w8", "--out", str(out)]

    def dies(a, on_row=None):
        on_row([{"ctx": 396, "B": 32, "shared": 320}])
        mid = json.loads(out.read_text())
        assert mid["partial"] is True and len(mid["rows"]) == 1
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(fab, "micro", dies)
    with pytest.raises(RuntimeError):
        fab.main(argv)
    left = json.loads(out.read_text())
    assert left["partial"] is True and left["rows"][0]["shared"] == 320
    assert (
        left["args"]["variants"] == ["gb_L32_w8"] and left["env"]["gpu"] == "Tesla T4"
    )
    # the scorer does not take a file with a cell missing
    assert not s.sweep_complete(left)

    def finishes(a, on_row=None):
        on_row([{"ctx": 396}])
        return {"rows": [{"ctx": 396}, {"ctx": 80}]}

    monkeypatch.setattr(fab, "micro", finishes)
    assert fab.main(argv) == 0
    done = json.loads(out.read_text())
    assert "partial" not in done and len(done["rows"]) == 2


def test_the_other_modes_still_write_once(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "Tesla T4")
    monkeypatch.setattr(fab, "correct", lambda a: {"cases": [], "all_pass": False})
    out = tmp_path / "c.json"
    assert fab.main(["correct", "--out", str(out)]) == 1
    got = json.loads(out.read_text())
    assert got["all_pass"] is False and "partial" not in got


# ------------------------------------------------------------------ the doc

S2 = ROOT / "results" / "prefix_ceiling_t4" / "s2"


def _doc() -> str:
    return " ".join(DOC.read_text().split())


def _s2(kind, shared, ctx):
    sweep = json.loads((S2 / "session" / "attn_sweep.json").read_text())
    (row,) = [
        r for r in sweep["rows"] if (r["shared"], r["ctx"], r["B"]) == (shared, ctx, 32)
    ]
    return row["ms_per_step"][kind]["mean"]


def test_the_docs_evidence_is_the_prefix_profiles_session_2():
    doc = _doc()
    summary = json.loads((S2 / "summary.json").read_text())
    assert summary["verdict"] == "go"
    assert "was a go on 2026-12-25" in doc
    ph80, phs = _s2("fused_s1", 0, 80), _s2("fused_s1", 320, 396)
    assert f"{summary['kernel_ceiling']['ms']:.2f}" == f"{phs - ph80:.2f}" == "3.35"
    assert (
        f"took {ph80:.2f} ms at 80 tokens and {phs:.2f} ms at 396 with 320 shared"
        in doc
    )
    assert "spends 3.35 ms of a step on the 320 tokens every row shares" in doc
    # the multiply-adds of 316 more tokens: rows x heads x keys x width x 2 x layers
    n = 32 * 12 * (396 - 80) * 128 * 2 * 28
    assert f"{n / 1e6:.1f} million multiply-adds" in doc and "316 more tokens" in doc
    ph_rate = n / (phs - ph80) * 1e3
    assert f"or {ph_rate / 1e9:.0f} billion a second" in doc
    gq80, gqs = _s2("fused_gqa_s1", 0, 80), _s2("fused_gqa_s1", 320, 396)
    assert f"It took {gq80:.2f} ms and {gqs:.2f} ms" in doc
    # the grouped kernel pads each group of 6 heads to 16 rows of a dot
    n16 = 32 * 2 * 16 * (396 - 80) * 128 * 2 * 28
    gq_rate = n16 / (gqs - gq80) * 1e3
    assert f"that is {gq_rate / 1e9:.0f} billion multiply-adds a second" in doc
    assert f"{gq_rate / ph_rate:.1f} times the per-head kernel's rate" in doc
    assert "16 query rows, 6 of them real" in doc and "10 of every 16 rows" in doc
    s2 = _s2("fused_s2", 0, 80)
    assert f"took {s2:.2f} ms at 80 tokens against {ph80:.2f} at one" in doc
    # item 3's arithmetic: the prefix at the grouped kernel's rate
    prefix = 32 * 12 * 320 * 128 * 2 * 28
    assert f"{prefix / 1e6:.1f} million multiply-adds a step" in doc
    at_rate = prefix / gq_rate * 1e3
    assert f"that is {at_rate:.2f} ms against the 3.35 ms" in doc
    assert f"a saving near {phs - ph80 - at_rate:.2f} ms" in doc
    assert s.SAVING_BAND[0] < 1.0 < phs - ph80 - at_rate < s.SAVING_BAND[1]
    assert "My estimate after them is 1.0 ms" in doc


COMPILED = ROOT / "results" / "cascade_kernel_t4" / "compile_sm75.json"
# quick to compile: one of each kind
QUICK = ("cs_M32_L32_p10_w4", "cb_M32_L16_p10_w8", "gb_L32_w4")


def test_the_quick_compile_set_is_one_candidate_of_each_kind():
    # checked here too, not only in the Triton-gated test that reads it
    assert set(QUICK) <= set(s.CANDIDATES)
    assert sorted(k[:2] for k in QUICK) == ["cb", "cs", "gb"]


def _need(rec, kind):
    return max(rec["shared_bytes"][kind].values())


def test_the_compile_record_covers_every_candidate_and_the_kernels_as_committed():
    rec = json.loads(COMPILED.read_text())
    assert cc.fits(rec) and rec["errors"] == {}
    assert list(rec["shared_bytes"]) == list(s.CANDIDATES)
    assert (rec["capability"], rec["limit"], rec["shape"]) == (75, 65_536, [12, 2, 128])
    assert rec["triton"] == "3.9.0"
    # made from the kernel files as they are in this commit
    assert rec["sources"] == cc.source_hashes()
    for kind in s.CANDIDATES:
        per = rec["shared_bytes"][kind]
        assert set(per) == ({"grouped"} if kind[:2] == "gb" else {"prefix", "rows"})
        if kind[:2] == "cs":
            cfg = fab.parse_cascade(kind)
            staged = ca.dot_tile_bytes(cfg["mq"], cfg["prefix_l"], 128)
            assert staged <= per["prefix"] <= staged + 256, kind


def test_the_docs_shared_memory_figures():
    doc = _doc()
    rec = json.loads(COMPILED.read_text())
    dots = [_need(rec, k) for k in s.CANDIDATES if k[:2] == "cs"]
    rest = [_need(rec, k) for k in s.CANDIDATES if k[:2] != "cs"]
    assert (
        f"the dot candidates here need {min(dots):,} to {max(dots):,} bytes "
        f"and the others {min(rest):,} to {max(rest):,}" in doc
    )
    assert max(dots) <= rec["limit"] and f"a program {rec['limit']:,} bytes" in doc
    assert "(results/cascade_kernel_t4/compile_sm75.json)" in doc
    log = (ROOT / "results/prefix_ceiling_t4/s1/session/attn_sweep.log").read_text()
    assert "Required: 73728, Hardware limit: 65536" in log
    assert "died on a variant that needed 73,728" in doc
    assert "Triton 3.9.0 lowers it" in doc
    assert "Triton 3.9.0 lowers a dot" in " ".join(
        (ROOT / "docs" / "fused_default.md").read_text().split()
    )
    assert "No operand is staged in shared memory" in doc


def test_fits_refuses_an_error_a_missing_candidate_and_a_kernel_over_the_limit():
    rec = json.loads(COMPILED.read_text())
    assert cc.fits(rec)
    bad = copy.deepcopy(rec)
    bad["errors"] = {"gb_L32_w4": "CompilationError"}
    assert not cc.fits(bad)
    bad = copy.deepcopy(rec)
    del bad["shared_bytes"]["gb_L32_w4"]
    assert not cc.fits(bad)
    bad = copy.deepcopy(rec)
    bad["shared_bytes"]["cs_M64_L32_p10_w4"]["prefix"] = 65_537
    assert not cc.fits(bad)
    edge = copy.deepcopy(rec)
    edge["shared_bytes"]["cs_M64_L32_p10_w4"]["prefix"] = 65_536
    assert cc.fits(edge)
    assert not cc.fits({"limit": 65_536, "shared_bytes": {}})


def test_the_compile_cli_writes_the_record_and_fails_when_one_does_not_fit(
    monkeypatch, tmp_path, capsys
):
    rec = json.loads(COMPILED.read_text())
    monkeypatch.setattr(cc, "probe", lambda: rec)
    out = tmp_path / "r" / "compile.json"
    assert cc.main(["--out", str(out)]) == 0
    assert json.loads(out.read_text()) == rec
    printed = capsys.readouterr().out
    line = printed.split("===COMPILE===\n")[1].split("\n===END===")[0]
    assert json.loads(line) == rec
    bad = copy.deepcopy(rec)
    bad["errors"] = {"gb_L32_w4": "boom"}
    monkeypatch.setattr(cc, "probe", lambda: bad)
    assert cc.main([]) == 1


def test_probe_records_an_error_and_goes_on(monkeypatch):
    def compile_candidate(kind, capability, shape):
        assert (capability, shape) == (75, (12, 2, 128))
        if kind == "b":
            raise RuntimeError("ptxas failed")
        return {"grouped": 512}

    monkeypatch.setattr(fab, "compile_candidate", compile_candidate)
    monkeypatch.setitem(
        sys.modules, "triton", types.SimpleNamespace(__version__="3.9.0")
    )
    rec = cc.probe(("a", "b", "c"))
    assert rec["shared_bytes"] == {"a": {"grouped": 512}, "c": {"grouped": 512}}
    assert rec["errors"] == {"b": "RuntimeError: ptxas failed"}
    assert set(rec["compile_seconds"]) == {"a", "b", "c"} and not cc.fits(rec)


@pytest.mark.skipif(not HAS_TRITON, reason="Triton installs on Linux only")
def test_candidates_compile_for_the_t4_to_the_recorded_sizes():
    """Compiled here for sm_75 with no card: the quick three in the fast
    suite, all 18 with RUN_SLOW=1 (the grouped kernel's larger tiles take
    most of a minute each). The sizes are the committed record's."""
    rec = json.loads(COMPILED.read_text())
    kinds = s.CANDIDATES if os.environ.get("RUN_SLOW") == "1" else QUICK
    assert set(QUICK) <= set(s.CANDIDATES)
    assert {k[:2] for k in QUICK} == {"cs", "cb", "gb"}
    for kind in kinds:
        assert fab.compile_candidate(kind) == rec["shared_bytes"][kind], kind


def test_compiled_kernels_target_the_t4():
    if not HAS_TRITON:
        pytest.skip("Triton installs on Linux only")
    k = ca.compile_rows_only(capability=75, prefix_splits=10)
    assert ".target sm_75" in k.asm["ptx"] and k.asm["cubin"]
    assert (
        k.metadata.shared
        == json.loads(COMPILED.read_text())["shared_bytes"]["cs_M16_L32_p10_w4"]["rows"]
    )


def test_the_doc_states_the_scorers_constants():
    doc = _doc()
    lo, hi = s.SAVING_BAND
    assert (
        f"the pick is {lo} to {hi:.1f} ms a step faster than the served kernel" in doc
    )
    lo, hi = s.COST_BAND
    assert f"the pick is {lo} to {hi} ms a step slower than the served kernel" in doc
    assert (
        f"within {s.TOL} of the per-head kernel's and of the torch reference's" in doc
    )
    assert f"at least {s.NEEDED_MS} ms a step faster" in doc
    assert f"A go under {s.NARROW_MS:.2f} ms is a narrow go" in doc
    assert f"the target needs {s.NEEDED_MS} ms" in doc
    assert "The pick is a cascade pair (cs_ or cb_), not gb_" in doc
    assert s.PICK_FAMILIES == ("cs", "cb")
    assert f"next to the served kernels, {s.CONFIRM_REPEATS} repeats" in doc
    assert f"at {s.CONFIRM_REPEATS} repeats, in all three cells" in doc
    flat = " ".join(doc.split())
    assert (
        "times 18 candidate kernels" in doc and "the 18 candidates, 7 repeats" in flat
    )
    assert "**cs_ (7):" in doc and "**cb_ (7):" in doc and "**gb_ (4):" in doc
    assert "lowest mean in the sweep's shared cell" in doc
    assert "the earlier name on a tie" in doc
    assert "Scored by `bench/cascade_kernel_summary.py`" in doc
    assert f'"The served kernel" is `{s.SERVED}`' in doc
    assert "Predicted: go, and a narrow one." in doc
    assert "**Void** if item 1 fails." in doc


def test_the_doc_names_the_session_as_the_wrapper_runs_it():
    doc = _doc()
    w = _load("kaggle_cascade_kernel_t4")
    assert "`scripts/kaggle_cascade_kernel_t4.py`" in doc
    assert f"parts `{w.PARTS}`" in doc
    assert f"The session stops itself at {w.SESSION_S / 3600:.2f} h" in doc
    flat = " ".join(doc.split())
    assert (
        "batch 32, in three cells: 396 tokens with 320 shared first, then 80 "
        "tokens and 396 tokens." in flat
    )
    # the order the doc states is the order the part times the cells in
    r = _load("repro_t4")
    assert "--shared 320 0" in r.CASCADE_CELLS and "--ctx 80 396" in r.CASCADE_CELLS
    assert "Each finished cell is written to disk" in flat
    assert "without the two that run the fp16-dot mode" in flat
    assert "not low_precision and not prefix_modes" in w.CUDA_TESTS
    assert "7 repeats in rotating order" in flat
    words = r.CASCADE_CELLS.split()

    def after(flag):
        i = words.index(flag) + 1
        out = []
        while i < len(words) and not words[i].startswith("--"):
            out.append(int(words[i]))
            i += 1
        return out

    a = types.SimpleNamespace(
        shared=after("--shared"), ctx=after("--ctx"), batches=after("--batches")
    )
    assert fab.micro_cells(a) == [(320, 396, 32), (0, 80, 32), (0, 396, 32)]
    assert "--repeats" not in r.CASCADE_CELLS
    src = (ROOT / "bench" / "fused_attn_bench.py").read_text()
    assert 'p.add_argument("--repeats", type=int, default=7)' in src
    assert "28 launches a step, or 56 for a cascade pair" in doc
    assert fab.LAYERS == 28
    # queries a tile: 16, 32 or 64 with dots, 8 without
    assert "tile of 16, 32 or 64 queries" in doc and "a tile can hold 8 queries" in doc
    dots = {fab.parse_cascade(c)["mq"] for c in s.CANDIDATES if c[:2] == "cs"}
    assert dots == {16, 32, 64}
    assert "8 query rows for the 6 heads of a group" in doc
    assert "It is not a served result and changes no README row." in doc
    readme = (ROOT / "README.md").read_text()
    # no README row: the session's one mention is the outcome link in the
    # dated reattempt paragraph beside the old miss, outside every table
    assert readme.count("cascade_kernel_t4") <= 1
    for line in readme.splitlines():
        if "cascade_kernel_t4" in line:
            assert not line.lstrip().startswith("|")
            assert "docs/cascade_kernel_t4.md#outcome-2026-12-25" in line
