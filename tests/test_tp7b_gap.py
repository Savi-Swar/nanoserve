"""The 7B two-GPU gap row (docs/tp7b_gap.md): the scored session's script
and scorer against the prediction, and the doc's profile figures against the
committed profile."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import shlex
import statistics

import pytest

from bench import tp7b_gap_summary as g
from bench import tp7b_vllm_summary as v
from bench import tp_stepprof as tsp

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = (ROOT / "docs" / "tp7b_gap.md").read_text()
PROFILE = ROOT / "results" / "tp7b_gap" / "profile"
PR108 = ROOT / "results" / "tp7b_vllm"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ks = _script("kaggle_tp7b_gap")
k108 = _script("kaggle_tp7b_vllm")

NV_NAME = "nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2"
VL_NAME = "vllm/cuda+tp2+kv576-nopc"
TEXT = {k: f"prompt {k} " + "x" * 600 for k in range(v.PROMPTS)}


def _cell(name, tok_s, tpot, texts=TEXT):
    runs = []
    for i, t in enumerate(tok_s):
        samples = (
            [{"prompt_id": k, "text": texts[k]} for k in range(v.PROMPTS)]
            if i == 0
            else []
        )
        runs.append(
            {
                "tokens_per_s": t,
                "tpot_p50_ms": tpot,
                "errors": 0,
                "completion_tokens": v.REQUESTS * v.MAX_TOKENS,
                "samples": samples,
            }
        )
    return {"server": name, "runs": runs, "ready_s": 100.0}


def _round(nv=550.0, vl=600.0, nv_tpot=57.5, vl_tpot=53.5, order="nanoserve_first"):
    cells = [_cell(NV_NAME, (nv,) * 3, nv_tpot), _cell(VL_NAME, (vl,) * 3, vl_tpot)]
    if order == "vllm_first":
        cells.reverse()
    return {"complete": True, "cells": cells}


def _rounds(ratios=(0.92, 0.89, 0.91, 0.90), gaps=(3.5, 4.0, 4.5, 4.0)):
    return {
        k: _round(nv=600.0 * r, nv_tpot=53.5 + gp, order=o)
        for (k, o), r, gp in zip(g.ROUNDS.items(), ratios, gaps)
    }


def _step(head, clean=56.0, gemm=42.0, gather=0.0, inside=True, mism=0, inside1=True):
    kinds = {"gemm": gemm, "allreduce": 7.5}
    if gather:
        kinds["allgather"] = gather
    return {
        "exitcodes": [0, 0],
        "summary": {
            "0": {
                "clean_step_ms": {"median": clean},
                "window_inside_decode": inside,
                "window_kind_ms": kinds,
            },
            "1": {"window_inside_decode": inside1},
        },
        "ranks": {
            "0": {"lm_head": [head, [76032, 3584]]},
            "1": {"lm_head": [head, [76032, 3584]], "mismatches": mism},
        },
    }


def _steps(off=None, on=None):
    return {
        "step_off": off or _step("Linear", clean=57.0, gemm=43.0),
        "step_on": on or _step("VocabParallelHead", clean=55.0, gemm=40.0, gather=0.6),
    }


def test_a_predicted_session_hits_every_item():
    r = g.score(_rounds(), _steps(), True)
    assert r["verdict"] == "straddles the target" and r["called"]
    assert r["tpot_gap_ms"] == pytest.approx(4.0)
    assert r["gap_closed_ms"] == pytest.approx(g.GAP_BEFORE_MS - 4.0)
    assert r["step_saved_ms"] == pytest.approx(2.0)
    assert r["gemm_saved_ms"] == pytest.approx(3.0)
    assert all(r["items"].values()) and r["items_hit"] == 8


def test_the_rounds_score_as_pr_108_scored_them():
    """PR 108's session through this scorer: the same ratios, its 6.57 ms
    gap, and no step runs, so items 7 and 8 fail."""
    rounds = {}
    for k in g.ROUNDS:
        rounds[k] = json.loads((PR108 / "session" / f"{k}.json").read_text())
    r = g.score(rounds, {}, True)
    old = json.loads((PR108 / "summary.json").read_text())
    assert r["ratios"] == pytest.approx(old["ratios"])
    assert r["verdict"] == old["verdict"] == "straddles the target"
    assert r["tpot_gap_ms"] == pytest.approx(6.5724, abs=1e-4)
    assert round(r["tpot_gap_ms"], 2) == g.GAP_BEFORE_MS
    assert not r["steps_ok"] and not r["items"]["7_step_saved_in_band"]
    assert not r["items"]["8_gemm_saved_and_gather_in_band"]
    # its 6.57 ms gap sits above item 5's band; its median 0.883 below item 2's
    assert not r["items"]["5_tpot_gap_in_band"]
    assert not r["items"]["2_median_ratio_in_band"]


@pytest.mark.parametrize(
    "ratios,want",
    [
        ((0.92, 0.91, 0.93, 0.90), "hit"),
        ((0.89, 0.88, 0.87, 0.899), "miss"),
        ((0.92, 0.89, 0.91, 0.90), "straddles the target"),
    ],
)
def test_the_verdict(ratios, want):
    assert g.score(_rounds(ratios=ratios), _steps())["verdict"] == want


def test_a_failed_gate_misses_whatever_the_ratios():
    rounds = _rounds(ratios=(0.95,) * 4)
    bad = {k: "y" * 600 for k in TEXT}
    rounds["round_3"]["cells"][0] = _cell(NV_NAME, (570.0,) * 3, 57.0, bad)
    r = g.score(rounds, _steps())
    assert r["verdict"] == "miss" and not r["items"]["4_gate_passes_every_round"]


def test_a_missing_or_invalid_round_is_not_called():
    rounds = _rounds()
    del rounds["round_4"]
    assert g.score(rounds, _steps())["verdict"] == "not called"
    rounds = _rounds()
    rounds["round_2"]["cells"][1]["runs"][1]["errors"] = 1
    assert g.score(rounds, _steps())["verdict"] == "not called"


@pytest.mark.parametrize(
    "off,on",
    [
        # the head forms swapped or missing
        (_step("VocabParallelHead", 57.0, 43.0), None),
        (None, _step("Linear", 55.0, 40.0, 0.6)),
        (None, _step(None, 55.0, 40.0, 0.6)),
        # a sampling mismatch on the worker; the window outside decode
        (_step("Linear", 57.0, 43.0, mism=1), None),
        (None, _step("VocabParallelHead", 55.0, 40.0, 0.6, inside=False)),
        (_step("Linear", 57.0, 43.0, inside1=False), None),
    ],
)
def test_a_step_run_counts_only_with_its_head_and_a_clean_window(off, on):
    r = g.score(_rounds(), _steps(off, on))
    assert not r["steps_ok"] and r["step_saved_ms"] is None
    assert not r["items"]["7_step_saved_in_band"]
    assert not r["items"]["8_gemm_saved_and_gather_in_band"]
    # the rounds' items stand
    assert r["items"]["5_tpot_gap_in_band"] and r["verdict"] == "straddles the target"


def test_a_missing_step_run_fails_items_7_and_8_only():
    steps = _steps()
    del steps["step_on"]
    r = g.score(_rounds(), steps)
    assert r["items_hit"] == 6 and not r["steps_ok"]


@pytest.mark.parametrize(
    "item,kw,ok",
    [
        ("7_step_saved_in_band", {"on_clean": 56.0}, True),  # 1.0 saved
        ("7_step_saved_in_band", {"on_clean": 56.01}, False),
        ("7_step_saved_in_band", {"on_clean": 54.0}, True),  # 3.0
        ("7_step_saved_in_band", {"on_clean": 53.99}, False),
        ("8_gemm_saved_and_gather_in_band", {"on_gemm": 41.0}, True),  # 2.0
        ("8_gemm_saved_and_gather_in_band", {"on_gemm": 41.01}, False),
        ("8_gemm_saved_and_gather_in_band", {"on_gemm": 39.5}, True),  # 3.5
        ("8_gemm_saved_and_gather_in_band", {"on_gemm": 39.49}, False),
        ("8_gemm_saved_and_gather_in_band", {"gather": 0.2}, True),
        ("8_gemm_saved_and_gather_in_band", {"gather": 0.19}, False),
        ("8_gemm_saved_and_gather_in_band", {"gather": 1.2}, True),
        ("8_gemm_saved_and_gather_in_band", {"gather": 1.21}, False),
    ],
)
def test_the_step_band_edges(item, kw, ok):
    on = _step(
        "VocabParallelHead",
        clean=kw.get("on_clean", 55.0),
        gemm=kw.get("on_gemm", 40.0),
        gather=kw.get("gather", 0.6),
    )
    r = g.score(_rounds(), _steps(on=on))
    assert r["items"][item] is ok


@pytest.mark.parametrize(
    "gaps,ok5,ok6",
    [
        ((2.5,) * 4, True, True),
        ((2.49,) * 4, False, True),
        ((5.5,) * 4, True, True),
        ((5.51,) * 4, False, True),
        # the mean is in band, but one round has nanoserve's TPOT below vLLM's
        ((-0.1, 5.0, 5.0, 5.0), True, False),
        ((0.0, 5.0, 5.0, 5.0), True, False),
    ],
)
def test_the_gap_items_read_every_round(gaps, ok5, ok6):
    r = g.score(_rounds(gaps=gaps), _steps())
    assert r["items"]["5_tpot_gap_in_band"] is ok5
    assert r["items"]["6_nanoserve_tpot_above_vllm_every_round"] is ok6


def test_items_2_and_3_read_the_median_and_each_order():
    # median of four is the mean of the middle two: (0.89 + 0.90) / 2
    r = g.score(_rounds(ratios=(0.97, 0.89, 0.90, 0.85)), _steps())
    assert (
        r["ratio_median"] == pytest.approx(0.895)
        and r["items"]["2_median_ratio_in_band"]
    )
    # nanoserve-first rounds 1 and 3 average 0.935, vLLM-first 0.87: out
    assert r["by_order"]["vllm_first"] == pytest.approx(0.87)
    assert not r["items"]["3_each_order_in_band"]
    r = g.score(_rounds(ratios=(0.96, 0.90, 0.96, 0.90)), _steps())
    assert r["by_order"]["nanoserve_first"] == pytest.approx(0.96)
    assert not r["items"]["3_each_order_in_band"]


def test_the_session_script_repeats_pr_108s_rounds():
    for name in ("MODEL_ID", "REVISION", "VLLM_VERSION", "ENGINE", "ENV", "AB_ARGS"):
        assert getattr(ks, name) == getattr(k108, name), name
    assert ks.ROUNDS == k108.ROUNDS and list(ks.ROUNDS) == list(g.ROUNDS)
    assert (ks.NV, ks.VL) == (v.NV, v.VL)
    for k, servers in ks.ROUNDS.items():
        first = servers.split()[0]
        assert {"nanoserve_first": v.NV, "vllm_first": v.VL}[g.ROUNDS[k]] == first
    assert ks.texts is not None and ks.round_part is not None


def test_the_session_scripts_steps_caps_and_tests():
    assert list(ks.STEPS) == list(g.STEPS) == ["step_off", "step_on"]
    assert ks.STEPS == {"step_off": {"NANOSERVE_TP_VOCAB_HEAD": "0"}, "step_on": {}}
    # 1.6 session hours, within what the profile's 0.21 left of the row's 2.0
    assert ks.SESSION_S == 1.6 * 3600 and 0.21 + ks.SESSION_S / 3600 <= 2.0
    assert ks.CAPS_S == {
        "tests": 480,
        **{k: 1080 for k in ks.ROUNDS},
        **{k: 600 for k in ks.STEPS},
    }
    assert "-rfEs" in ks.TESTS
    files = [x for x in shlex.split(ks.TESTS) if x.startswith("tests/")]
    assert "tests/test_tensor_parallel.py" in files
    for f in files:
        assert (ROOT / f).exists(), f
    assert "vocab_head_on" in ks.HEAD_CHECK
    # the step runs use the profiler's defaults: batch 32, 576 blocks
    d = tsp.parse_args(["--out", "x"])
    assert (d.batch, d.max_tokens, d.num_blocks) == (32, 128, 576)


def test_the_scorers_constants_are_the_predictions():
    rows = dict(re.findall(r"^\| (\d) \| [^|]+ \| ([^|]+) \|$", DOC, re.M))
    assert rows["1"].strip() == "straddles the target"
    assert rows["2"].strip() == "{} to {}".format(*g.RATIO_BAND)
    assert rows["3"].strip() == "each {} to {}".format(*g.ORDER_BAND)
    assert rows["4"].strip() == "passes in every round"
    assert rows["5"].strip() == "{} to {} ms".format(*g.GAP_BAND_MS)
    assert rows["7"].strip() == "{} to {} ms".format(*g.STEP_SAVED_BAND_MS)
    assert rows["8"].strip() == "{} to {} ms, and {} to {} ms".format(
        *g.GEMM_SAVED_BAND_MS, *g.GATHER_BAND_MS
    )
    assert g.TARGET == v.TARGET
    assert f"PR 108's was\n  {g.GAP_BEFORE_MS} ms" in DOC
    assert "`SESSION_S` is 1.6 session hours (2×T4)" in DOC


def _profile(name):
    return json.loads((PROFILE / name).read_text())


def test_the_doc_quotes_the_profile():
    s = _profile("setup.result.json")
    assert s["sha"].startswith("f6e5862") and f"`{s['sha'][:7]}`" in DOC
    assert s["torch"] == "2.15.0+cu132" and s["nccl"] == "2.30.7" and s["gpus"] == "2"
    assert s["torch"] in DOC and f"NCCL {s['nccl']}" in DOC
    d = _profile("tp_stepprof.json")
    s0, s1 = d["summary"]["0"], d["summary"]["1"]
    assert s0["clean_steps"] == 126 and "126 steps" in DOC
    assert (
        f"{s0['clean_step_ms']['median']:.2f} ms (mean {s0['clean_step_ms']['mean']:.2f}"
        in DOC
    )
    assert f"median step was {s1['clean_step_ms']['median']:.2f} ms" in DOC
    assert f"median {s0['control_step_op_ms']['median']:.2f} ms" in DOC
    assert s0["window_inside_decode"] and s1["window_inside_decode"]
    k0, k1 = s0["window_kind_ms"], s1["window_kind_ms"]
    for label, kind in (
        ("GEMM (cuBLAS)", "gemm"),
        ("all-reduce (56 NCCL kernels)", "allreduce"),
        ("attention", "attention"),
        ("compiled small ops (Triton)", "triton"),
        ("sampling (argmax)", "sampling"),
    ):
        assert f"| {label} | {k0[kind]:.2f} | {k1[kind]:.2f} |" in DOC, label
    # the annotation filed as a kernel, and the kernels without it
    top = d["ranks"]["0"]["window"]["top_kernels"]
    mark = [t for t in top if t["name"] == tsp.STEP_MARK][0]
    n = s0["window_steps"]
    assert n == 20 and f"{mark['us'] / n / 1e3:.2f} ms per step" in DOC
    assert f"{k0['other']:.2f} ms it filed" in DOC
    kern = sum(k0.values()) - mark["us"] / n / 1e3
    assert round(kern, 1) == 55.5 and "about 55.5 ms" in DOC
    assert f"{s0['window_wall_ms']['mean']:.2f} ms" in DOC
    allreduce = [t for t in top if t["kind"] == "allreduce"][0]
    assert allreduce["count"] == 56 * n


def test_the_doc_quotes_the_gemm_arithmetic():
    # Qwen2.5-7B per rank at tp=2: q 1792 + k 256 + v 256 rows, o, gate+up, down
    h, inter, vocab = 3584, 18944, 152064
    layer = (1792 + 256 + 256) * h + h * 1792 + inter * h + h * (inter // 2)
    layers = 28 * layer * 2 / 1e9
    head = vocab * h * 2 / 1e9
    assert round(layers, 2) == 6.53 and round(head, 2) == 1.09
    gemm = _profile("tp_stepprof.json")["summary"]["0"]["window_kind_ms"]["gemm"]
    assert round((layers + head) / gemm * 1e3) == 177
    assert round(head / (layers + head) * gemm) == 6
    assert "152,064 × 3,584" in DOC and "7.62 GB in 42.93 ms" in DOC
    assert "reads 6.53 GB" in DOC
    # the checkpoint halves (GiB) and the gather's bytes
    assert round(15.2e9 / 2 / 2**30, 1) == 7.1
    assert round((layers + 2 * head) * 1e9 / 2**30, 1) == 8.1
    assert round(32 * vocab // 2 * 2 / 1e6, 1) == 4.9 and "4.9 MB" in DOC


def test_the_doc_quotes_the_allreduce_bench_and_the_loop():
    med = {}
    for name in ("default", "ll", "simple", "p2p_off"):
        d = _profile(f"nccl_{name}.json")
        assert d["errors"] == {} and d["exitcodes"] == [0, 0]
        med[name] = d["summary"]["0"]["32"]
    assert med["default"]["bytes"] == 229376 and "229 KB" in DOC
    assert f"{med['default']['graph_us_median']:.1f} µs" in DOC
    assert f"{med['default']['eager_us_median']:.1f} µs one at a time" in DOC
    assert f"`NCCL_PROTO=LL` gave {med['ll']['graph_us_median']:.1f} µs" in DOC
    assert f"`NCCL_PROTO=Simple` {med['simple']['graph_us_median']:.1f}" in DOC
    assert f"`NCCL_P2P_DISABLE=1` {med['p2p_off']['graph_us_median']:.1f}" in DOC
    assert round(56 * med["default"]["graph_us_median"] / 1e3, 1) == 5.5
    loop = _profile("loopprof.778.json")["by_batch"]["32"]
    assert loop["steps"] == 762 and "762 loop passes" in DOC
    for k in ("loop_ms", "step_ms", "admit_ms", "deliver_ms"):
        assert f"{loop[k]:.2f} ms" in DOC, k
    tok = [
        round(x["tokens_per_s"])
        for c in _profile("loopprof_compare.json")["cells"]
        for x in c["runs"]
    ]
    assert tok == [524, 531] and "524 and 531 tok/s" in DOC
    p = _profile("stepprof.result.json")
    assert p["part_minutes"] == 4.2 and "step part took 4.2" in DOC
    assert (
        "12.4 minutes" in DOC
        and "ALL DONE in 12.4 min" in (PROFILE / "kernel.log").read_text()
    )


def test_the_doc_quotes_pr_108():
    old = json.loads((PR108 / "summary.json").read_text())
    nv = statistics.fmean(r["nanoserve"]["tpot_p50_ms"] for r in old["rounds"].values())
    vl = statistics.fmean(r["vllm"]["tpot_p50_ms"] for r in old["rounds"].values())
    assert f"({nv:.2f}\nagainst {vl:.2f} ms)" in DOC
    gaps = [
        r["nanoserve"]["tpot_p50_ms"] - r["vllm"]["tpot_p50_ms"]
        for r in old["rounds"].values()
    ]
    assert f"({min(gaps):.2f} to {max(gaps):.2f} ms)" in DOC
    assert f"median {old['ratio_median']:.3f}" in DOC
    assert f"({old['ratio_min']:.3f} to {old['ratio_max']:.3f})" in DOC
