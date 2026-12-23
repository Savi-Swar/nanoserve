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


def _steps(off=None, on=None, off2=None):
    return {
        "step_off_1": off or _step("Linear", clean=57.0, gemm=43.0),
        "step_on": on or _step("VocabParallelHead", clean=55.0, gemm=40.0, gather=0.6),
        "step_off_2": off2 or _step("Linear", clean=57.0, gemm=43.0),
    }


def _log(*kinds):
    """A served log with one head line per rank, in rank order."""
    return "".join(
        f"INFO boot\nnanoserve tp rank {r}/2: lm_head {k} [76032, 3584]\n"
        for r, k in enumerate(kinds)
    )


LOGS = {k: _log("VocabParallelHead", "VocabParallelHead") for k in g.ROUNDS}
SETUP = {"vocab_head_on": "True"}


def _score(rounds=None, steps=None, logs=LOGS, setup=SETUP):
    return g.score(
        _rounds() if rounds is None else rounds,
        _steps() if steps is None else steps,
        True,
        logs,
        setup,
    )


def test_a_predicted_session_hits_every_item():
    r = _score()
    assert r["verdict"] == "straddles the target" and r["called"]
    assert r["tpot_gap_ms"] == pytest.approx(4.0)
    assert r["gap_closed_ms"] == pytest.approx(g.GAP_BEFORE_MS - 4.0)
    assert r["step_saved_ms"] == pytest.approx(2.0)
    assert r["step_saved_each_ms"] == pytest.approx([2.0, 2.0])
    assert r["gemm_saved_ms"] == pytest.approx(3.0)
    assert all(r["items"].values()) and r["items_hit"] == 8


def test_the_rounds_score_as_pr_108_scored_them():
    """PR 108's session through this scorer: the same ratios, its 6.57 ms
    gap, and no step runs, so items 7 and 8 fail."""
    rounds = {}
    for k in g.ROUNDS:
        rounds[k] = json.loads((PR108 / "session" / f"{k}.json").read_text())
    r = g.score(rounds, {}, True, LOGS, SETUP)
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
    # with its own logs (the replicated head, no head line) it is not called
    logs = {
        k: (PR108 / "session" / "logs" / k / g.NV_LOG).read_text() for k in g.ROUNDS
    }
    assert all(not g.served_heads(x)["split"] for x in logs.values())
    assert g.score(rounds, {}, True, logs, SETUP)["verdict"] == "not called"


@pytest.mark.parametrize(
    "ratios,want",
    [
        ((0.92, 0.91, 0.93, 0.90), "hit"),
        ((0.89, 0.88, 0.87, 0.899), "miss"),
        # the highest round exactly at the target: not a miss
        ((0.89, 0.88, 0.87, 0.90), "straddles the target"),
        ((0.92, 0.89, 0.91, 0.90), "straddles the target"),
    ],
)
def test_the_verdict(ratios, want):
    assert _score(_rounds(ratios=ratios))["verdict"] == want


def test_a_failed_gate_misses_whatever_the_ratios():
    rounds = _rounds(ratios=(0.95,) * 4)
    bad = {k: "y" * 600 for k in TEXT}
    rounds["round_3"]["cells"][0] = _cell(NV_NAME, (570.0,) * 3, 57.0, bad)
    r = _score(rounds)
    assert r["verdict"] == "miss" and not r["items"]["4_gate_passes_every_round"]


def test_a_missing_or_invalid_round_is_not_called():
    rounds = _rounds()
    del rounds["round_4"]
    assert _score(rounds)["verdict"] == "not called"
    rounds = _rounds()
    rounds["round_2"]["cells"][1]["runs"][1]["errors"] = 1
    assert _score(rounds)["verdict"] == "not called"


@pytest.mark.parametrize(
    "off,on",
    [
        # the head forms swapped or missing
        (_step("VocabParallelHead", 57.0, 43.0), None),
        # a split run that shows no all-gather kernels
        (None, _step("VocabParallelHead", 55.0, 40.0, 0.0)),
        # rank 1's head checked too; the exit codes read
        (None, {**_step("VocabParallelHead", 55.0, 40.0, 0.6), "exitcodes": [0, 1]}),
        (None, _step("Linear", 55.0, 40.0, 0.6)),
        (None, _step(None, 55.0, 40.0, 0.6)),
        # a sampling mismatch on the worker; the window outside decode
        (_step("Linear", 57.0, 43.0, mism=1), None),
        (None, _step("VocabParallelHead", 55.0, 40.0, 0.6, inside=False)),
        (_step("Linear", 57.0, 43.0, inside1=False), None),
    ],
)
def test_a_step_run_counts_only_with_its_head_and_a_clean_window(off, on):
    r = _score(steps=_steps(off, on))
    assert not r["steps_ok"] and r["step_saved_ms"] is None
    assert not r["items"]["7_step_saved_in_band"]
    assert not r["items"]["8_gemm_saved_and_gather_in_band"]
    # the rounds' items stand
    assert r["items"]["5_tpot_gap_in_band"] and r["verdict"] == "straddles the target"


@pytest.mark.parametrize("missing", ["step_off_1", "step_on", "step_off_2"])
def test_a_missing_step_run_fails_items_7_and_8_only(missing):
    steps = _steps()
    del steps[missing]
    r = _score(steps=steps)
    assert r["items_hit"] == 6 and not r["steps_ok"]


def test_rank_1s_head_is_checked_in_a_step_run():
    on = _step("VocabParallelHead", 55.0, 40.0, 0.6)
    on["ranks"]["1"]["lm_head"] = ["Linear", [152064, 3584]]
    assert not _score(steps=_steps(on=on))["steps_ok"]


def test_the_saving_must_hold_against_each_replicated_run():
    # mean saving 1.5 ms (in band) but the second replicated run is faster
    # than the split one: one order only, no result
    off2 = _step("Linear", clean=54.5, gemm=43.0)
    r = _score(steps=_steps(off=_step("Linear", clean=58.5, gemm=43.0), off2=off2))
    assert r["step_saved_ms"] == pytest.approx(1.5)
    assert r["step_saved_each_ms"] == pytest.approx([3.5, -0.5])
    assert not r["items"]["7_step_saved_in_band"]
    assert r["items"]["8_gemm_saved_and_gather_in_band"]
    off2 = _step("Linear", clean=57.0, gemm=39.9)
    r = _score(steps=_steps(off=_step("Linear", clean=57.0, gemm=46.0), off2=off2))
    assert r["gemm_saved_ms"] == pytest.approx(2.95)
    assert not r["items"]["8_gemm_saved_and_gather_in_band"]
    assert r["items"]["7_step_saved_in_band"]


@pytest.mark.parametrize(
    "logs,setup",
    [
        ({k: v for k, v in LOGS.items() if k != "round_3"}, SETUP),  # a log missing
        ({**LOGS, "round_2": _log("VocabParallelHead", "Linear")}, SETUP),
        ({**LOGS, "round_4": _log("VocabParallelHead")}, SETUP),  # rank 1 silent
        ({**LOGS, "round_1": _log("Linear", "Linear")}, SETUP),
        # a split line and a replicated one for the same rank
        ({**LOGS, "round_1": LOGS["round_1"] + _log("Linear")}, SETUP),
        ({**LOGS, "round_2": LOGS["round_2"].replace("/2:", "/4:")}, SETUP),
        (LOGS, {"vocab_head_on": "False"}),
        (LOGS, {}),
        (LOGS, None),
    ],
)
def test_the_session_is_not_called_without_the_split_head_served(logs, setup):
    r = _score(logs=logs, setup=setup)
    assert r["verdict"] == "not called" and not r["called"]


def test_served_heads_reads_each_rank():
    h = g.served_heads(_log("VocabParallelHead", "VocabParallelHead"))
    assert h == {
        "ranks": {"0": ["VocabParallelHead"], "1": ["VocabParallelHead"]},
        "split": True,
    }
    assert g.served_heads(None) == {"ranks": {}, "split": False}
    # the line the server prints is the one the scorer reads
    from torch import nn

    from server.tensor_parallel import head_log_line

    m = nn.Module()
    m.lm_head = nn.Linear(4, 6)
    line = head_log_line(m, 1, 2)
    assert line == "nanoserve tp rank 1/2: lm_head Linear [6, 4]"
    assert g.served_heads(line)["ranks"] == {"1": ["Linear"]}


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
    r = _score(steps=_steps(on=on))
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
    r = _score(_rounds(gaps=gaps))
    assert r["items"]["5_tpot_gap_in_band"] is ok5
    assert r["items"]["6_nanoserve_tpot_above_vllm_every_round"] is ok6


def test_items_2_and_3_read_the_median_and_each_order():
    # median of four is the mean of the middle two: (0.89 + 0.90) / 2
    r = _score(_rounds(ratios=(0.97, 0.89, 0.90, 0.85)))
    assert (
        r["ratio_median"] == pytest.approx(0.895)
        and r["items"]["2_median_ratio_in_band"]
    )
    # nanoserve-first rounds 1 and 3 average 0.935, vLLM-first 0.87: out
    assert r["by_order"]["vllm_first"] == pytest.approx(0.87)
    assert not r["items"]["3_each_order_in_band"]
    r = _score(_rounds(ratios=(0.96, 0.90, 0.96, 0.90)))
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
    assert list(ks.STEPS) == list(g.STEPS) == ["step_off_1", "step_on", "step_off_2"]
    off = {"NANOSERVE_TP_VOCAB_HEAD": "0"}
    assert ks.STEPS == {"step_off_1": off, "step_on": {}, "step_off_2": off}
    assert {
        k: "Linear" if v else "VocabParallelHead" for k, v in ks.STEPS.items()
    } == g.HEADS
    # 1.76 session hours, within what the profile's 0.21 left of the row's 2.0
    assert ks.SESSION_S == 1.76 * 3600 and 0.21 + ks.SESSION_S / 3600 <= 2.0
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
    pred = DOC[
        DOC.index("## The prediction (frozen") : DOC.index("### Budget and reruns")
    ]
    rows = dict(re.findall(r"^\| (\d) \| [^|]+ \| ([^|]+) \|$", pred, re.M))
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
    add = DOC[DOC.index("## Addendum (2026-12-23, before the scored session)") :]
    assert "`SESSION_S` is now 1.76 session hours (2×T4)" in add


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


def test_the_addendum_quotes():
    add = DOC[DOC.index("## Addendum (2026-12-23, before the scored session)") :]
    d = _profile("tp_stepprof.json")["summary"]["0"]
    bench = _profile("nccl_default.json")["summary"]["0"]["32"]["graph_us_median"]
    extra = d["window_kind_ms"]["allreduce"] - 56 * bench / 1e3
    assert round(extra, 1) == 2.0 and "took 2.0 ms\n  more" in add
    assert (
        f"{d['window_busy_ms']['mean']:.2f} ms per step against a mean step of " in add
    )
    assert f"{d['window_wall_ms']['mean']:.2f} ms" in add
    assert round(d["window_idle_ms"]["mean"], 1) == 1.6 and "within 1.6 ms" in add
    lo, hi = g.GAP_BEFORE_MS - g.GAP_BAND_MS[1], g.GAP_BEFORE_MS - g.GAP_BAND_MS[0]
    assert f"from {lo:.2f} to\n  {hi:.2f} ms" in add
    assert round(0.21 + ks.SESSION_S / 3600, 2) == 1.97 and "at most 1.97" in add
    # the second addendum: the cap plus the parts' tails and Kaggle's own time
    add2 = DOC[
        DOC.index("## Second addendum (2026-12-23, before the scored session)") :
    ]
    profile_s = 745.650482235  # ALL DONE's time stamp in the profile's kernel log
    assert "ALL DONE in 12.4 min" in (PROFILE / "kernel.log").read_text()
    assert f'"time":{profile_s}' in (PROFILE / "kernel.log").read_text()
    worst = ks.SESSION_S + 60 + 8
    assert round(worst, -2) == 6400 and round(worst / 3600, 2) == 1.78
    assert round(profile_s / 3600 + worst / 3600, 2) == 1.99
    assert (
        "about 6,400 s, 1.78 session hours" in add2 and "about 1.99 of its\n2.0" in add2
    )
    # the profile's kernel time is its log's last stamp, after ALL DONE
    klog = (PROFILE / "kernel.log").read_text()
    kernel_s = float(re.findall(r'"time":([0-9.]+)', klog)[-1])
    assert round(kernel_s, 1) == 752.0 and kernel_s > profile_s
    fix = DOC[DOC.index("**Correction (2026-12-23, before the scored session).**") :]
    assert f"{profile_s:.1f} s of script,\n{kernel_s:.1f} s of kernel time" in fix
    assert round(kernel_s + 6400) == 7152 and round((kernel_s + 6400) / 3600, 2) == 1.99
    assert "7,152 s, about 1.99 session hours" in fix
    k108 = (PR108 / "session" / "kernel.log").read_text()
    assert '"time":1957.744447327,"data":"ALL DONE' in k108
    assert '"time":1964.7102972,' in k108
    assert "1,957.7 s of script inside 1,964.7 s of kernel time" in add2


def _session_dir(tmp_path, nv_log=True):
    """A session directory as scripts/kaggle_tp7b_gap.py leaves it, with the
    real file names: the head lines in nanoserve's server log only."""
    d = tmp_path / "session"
    for k, r in _rounds().items():
        (d / "logs" / k).mkdir(parents=True)
        (d / f"{k}.json").write_text(json.dumps(r))
        if nv_log or k != "round_2":
            (d / "logs" / k / "nanoserve_default_tp_c32.log").write_text(LOGS[k])
        (d / "logs" / k / "vllm_tp_nopc_c32.log").write_text("INFO vllm boot\n")
    for k, st in _steps().items():
        (d / f"{k}.json").write_text(json.dumps(st))
    (d / "setup.result.json").write_text(json.dumps({"vocab_head_on": "True"}))
    (d / "tests.result.json").write_text(json.dumps({"ok": True}))
    return d


def test_a_session_dir_with_the_real_file_names_is_called(tmp_path):
    # the names the arms' server logs had in PR 108's session
    for k in g.ROUNDS:
        names = sorted(p.name for p in (PR108 / "session" / "logs" / k).iterdir())
        assert names == [g.NV_LOG, "vllm_tp_nopc_c32.log"]
    r = g.score(*g.load_dir(str(_session_dir(tmp_path))))
    assert (
        r["called"] and r["verdict"] == "straddles the target" and r["items_hit"] == 8
    )
    assert r["tests_ok"] is True


def test_a_session_dir_missing_a_nanoserve_log_is_not_called(tmp_path):
    r = g.score(*g.load_dir(str(_session_dir(tmp_path, nv_log=False))))
    assert r["verdict"] == "not called"
    assert not r["served_heads"]["round_2"]["split"]


SESSION = ROOT / "results" / "tp7b_gap" / "session"
DISPATCH = "8b4335e8de2d43f1ac53d75b3544443c29cad902"


def _sha(path) -> str:
    import hashlib

    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def test_the_scorer_the_script_and_the_prediction_are_the_cleared_bytes():
    """As Verifier 2 cleared them at DISPATCH, before the session."""
    assert _sha(ROOT / "bench" / "tp7b_gap_summary.py") == (
        "874017ef901d4178daea90372ecc19f05c2212d7d2b2fbc43a7229255aa951e2"
    )
    assert _sha(ROOT / "scripts" / "kaggle_tp7b_gap.py") == (
        "a1b88ad9145d7af5621c1d042301f161e422fa7d44c96797451a5407c1af17e1"
    )
    import hashlib

    raw = (ROOT / "docs" / "tp7b_gap.md").read_bytes()
    assert hashlib.sha256(raw[:16868]).hexdigest() == (
        "b64e184d8037cf70e2f201893b489acdf466c4d74578c5d7bf7d38659e43d787"
    )


def test_the_committed_summary_is_the_scorers_output_on_the_session():
    got = g.score(*g.load_dir(str(SESSION)))
    want = json.loads((ROOT / "results" / "tp7b_gap" / "summary.json").read_text())
    assert json.loads(json.dumps(got, sort_keys=True)) == want


def test_the_session_ran_the_cleared_commit():
    s = json.loads((SESSION / "setup.result.json").read_text())
    assert s["sha"] == s["sha_pinned"] == DISPATCH and s["dirty"] == ""
    assert s["vllm"] == "0.34.0" and s["gpus"] == "2" and s["vocab_head_on"] == "True"
    assert s["revision_in_path"] and s["torch"] == "2.15.0+cu132"
    t = json.loads((SESSION / "tests.result.json").read_text())
    assert t["ok"] and t["last"].startswith("52 passed")


def _out():
    return DOC[DOC.index("## The outcome (2026-12-23)") :]


def test_the_outcome_as_scored():
    r = json.loads((ROOT / "results" / "tp7b_gap" / "summary.json").read_text())
    assert r["verdict"] == "hit" and r["called"] and r["items_hit"] == 3
    assert [k for k, v in r["items"].items() if v] == [
        "4_gate_passes_every_round",
        "5_tpot_gap_in_band",
        "6_nanoserve_tpot_above_vllm_every_round",
    ]
    out = _out()
    ratios = [r["ratios"][k] for k in g.ROUNDS]
    assert "{:.3f}, {:.3f}, {:.3f} and\n{:.3f}".format(*ratios) in out
    assert min(ratios) >= g.TARGET
    assert f"the median is {r['ratio_median']:.3f}" in out
    bo = r["by_order"]
    assert (
        f"the mean is {bo['nanoserve_first']:.3f}; with vLLM first, {bo['vllm_first']:.3f}"
        in out
    )
    ident = [r["rounds"][k]["gate"]["identical"] for k in g.ROUNDS]
    pre = [r["rounds"][k]["gate"]["prefix_equal"] for k in g.ROUNDS]
    assert "{}, {}, {} and {} of 32 prompts".format(*ident) in out
    assert "{}, {}, {} and {} shared".format(*pre) in out
    gaps = r["tpot_gaps_ms"].values()
    assert f"| {r['tpot_gap_ms']:.2f} ms | yes |" in out
    assert f"{min(gaps):.2f} to {max(gaps):.2f} ms above" in out
    assert f"| {r['ratio_median']:.3f} | no |" in out
    st = r["steps"]
    se, ge = r["step_saved_each_ms"], r["gemm_saved_each_ms"]
    assert f"{r['step_saved_ms']:.2f} ms ({se[0]:.2f} and {se[1]:.2f})" in out
    assert (
        f"{r['gemm_saved_ms']:.2f} ms ({ge[0]:.2f} and {ge[1]:.2f}), and {st['step_on']['allgather_ms']:.2f} ms"
        in out
    )
    off1, on, off2 = (st[k]["clean_step_median_ms"] for k in g.STEPS)
    assert f"replicated head, {off1:.2f} ms (first run) and {off2:.2f} ms" in out
    assert f"split head, {on:.2f} ms" in out
    assert f"differ by {off1 - off2:.2f} ms" in out
    net = r["gemm_saved_ms"] - st["step_on"]["allgather_ms"]
    assert round(net, 1) == 1.8 and "about 1.8 ms of GPU time" in out
    assert f"{min(se):.2f} ms against\n  the second replicated run" in out
    # the session's time
    k = (SESSION / "kernel.log").read_text()
    stamps = [float(x) for x in re.findall(r'"time":([0-9.]+)', k)]
    done = float(re.search(r'"time":([0-9.]+),"data":"ALL DONE', k).group(1))
    assert f"{done:,.1f} s and the kernel\n{stamps[-1]:,.1f} s" in out
    assert (
        round(stamps[-1] / 3600, 2) == 0.73
        and round((752.0 + stamps[-1]) / 3600, 2) == 0.94
    )


def _gpu(sess):
    acc, power = {}, []
    for k in g.ROUNDS:
        d = json.loads((ROOT / "results" / sess / "session" / f"{k}.json").read_text())
        for c in d["cells"]:
            a = "nv" if c["server"].startswith("nanoserve/") else "vl"
            for run in c["runs"]:
                gd = run["gpu_during"]
                assert gd["throttle_seen"] == ["sw_power_cap"]
                acc.setdefault(a, []).append(gd["sm_mhz_mean"])
                power.append(gd["power_w_mean"])
    return acc, power


def test_the_outcome_quotes_the_two_hosts():
    out = _out()
    old, _ = _gpu("tp7b_vllm")
    new, power = _gpu("tp7b_gap")
    for arm, label in (("nv", "nanoserve's"), ("vl", "vLLM's")):
        a, b = old[arm], new[arm]
        row = (
            f"| {label} mean SM clock per run | {min(a):,.0f} to {max(a):,.0f} MHz "
            f"(mean {statistics.fmean(a):,.0f}) | {min(b):,.0f} to {max(b):,.0f} MHz "
            f"(mean {statistics.fmean(b):,.0f}) |"
        )
        assert row in out, row
    assert round(min(power)) == 63 and round(max(power)) == 66 and "(63 to 66 W)" in out
    old_s = json.loads((PR108 / "summary.json").read_text())
    new_s = json.loads((ROOT / "results" / "tp7b_gap" / "summary.json").read_text())

    def tpot(s, arm):
        return statistics.fmean(v[arm]["tpot_p50_ms"] for v in s["rounds"].values())

    nv0, vl0, nv1, vl1 = (tpot(old_s, "nanoserve"), tpot(old_s, "vllm"),
                          tpot(new_s, "nanoserve"), tpot(new_s, "vllm"))  # fmt: skip
    assert f"| nanoserve's mean TPOT p50 | {nv0:.2f} ms | {nv1:.2f} ms |" in out
    assert f"| vLLM's mean TPOT p50 | {vl0:.2f} ms | {vl1:.2f} ms |" in out
    assert (
        f"nanoserve's TPOT fell {nv0 - nv1:.2f} ms and\n  vLLM's rose {vl1 - vl0:.2f} ms"
        in out
    )
    assert f"fell from {g.GAP_BEFORE_MS} to {new_s['tpot_gap_ms']:.2f} ms" in out
