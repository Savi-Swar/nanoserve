"""The 7B two-GPU row (docs/tp7b_vllm.md): the scored script's settings and
the scorer, bench/tp7b_vllm_summary.py, on made-up rounds and on the
committed rehearsal."""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import shlex

import pytest

from bench import compare
from bench import tp7b_vllm_summary as s

ROOT = pathlib.Path(__file__).resolve().parents[1]
REH = ROOT / "results" / "tp7b_vllm" / "rehearsal"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


sc = _load("kaggle_tp7b_vllm")

NV_NAME = "nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2"
VL_NAME = "vllm/cuda+tp2+kv576-nopc"


def _cell(name, tok_s, tpot, texts):
    runs = []
    for i, t in enumerate(tok_s):
        samples = (
            [{"prompt_id": k, "text": texts[k]} for k in range(s.PROMPTS)]
            if i == 0
            else []
        )
        runs.append(
            {
                "tokens_per_s": t,
                "tpot_p50_ms": tpot,
                "errors": 0,
                "completion_tokens": s.REQUESTS * s.MAX_TOKENS,
                "samples": samples,
            }
        )
    return {"server": name, "runs": runs, "ready_s": 100.0}


TEXT = {k: f"prompt {k} " + "x" * 600 for k in range(s.PROMPTS)}


def _round(nv=(500.0,) * 3, vl=(600.0,) * 3, nv_texts=TEXT, order="nanoserve_first"):
    cells = [_cell(NV_NAME, nv, 58.0, nv_texts), _cell(VL_NAME, vl, 49.5, TEXT)]
    if order == "vllm_first":
        cells.reverse()
    return {"complete": True, "cells": cells}


def _rounds(**kw):
    return {k: _round(order=o, **kw) for k, o in s.ROUNDS.items()}


def test_the_scored_script_matches_the_scorer_and_the_prediction():
    assert list(sc.ROUNDS) == list(s.ROUNDS)
    for k, order in s.ROUNDS.items():
        first = sc.ROUNDS[k].split()[0]
        assert first == (s.NV if order == "nanoserve_first" else s.VL)
        assert sorted(sc.ROUNDS[k].split()) == sorted([s.NV, s.VL])
    argv = ["--servers", *sc.ROUNDS["round_1"].split(), *shlex.split(sc.AB_ARGS)]
    a = compare.parse_args(argv + ["--engine", sc.ENGINE, "--model", "m"])
    assert a.runs == s.RUNS and a.max_tokens == s.MAX_TOKENS
    assert a.concurrency == [32] and a.tp == 2 and a.save_texts
    assert a.warmup == 64 and a.warmup_at_concurrency
    assert len(compare.WORKLOADS[a.workload]) == s.PROMPTS
    # 64 requests per timed run (bench.compare: 2 per slot)
    assert a.requests is None and compare.default_requests(32) == s.REQUESTS
    # 1.5 session hours (2xT4): twice the pessimistic 0.75 h; the rehearsal's
    # at most 0.50 plus this stays inside the row's 2.0
    assert sc.SESSION_S == 5400 and sc.SESSION_S / 3600 + 0.50 <= 2.0
    assert sum(sc.CAPS_S.values()) <= sc.SESSION_S
    assert sc.REVISION == _load("kaggle_tp7b_rehearsal").REVISION
    assert "-rfEs" in sc.TESTS


def test_only_the_two_arms_are_read():
    assert s.arm(NV_NAME) == s.NV and s.arm(VL_NAME) == s.VL
    assert s.arm("nanoserve/paged_fused_graph_compiled+prefill_first") is None
    assert s.arm("vllm/cuda+tp2+kv576") is None
    assert s.arm("vllm/cuda-nopc") is None


def test_a_slower_nanoserve_misses_and_the_items_read_the_rounds():
    r = s.score(_rounds(nv=(510.0, 515.0, 520.0), vl=(600.0, 600.0, 600.0)))
    assert r["verdict"] == "miss" and r["called"]
    assert r["ratio_median"] == pytest.approx(515 / 600)
    assert r["items"] == {
        "1_row_missed": True,
        "2_median_ratio_in_band": True,
        "3_each_order_in_band": True,
        "4_gate_passes_every_round": True,
        "5_nanoserve_tpot_above_vllm_every_round": True,
        "6_run_spread_at_most_5pct": True,
    }
    assert r["items_hit"] == 6


def test_hit_needs_every_round_at_the_target_and_the_gate():
    assert s.score(_rounds(nv=(540.0,) * 3))["verdict"] == "hit"
    assert s.score(_rounds(nv=(539.0,) * 3))["verdict"] == "miss"
    rs = _rounds(nv=(545.0,) * 3)
    rs["round_2"] = _round(nv=(530.0,) * 3, order="vllm_first")
    r = s.score(rs)
    assert r["verdict"] == "straddles the target"
    assert r["by_order"]["vllm_first"] < r["by_order"]["nanoserve_first"]


def test_a_wrong_engine_cannot_hit():
    bad = dict(TEXT)
    for k in range(s.PROMPTS - s.GATE_IDENTICAL + 1):
        bad[k] = TEXT[k][:100] + "y" * 500
    r = s.score(_rounds(nv=(700.0,) * 3, nv_texts=bad))
    assert r["gate_ok"] is False and r["verdict"] == "miss"
    # the prefix test alone also fails it
    early = {k: ("z" + v if k < 3 else v) for k, v in TEXT.items()}
    g = s.gate(early, TEXT)
    assert g["prefix_equal"] == s.PROMPTS - 3 and not g["ok"]
    assert s.gate(TEXT, TEXT)["ok"]


def test_an_invalid_or_missing_round_is_not_called():
    rs = _rounds()
    del rs["round_4"]
    assert s.score(rs)["verdict"] == "not called"
    rs = _rounds()
    rs["round_3"] = copy.deepcopy(rs["round_3"])
    rs["round_3"]["cells"][0]["runs"][1]["errors"] = 1
    assert s.score(rs)["verdict"] == "not called"
    rs = _rounds()
    rs["round_1"]["cells"][1]["runs"].pop()
    assert s.score(rs)["verdict"] == "not called"
    rs = _rounds()
    rs["round_2"]["complete"] = False
    assert s.score(rs)["verdict"] == "not called"


def test_the_spread_item_reads_every_cell():
    r = s.score(_rounds(vl=(560.0, 600.0, 620.0)))
    assert r["max_run_spread_pct"] == pytest.approx(100 * 60 / 593.333, rel=1e-3)
    assert r["items"]["6_run_spread_at_most_5pct"] is False


def test_the_rehearsal_as_committed():
    """The numbers the prediction quotes from the unscored rehearsal."""
    a = json.loads((REH / "round_a.json").read_text())
    b = json.loads((REH / "round_b.json").read_text())
    tok = {}
    for name, d in (("a", a), ("b", b)):
        for c in d["cells"]:
            tok[name, s.arm(c["server"])] = [r["tokens_per_s"] for r in c["runs"]]
            assert all(r["errors"] == 0 for r in c["runs"])
    # vLLM's first timed run pays a one-time cost the second does not
    for k in "ab":
        v = tok[k, s.VL]
        assert v[0] < 0.92 * v[1]
        n = tok[k, s.NV]
        assert abs(n[0] - n[1]) / n[1] < 0.025
    # second runs only: nanoserve over vLLM
    steady = [tok[k, s.NV][1] / tok[k, s.VL][1] for k in "ab"]
    assert [round(x, 3) for x in steady] == [0.861, 0.854]
    # with both runs, as the rehearsal measured them
    both = [sum(tok[k, s.NV]) / sum(tok[k, s.VL]) for k in "ab"]
    assert [round(x, 3) for x in both] == [0.901, 0.902]
    g = [
        s.gate(
            s.first_texts(next(c for c in d["cells"] if s.arm(c["server"]) == s.NV)),
            s.first_texts(next(c for c in d["cells"] if s.arm(c["server"]) == s.VL)),
        )
        for d in (a, b)
    ]
    assert [(x["identical"], x["prefix_equal"]) for x in g] == [(29, 32), (30, 32)]
    setup = json.loads((REH / "setup.result.json").read_text())
    assert setup["vllm"] == "0.34.0" and setup["revision_in_path"]
    assert json.loads((REH / "tests.result.json").read_text())["last"].startswith(
        "52 passed"
    )


# --- pinned before the session (docs/tp7b_vllm.md, the addendum) -----------

FROZEN_SHA256 = {
    # the scorer and the session script as 49c4cd6d added them; the session
    # runs at a later head whose copies must be these bytes
    "bench/tp7b_vllm_summary.py": "d5ca1f6241191774dc890ed8a75e78fe15798bd2bc64639d02630a7b4cc76728",
    "scripts/kaggle_tp7b_vllm.py": "b0d871cbdfe3c8aaf923a1fe6de3a24f56ffccdb7161216753a0efb47329f45a",
}


def test_the_scorer_and_the_script_are_the_frozen_bytes():
    import hashlib

    for path, digest in FROZEN_SHA256.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path


def test_the_scorers_constants_are_the_predictions():
    assert s.TARGET == 0.90 and s.RATIO_BAND == (0.83, 0.89)
    assert (s.GATE_IDENTICAL, s.GATE_PREFIX, s.PREFIX_CHARS) == (24, 30, 64)
    assert (s.PROMPTS, s.RUNS, s.REQUESTS, s.MAX_TOKENS) == (32, 3, 64, 128)
    assert s.SPREAD_MAX_PCT == 5.0
    doc = (ROOT / "docs" / "tp7b_vllm.md").read_text()
    for words in (
        "| 2 | median R_k over the four rounds | 0.83 to 0.89 |",
        "each 0.83 to 0.89",
        "at least 24 of 32 give the same text",
        "at least 30 of 32 share their first 64 characters",
        "every R_k is at least 0.90",
        "at most 5% in every cell",
    ):
        assert words in doc, words


def _with_ratios(ratios):
    """Rounds whose R_k are ratios (vLLM at 1000 tok/s)."""
    return {
        k: _round(nv=(1000 * r,) * 3, vl=(1000.0,) * 3, order=o)
        for (k, o), r in zip(s.ROUNDS.items(), ratios)
    }


def test_item_2_is_the_median_and_item_3_each_order():
    # rounds 1 and 3 run nanoserve first, 2 and 4 vLLM first
    r = s.score(_with_ratios([0.70, 0.86, 0.86, 0.86]))
    assert r["ratio_median"] == pytest.approx(0.86)
    assert r["items"]["2_median_ratio_in_band"] is True  # the mean, 0.82, is not
    assert r["by_order"]["nanoserve_first"] == pytest.approx(0.78)
    assert r["items"]["3_each_order_in_band"] is False
    r = s.score(_with_ratios([0.86, 0.86, 0.86, 0.86]))
    assert r["items"]["2_median_ratio_in_band"] and r["items"]["3_each_order_in_band"]


def test_the_band_edges():
    for x, inside in ((0.825, False), (0.835, True), (0.885, True), (0.895, False)):
        r = s.score(_with_ratios([x] * 4))
        assert r["items"]["2_median_ratio_in_band"] is inside, x
        assert r["items"]["3_each_order_in_band"] is inside, x


def test_a_round_with_more_runs_or_a_short_run_is_not_valid():
    rs = _rounds()
    rs["round_1"]["cells"][0]["runs"].append(rs["round_1"]["cells"][0]["runs"][-1])
    assert s.score(rs)["verdict"] == "not called"
    rs = _rounds()
    rs["round_4"]["cells"][1]["runs"][2]["completion_tokens"] -= 1
    assert s.score(rs)["verdict"] == "not called"
    assert s.score(_rounds())["called"]


def test_the_gate_is_read_in_every_round():
    for k in s.ROUNDS:
        bad = {n: ("w" + t if n < 10 else t) for n, t in TEXT.items()}
        rs = _rounds(nv=(700.0,) * 3)
        rs[k] = _round(nv=(700.0,) * 3, nv_texts=bad, order=s.ROUNDS[k])
        r = s.score(rs)
        assert r["rounds"][k]["gate"]["ok"] is False
        assert r["gate_ok"] is False and r["verdict"] == "miss", k


def _split(n_late=0, n_early=0, at=None):
    """Texts where n_late prompts differ after `at` characters (default
    after 100) and n_early differ from the first character."""
    t = dict(TEXT)
    for k in range(n_late):
        cut = 100 if at is None else at
        t[k] = TEXT[k][:cut] + "#" * (len(TEXT[k]) - cut)
    for k in range(n_late, n_late + n_early):
        t[k] = "#" + TEXT[k][1:]
    return t


def test_the_gate_thresholds():
    # 24 identical passes, 23 fails
    assert s.gate(_split(n_late=8), TEXT)["ok"]
    assert not s.gate(_split(n_late=9), TEXT)["ok"]
    # 30 sharing the prefix passes, 29 fails (the rest identical)
    assert s.gate(_split(n_early=2), TEXT)["ok"]
    assert not s.gate(_split(n_early=3), TEXT)["ok"]
    # a split at character 64 keeps the prefix; at 63 it does not
    assert s.gate(_split(n_late=8, at=64), TEXT)["prefix_equal"] == 32
    g = s.gate(_split(n_late=3, at=63), TEXT)
    assert g["prefix_equal"] == 29 and not g["ok"]


def test_the_gate_needs_all_32_prompts():
    short = {k: v for k, v in TEXT.items() if k != 5}
    g = s.gate(short, TEXT)
    assert g["prompts"] == 31 and g["identical"] == 31 and not g["ok"]


def test_cap_reads_the_session_left(monkeypatch):
    import time

    monkeypatch.setattr(sc, "T0", time.time() - sc.SESSION_S + 100)
    assert 95 <= sc.cap("round_1") <= 100
    monkeypatch.setattr(sc, "T0", time.time())
    assert sc.cap("round_1") == sc.CAPS_S["round_1"] == 1080
    monkeypatch.setattr(sc, "T0", time.time() - sc.SESSION_S - 10)
    assert sc.cap("tests") == 1.0


def test_the_session_scripts_pins_and_setup_check():
    src = (ROOT / "scripts" / "kaggle_tp7b_vllm.py").read_text()
    assert sc.VLLM_VERSION == "0.34.0"
    assert "vllm=={VLLM_VERSION}" in src
    assert "if any(rc.values()) or REVISION not in model_path:" in src
    assert sc.ENGINE == "paged_fused_graph_compiled"
    assert sc.ENV == {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": "3"}
    assert sc.MODEL_ID == "Qwen/Qwen2.5-7B-Instruct"
    assert sc.REVISION == "a09a35458c702b33eeacc393d103063234e8bc28"


def test_item_2_is_the_true_median_of_four():
    # median 0.85 (in the band); the lower middle value, 0.82, is not
    r = s.score(_with_ratios([0.80, 0.82, 0.88, 0.90]))
    assert r["ratio_median"] == pytest.approx(0.85)
    assert r["items"]["2_median_ratio_in_band"] is True


def test_item_3_reads_the_vllm_first_order_too():
    # nanoserve-first rounds (1, 3) in the band, vLLM-first (2, 4) not
    r = s.score(_with_ratios([0.86, 0.70, 0.86, 0.86]))
    assert r["by_order"]["nanoserve_first"] == pytest.approx(0.86)
    assert r["by_order"]["vllm_first"] == pytest.approx(0.78)
    assert r["items"]["3_each_order_in_band"] is False


# --- the outcome (docs/tp7b_vllm.md, "The outcome (2026-12-23)") ------------

SESSION = ROOT / "results" / "tp7b_vllm" / "session"
DISPATCH = "981cf06dc8cb9e1a0c47f98cb4137fd1fcda76b0"


def test_the_committed_summary_is_the_scorers_output_on_the_session():
    want = json.loads((ROOT / "results" / "tp7b_vllm" / "summary.json").read_text())
    got = json.loads(json.dumps(s.score(*s.load_dir(str(SESSION)))))
    assert got == want


def test_the_outcome_as_scored():
    d = json.loads((ROOT / "results" / "tp7b_vllm" / "summary.json").read_text())
    assert d["called"] and d["verdict"] == "straddles the target"
    assert {k: round(v, 3) for k, v in d["ratios"].items()} == {
        "round_1": 0.923,
        "round_2": 0.891,
        "round_3": 0.875,
        "round_4": 0.872,
    }
    assert round(d["ratio_median"], 3) == 0.883
    assert {k: round(v, 3) for k, v in d["by_order"].items()} == {
        "nanoserve_first": 0.899,
        "vllm_first": 0.882,
    }
    assert d["items"] == {
        "1_row_missed": False,
        "2_median_ratio_in_band": True,
        "3_each_order_in_band": False,
        "4_gate_passes_every_round": True,
        "5_nanoserve_tpot_above_vllm_every_round": True,
        "6_run_spread_at_most_5pct": False,
    }
    assert d["items_hit"] == 3 and d["tests_ok"] is True
    ident = [v["gate"]["identical"] for v in d["rounds"].values()]
    pre = [v["gate"]["prefix_equal"] for v in d["rounds"].values()]
    assert ident == [27, 27, 27, 28] and pre == [32, 31, 32, 31]


def test_the_addendums_hand_checks():
    setup = json.loads((SESSION / "setup.result.json").read_text())
    assert setup["sha"] == setup["sha_pinned"] == DISPATCH and setup["dirty"] == ""
    assert setup["vllm"] == "0.34.0" and setup["gpus"] == "2"
    assert setup["revision_in_path"] and sc.REVISION in setup["model_path"]
    assert all(v == 0 for k, v in setup.items() if k.startswith("rc_"))
    for k in s.ROUNDS:
        d = json.loads((SESSION / f"{k}.json").read_text())
        for c in d["cells"]:
            cmd = c["cmd"]
            if s.arm(c["server"]) == s.NV:
                assert cmd[cmd.index("--tp") + 1] == "2"
                assert cmd[cmd.index("--engine") + 1] == sc.ENGINE
                assert cmd[cmd.index("--num-blocks") + 1] == "576"
                assert "--prefix-cache" not in cmd
            else:
                assert s.arm(c["server"]) == s.VL
                assert cmd[cmd.index("--tensor-parallel-size") + 1] == "2"
                assert cmd[cmd.index("--num-gpu-blocks-override") + 1] == "576"
                assert "--no-enable-prefix-caching" in cmd


def test_the_doc_quotes_the_session():
    doc = (ROOT / "docs" / "tp7b_vllm.md").read_text()
    out = doc[doc.index("## The outcome (2026-12-23)") :]
    d = json.loads((ROOT / "results" / "tp7b_vllm" / "summary.json").read_text())
    for k, v in d["rounds"].items():
        n = k[-1]
        nv = ", ".join(f"{x:.1f}" for x in v["nanoserve"]["tok_s"])
        vl = ", ".join(f"{x:.1f}" for x in v["vllm"]["tok_s"])
        assert f"| {n} | " in out and nv in out and vl in out, k
        assert f"| {v['ratio']:.3f} |" in out
    runs = {
        a: [x for v in d["rounds"].values() for x in v[a]["tok_s"]]
        for a in ("nanoserve", "vllm")
    }
    first = [v["vllm"]["tok_s"][0] for v in d["rounds"].values()]
    slowest = [min(v["vllm"]["tok_s"]) for v in d["rounds"].values()]
    assert all(
        v["vllm"]["tok_s"][0] == max(v["vllm"]["tok_s"]) for v in d["rounds"].values()
    )
    assert f"{min(first):.1f} to {max(first):.1f} tok/s" in out
    assert f"{min(slowest):.1f} to {max(slowest):.1f} for the slowest" in out
    r1 = d["rounds"]["round_1"]["nanoserve"]["tok_s"]
    rest = [
        x
        for k, v in d["rounds"].items()
        if k != "round_1"
        for x in v["nanoserve"]["tok_s"]
    ]
    assert min(r1) > max(rest)
    assert f"({min(r1):.1f} to {max(r1):.1f} tok/s)" in out
    assert f"{min(rest):.1f} to {max(rest):.1f}" in out
    assert min(runs["nanoserve"]) == min(rest)
    sp = {
        a: [v[a]["spread_pct"] for v in d["rounds"].values()]
        for a in ("nanoserve", "vllm")
    }
    assert (
        f"nanoserve {min(sp['nanoserve']):.1f}% to {max(sp['nanoserve']):.1f}%" in out
    )
    assert f"vLLM {min(sp['vllm']):.1f}% to {max(sp['vllm']):.1f}%" in out
    tp = {
        a: [v[a]["tpot_p50_ms"] for v in d["rounds"].values()]
        for a in ("nanoserve", "vllm")
    }
    assert (
        f"{min(tp['nanoserve']):.1f} to {max(tp['nanoserve']):.1f} ms against "
        f"{min(tp['vllm']):.1f} to {max(tp['vllm']):.1f} ms"
    ) in out


def _runs(path):
    for k in sorted(path.glob("round_*.json")):
        if k.name.endswith(".result.json"):
            continue
        for c in json.loads(k.read_text())["cells"]:
            for r in c["runs"]:
                yield s.arm(c["server"]), r


def test_the_doc_quotes_the_gpu_logs_and_the_rehearsal():
    import re
    import statistics

    doc = " ".join((ROOT / "docs" / "tp7b_vllm.md").read_text().split())
    out = doc[
        doc.index("## The outcome (2026-12-23)") : doc.index(
            "## Corrections to the outcome"
        )
    ]
    fix = doc[doc.index("## Corrections to the outcome") :]
    runs = list(_runs(SESSION))
    reh = list(_runs(REH))
    assert len(runs) == 24 and len(reh) == 8
    g = [r["gpu_during"] for _, r in runs]
    assert all(x["throttle_seen"] == ["sw_power_cap"] for x in g)
    pw = [x["power_w_mean"] for x in g]
    clk = [r["gpu_during"]["sm_mhz_mean"] for a, r in runs if a == s.VL]
    for text in (out, fix):
        assert f"{min(pw):.1f} to {max(pw):.1f} W" in text
    assert f"between {min(clk):,.0f} and {max(clk):,.0f} MHz" in out
    assert f"{min(clk):,.0f} to {max(clk):,.0f} MHz" in fix
    # TPOT ranges and means against the rehearsal
    tp = {a: [r["tpot_p50_ms"] for b, r in runs if b == a] for a in (s.NV, s.VL)}
    th = {a: [r["tpot_p50_ms"] for b, r in reh if b == a] for a in (s.NV, s.VL)}
    assert (
        f"{min(tp[s.VL]):.1f} to {max(tp[s.VL]):.1f} ms against {min(th[s.VL]):.1f} to {max(th[s.VL]):.1f}"
        in out
    )
    assert (
        f"{min(tp[s.NV]):.1f} to {max(tp[s.NV]):.1f} ms against {min(th[s.NV]):.1f} to {max(th[s.NV]):.1f}"
        in out
    )
    for a, more in ((s.NV, "+3.4%"), (s.VL, "+8.2%")):
        m, h = statistics.fmean(tp[a]), statistics.fmean(th[a])
        assert (
            f"{m:.2f} ms against {h:.2f}" in fix
            or f"{m:.2f} ms against the rehearsal's {h:.2f}" in fix
        )
        assert f"{100 * (m / h - 1):+.1f}%" == more and more in fix
    assert min(tp[s.VL]) > max(th[s.VL])
    assert (
        f"all {len(tp[s.VL])} of its session runs were slower than all "
        f"{len(th[s.VL])} of its rehearsal runs"
    ) in fix
    assert min(tp[s.NV]) < min(th[s.NV])
    fastest = max((r for a, r in runs if a == s.NV), key=lambda r: r["tokens_per_s"])
    assert (
        f"{fastest['tpot_p50_ms']:.1f} ms, {fastest['tokens_per_s']:.1f} tok/s" in fix
    )
    # prose figures
    d = json.loads((ROOT / "results" / "tp7b_vllm" / "summary.json").read_text())
    assert (
        f"the median is {d['ratio_median']:.3f}, and the range is {d['ratio_min']:.3f} to {d['ratio_max']:.3f}"
        in out
    )
    short = min(v["gate"]["min_prefix_chars"] for v in d["rounds"].values())
    assert f"part after {short} characters" in out
    log = (SESSION / "kernel.log").read_text()
    secs = max(float(x) for x in re.findall(r'"time":([0-9.]+)', log))
    assert f"({secs:,.0f} s)" in out
    assert (
        "7.16 GiB" in fix
        and "Model loading took 7.16 GiB"
        in (SESSION / "logs" / "round_1" / "vllm_tp_nopc_c32.log").read_text()
    )
    assert f"15.2 GB is {15.2e9 / 2**30:.1f} GiB" in fix
