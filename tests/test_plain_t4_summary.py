"""The plain-greedy vLLM rerun's summary is rebuilt from the committed raw
results, its helpers do what they say, and the facts the README states about
the run hold in the files."""

from __future__ import annotations

import json
import math
import os

from bench import plain_t4_summary as ps


def _committed() -> dict:
    with open(os.path.join(ps.ROOT, "results", "plain_t4_summary.json")) as f:
        return json.load(f)


def _close(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def _run(tps, texts, temp=50.0):
    return {
        "tokens_per_s": tps,
        "ttft_p50_ms": 10.0,
        "tpot_p50_ms": 1.0,
        "errors": 0,
        "gpu": {"temp_c": temp},
        "samples": [
            {"prompt_id": i, "text_sha": t, "error": None} for i, t in enumerate(texts)
        ],
    }


def test_committed_summary_matches_a_rebuild():
    assert _close(ps.build(), _committed())


def test_main_writes_what_build_returns(tmp_path):
    out = tmp_path / "s.json"
    ps.main(["--out", str(out)])
    text = out.read_text()
    assert text.endswith("}\n")
    assert _close(json.loads(text), ps.build())


def test_apart_is_the_min_max_rule():
    a = {"min": 10.0, "max": 12.0}
    assert ps.apart(a, {"min": 12.5, "max": 13.0})
    assert ps.apart({"min": 12.5, "max": 13.0}, a)
    assert not ps.apart(a, {"min": 12.0, "max": 13.0})  # touching overlaps
    assert not ps.apart(a, {"min": 9.0, "max": 10.5})


def test_stats_splits_the_first_run_from_the_rest():
    cell = {"runs": [_run(10.0, [], 40), _run(20.0, [], 60), _run(30.0, [], 50)]}
    s = ps.stats(cell)
    assert (s["mean"], s["min"], s["max"]) == (20.0, 10.0, 30.0)
    assert s["spread_pct"] == 100.0
    assert (s["first_run"], s["later_mean"], s["last_run"]) == (10.0, 25.0, 30.0)
    assert s["sm_mhz"] == [None]
    assert (s["temp_c_first"], s["temp_c_max"]) == (40, 60)
    assert ps.stats({"runs": [_run(5.0, [])]})["later_mean"] is None


def test_missing_lists_asked_cells_without_runs():
    d = {
        "args": {"servers": ["vllm", "nanoserve"], "concurrency": [1, 32]},
        "cells": [
            {"server": "vllm/cuda", "concurrency": 1, "runs": [_run(1.0, [])]},
            {"server": "vllm/cuda", "concurrency": 32, "runs": [_run(1.0, [])]},
            {
                "server": "nanoserve/paged_fused_graph_compiled",
                "concurrency": 1,
                "runs": [_run(1.0, [])],
            },
            {
                "server": "nanoserve/paged_fused_graph_compiled",
                "concurrency": 32,
                "runs": [],
            },
        ],
    }
    assert ps.missing(d) == [["nanoserve", 32]]


def test_same_text_counts_only_prompts_stable_on_both_sides():
    a = {"runs": [_run(1, ["x", "y", "z"]), _run(1, ["x", "y", "w"])]}
    b = {"runs": [_run(1, ["x", "q", "z"]), _run(1, ["x", "q", "z"])]}
    # prompt 2 varies on a, so only prompts 0 and 1 count; 0 is equal
    assert ps.same_text(a, b) == {"stable_both": 2, "equal": 1}


def test_probe_match_needs_every_run_to_give_that_text():
    rows = [
        {"prompt_id": 0, "plain_sha": "p0", "penalty_sha": "q0"},
        {"prompt_id": 1, "plain_sha": "p1", "penalty_sha": "q1"},
        {"prompt_id": 2, "plain_sha": "p2", "penalty_sha": "q2"},
    ]
    cell = {"runs": [_run(1, ["p0", "q1", "p2"]), _run(1, ["p0", "q1", "x"])]}
    assert ps.probe_match(cell, rows) == {
        "prompts": 3,
        "plain": 1,
        "penalty": 1,
        "neither": [2],
    }


def test_the_session_and_its_one_missing_cell():
    s = _committed()
    assert s["session"]["git"] == "6ce6717"
    assert s["session"]["vllm"] == "0.34.0"
    assert s["session"]["gpu"].startswith("Tesla T4")
    # the vLLM-first short part hit its cap before nanoserve's c32 cell
    assert {k: v for k, v in s["missing"].items() if v} == {
        "short_vllm_first": [["nanoserve", 32]]
    }
    with open(os.path.join(ps.ROOT, "results", "plain_t4_session.json")) as f:
        sess = json.load(f)
    assert sess["rc"]["short_vllm_first"] == 124
    assert sess["nproc"] == 4
    assert sess["sha"].startswith(s["session"]["git"])


def test_the_penalty_and_the_text_on_the_gpu():
    s = _committed()
    for o in ps.ORDERS:
        p = s["probe_c1"][o]
        # with the flag, vLLM never returns the penalised text; the old
        # launch returns it on 7 of 8, the 8th being the near-tie prompt 5
        assert p["vllm"]["penalty"] == 0
        assert p["vllm_genconfig"]["penalty"] == 7
        assert p["vllm_genconfig"]["neither"] == [5]
        assert p["nanoserve"]["penalty"] == 0
        # nanoserve and plain vLLM agree on 7 of 8, all but prompt 5
        st = s["same_text"]["short"]["nanoserve"]["1"][o]
        assert st == {"stable_both": 8, "equal": 7}
        # the penalised launch shares no text with plain vLLM at any c
        for c, by_o in s["same_text"]["short"]["vllm_genconfig"].items():
            assert by_o[o]["equal"] == 0, c
    # at c 32 the penalty costs vLLM tokens/s in both orders, ranges apart
    for o in ps.ORDERS:
        assert s["penalty_cost_pct"]["32"][o] > 0
        assert s["vs_reference"]["short"]["vllm_genconfig"]["32"][o]["apart"]


def test_where_nanoserve_stands_against_plain_vllm():
    v = _committed()["vs_reference"]
    for o in ps.ORDERS:
        # short prompts: behind at every concurrency, ranges apart
        for c in ("1", "8"):
            r = v["short"]["nanoserve"][c][o]
            assert r["ratio"] < 1 and r["apart"]
        # shared prefix with the cache: ahead at 32, behind at 8, apart
        assert v["shared"]["nanoserve_prefix"]["32"][o]["ratio"] > 1
        assert v["shared"]["nanoserve_prefix"]["32"][o]["apart"]
        assert v["shared"]["nanoserve_prefix"]["8"][o]["ratio"] < 1
    # grounded-edit c1: apart one way, overlapping the other; whichever
    # server ran first in the part is the one ahead
    p = v["parity"]["nanoserve_spec"]["1"]
    assert p["nanoserve_first"]["apart"] and not p["vllm_first"]["apart"]
    assert _committed()["parity_c1_ahead"] == {
        "vllm_first": "vllm_ngram",
        "nanoserve_first": "nanoserve_spec",
    }


def test_the_clock_is_read_at_idle_and_the_card_warms():
    s = _committed()["cells"]
    clocks = {
        v
        for w in s.values()
        for by_o in w.values()
        for by_c in by_o.values()
        for x in by_c.values()
        for v in x["sm_mhz"]
    }
    # one value everywhere: the idle clock, so it says nothing of throttling
    assert clocks == {585.0}
    for o in ps.ORDERS:
        for srv in ("vllm_ngram", "nanoserve_spec"):
            x = s["parity"][o][srv]["1"]
            assert x["temp_c_max"] > x["temp_c_first"]
            assert x["last_run"] < x["max"]
