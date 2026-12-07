"""bench/ttft_summary.py on synthetic compare files: warm TTFT drops
each file's run 0, first sight is run 0 past the warmup prompts, and the gap
and the throughput ratio come out of the same runs."""

from __future__ import annotations

import json
import os

import pytest

from bench import ttft_summary as tcs


def _run(ttft_ms: list[float], tok_s: float, warmup: int = 2) -> dict:
    return {
        "tokens_per_s": tok_s,
        "errors": 0,
        "samples": [
            {
                "prompt_id": i,
                "t_send": 10.0,
                "t_first": 10.0 + t / 1e3,
                "text_sha": f"p{i}",
            }
            for i, t in enumerate(ttft_ms)
        ],
    }


def _file(order: list[str], warmup: int = 2) -> dict:
    cells = []
    for server in order:
        ns = server.startswith("nanoserve")
        base = 60.0 if ns else 90.0
        for c in (1, 4):
            cells.append(
                {
                    "server": server,
                    "concurrency": c,
                    "runs": [
                        _run([base + 50] * 2 + [base + 10] * 2, 100.0),  # run 0
                        _run([base] * 4, 200.0 if ns else 210.0),
                        _run([base + 2] * 4, 204.0 if ns else 206.0),
                    ],
                }
            )
    return {
        "args": {"warmup": warmup},
        "environment": {"git": "fad1652"},
        "cells": cells,
    }


def test_warm_and_first_sight_ttft_and_the_gap(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    ns, vl = "nanoserve/spec_graph+earliest2-6", "vllm/cuda+ngram-nopc"
    for name, order in (
        ("nopc_vllm_first", [vl, ns]),
        ("nopc_nanoserve_first", [ns, vl]),
    ):
        (res / f"ttft_t4_colab_{name}.json").write_text(json.dumps(_file(order)))
    (res / "ttft_t4_colab_env.json").write_text(
        json.dumps({"platform": "colab", "gpu": {"gpus": ["Tesla T4"]}, "run": {}})
    )
    s = tcs.build("colab", str(tmp_path))
    assert s["platform"] == "colab" and s["gpu"] == ["Tesla T4"]
    c1 = s["served"]["c1"]
    assert c1["nanoserve"]["ttft_ms_warm_mean"] == pytest.approx(
        61.0
    )  # runs 1 and 2 only
    assert c1["vllm_nopc"]["ttft_ms_warm_mean"] == pytest.approx(91.0)
    assert c1["nanoserve"]["ttft_ms_first_sight_run0"] == pytest.approx(
        70.0
    )  # prompts 2, 3 of run 0
    assert c1["nanoserve"]["first_sight_requests"] == 4  # 2 per file
    assert c1["ttft_warm_gap_ms_vllm_nopc_minus_fix"] == pytest.approx(30.0)
    assert abs(c1["tok_s_fix_over_vllm_nopc"] - 202.0 / 208.0) < 1e-12
    assert c1["nanoserve"]["warm_runs"] == 4
    assert c1["vllm_pc"] is None and c1["nanoserve_base"] is None
    # warm runs over the first-sight prompts (ids 2, 3): one prompt set
    assert c1["nanoserve"]["ttft_ms_warm_same_prompts"] == pytest.approx(61.0)
    assert s["scored"]["within_predicted_range"] is True
    assert s["outputs"]["prompts_with_more_than_one_text"] == 0
    assert s["split_digest"] == {"fix": None} and os.path.basename(str(tmp_path))


def test_kaggle_layout_separates_both_vllm_arms_and_the_base(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    ns, nopc, pc = (
        "nanoserve/spec_graph+earliest2-6",
        "vllm/cuda+ngram-nopc",
        "vllm/cuda+ngram",
    )
    first = _file([pc, nopc, ns])
    for cell in first["cells"]:  # the cached arm answers faster
        if cell["server"] == pc:
            for r in cell["runs"]:
                for s in r["samples"]:
                    s["t_first"] = s["t_send"] + 0.045
    (res / "ttft_t4_vllm_first.json").write_text(json.dumps(first))
    (res / "ttft_t4_nanoserve_first.json").write_text(json.dumps(_file([ns, nopc, pc])))
    base = _file([ns])
    for cell in base["cells"]:
        for r in cell["runs"]:
            for s in r["samples"]:
                s["t_first"] += 0.010  # the base is 10 ms slower
    for n in ("base_1", "base_2"):
        (res / f"ttft_t4_{n}.json").write_text(json.dumps(base))
    s = tcs.build("kaggle", str(tmp_path))
    c1 = s["served"]["c1"]
    assert c1["vllm_nopc"]["server"] == nopc and c1["vllm_pc"]["server"] == pc
    assert c1["ttft_warm_gap_ms_vllm_nopc_minus_fix"] == pytest.approx(30.0)
    assert c1["ttft_warm_gap_ms_nanoserve_base_minus_fix"] == pytest.approx(10.0)
    assert c1["vllm_pc"]["files"] == ["ttft_t4_nanoserve_first", "ttft_t4_vllm_first"]
    assert c1["nanoserve_base"]["files"] == ["ttft_t4_base_1", "ttft_t4_base_2"]
    assert s["platform"] == "kaggle" and s["gpu"] is None


def _committed_kaggle() -> dict:
    with open(os.path.join(tcs.ROOT, "results", "ttft_t4_kaggle_summary.json")) as f:
        return json.load(f)


def test_committed_kaggle_summary_matches_a_rebuild():
    assert json.loads(json.dumps(tcs.build("kaggle"))) == _committed_kaggle()


def test_the_readme_ttft_claims_hold_in_the_kaggle_run():
    s = _committed_kaggle()
    assert s["commit"] == {
        "ttft_t4_vllm_first": "fad1652",
        "ttft_t4_nanoserve_first": "fad1652",
        "ttft_t4_base_1": "09cb0bb",
        "ttft_t4_base_2": "09cb0bb",
    }
    assert s["outputs"] == {"prompts": 32, "prompts_with_more_than_one_text": 0}
    for c in ("c1", "c4"):
        row = s["served"][c]
        for k in ("nanoserve", "vllm_nopc", "vllm_pc", "nanoserve_base"):
            assert row[k]["errors"] == 0 and row[k]["warm_runs"] == 4
        # the fix answers first against vLLM without its cache and the base
        assert row["ttft_warm_gap_ms_vllm_nopc_minus_fix"] > 20
        assert row["ttft_warm_gap_ms_nanoserve_base_minus_fix"] > 5
        # vLLM with its cache answers repeated prompts first
        assert row["ttft_warm_gap_ms_vllm_pc_minus_fix"] < -20
        # vLLM without its cache: repeats no faster than first sight
        v = row["vllm_nopc"]
        assert v["ttft_ms_warm_same_prompts"] > 0.95 * v["ttft_ms_first_sight_run0"]
        # nanoserve has no cache: flat on the same prompt set (PR 17's check)
        ns = row["nanoserve"]
        assert (
            abs(ns["ttft_ms_warm_same_prompts"] / ns["ttft_ms_first_sight_run0"] - 1)
            < 0.05
        )
    # the prediction missed, and the README says so
    assert s["scored"]["within_predicted_range"] is False
    d = s["split_digest"]
    assert d["base"]["encode_calls"] == [3] and d["fix"]["encode_calls"] == [1]
    assert d["fix"]["forward_keep_all_minus_keep_last_ms_workload"] < 5
