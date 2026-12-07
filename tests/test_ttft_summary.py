"""bench/ttft_colab_summary.py on synthetic compare files: warm TTFT drops
each file's run 0, first sight is run 0 past the warmup prompts, and the gap
and the throughput ratio come out of the same runs."""

from __future__ import annotations

import json
import os

import pytest

from bench import ttft_colab_summary as tcs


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
    s = tcs.build(str(tmp_path))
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
    assert c1["ttft_warm_gap_ms"] == pytest.approx(30.0)
    assert abs(c1["tok_s_nanoserve_over_vllm"] - 202.0 / 208.0) < 1e-12
    assert c1["nanoserve"]["warm_runs"] == 4
    assert s["scored"]["within_predicted_range"] is True
    assert s["outputs"]["prompts_with_more_than_one_text"] == 0
    assert s["ttft_split"] is None and os.path.basename(str(tmp_path))
