"""The 7B two-GPU rehearsal script (scripts/kaggle_tp7b_rehearsal.py), read
and its pure helpers run without a GPU."""

from __future__ import annotations

import importlib.util
import pathlib
import shlex

from bench import compare

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "kaggle_tp7b_rehearsal", ROOT / "scripts" / "kaggle_tp7b_rehearsal.py"
)
rh = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rh)


def test_both_orders_run_the_two_arms():
    assert set(rh.ROUNDS) == {"round_a", "round_b"}
    a, b = (rh.ROUNDS[k].split() for k in ("round_a", "round_b"))
    assert a == ["nanoserve_default_tp", "vllm_tp_nopc"] == b[::-1]
    for s in a:
        assert s in compare.SERVERS


def test_the_ab_args_parse_and_keep_texts():
    argv = ["--servers", *rh.ROUNDS["round_a"].split(), *shlex.split(rh.AB_ARGS)]
    a = compare.parse_args(argv + ["--engine", rh.ENGINE, "--model", "m"])
    assert a.save_texts and a.tp == 2 and a.concurrency == [32]
    assert a.workload == "short" and a.max_tokens == 128 and a.runs == 2
    assert rh.ENV == {"NANOSERVE_GRAPH_PREFILL": "1", "NANOSERVE_FUSED_ATTN": "3"}


def test_the_session_and_its_caps():
    assert rh.SESSION_S <= 0.6 * 3600
    assert set(rh.CAPS_S) == {"tests", *rh.ROUNDS}
    assert "-rfEs" in rh.TESTS and "tests/test_int8_gemv.py" in rh.TESTS
    assert rh.VLLM_VERSION == "0.34.0"
    assert len(rh.REVISION) == 40


def test_texts_take_the_first_run_and_agree_counts_the_common_prefix():
    def cell(server, texts):
        return {
            "server": server,
            "runs": [
                {"samples": [{"prompt_id": i, "text": t} for i, t in texts]},
                {"samples": [{"prompt_id": 0, "text": "later run"}]},
            ],
        }

    d = {
        "cells": [
            cell("a", [(0, "abcdef" * 20), (1, "xyz"), (0, "second ask")]),
            cell("b", [(0, "abcdef" * 20), (1, "xyq"), (2, "only b")]),
        ]
    }
    t = rh.texts(d)
    assert t["a"] == {0: "abcdef" * 20, 1: "xyz"}
    g = rh.agree(t["a"], t["b"])
    assert g == {
        "prompts": 2,
        "identical": 1,
        "prefix_chars": [120, 2],
        "first_64_equal": 1,
    }
