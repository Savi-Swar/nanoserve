"""The stepsplit summary is rebuilt from the committed raw results, and the
facts the README states about the run hold in them."""

from __future__ import annotations

import json
import math
import os

from bench import stepsplit_summary as ss


def _committed() -> dict:
    with open(os.path.join(ss.ROOT, "results", "stepsplit_t4_summary.json")) as f:
        return json.load(f)


def _close(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def test_committed_summary_matches_a_rebuild():
    assert _close(ss.build(), _committed())


def test_the_run_is_a_same_session_before_and_after():
    s = _committed()
    assert s["commits"] == {"fix": "09cb0bb", "base": "ee73a1c"}
    assert s["outputs"] == {
        "prompts": 32,
        "prompts_with_more_than_one_text": 0,
        "errors": 0,
    }
    for c in ("c1", "c4"):
        r = s["served"][c]
        # every fix run beats every control run: the gain is not noise
        assert r["fix"]["tok_s_min"] > r["base"]["tok_s_max"]
        # same drafting policy, so the same verify steps per request
        assert r["fix"]["steps_per_request"] == r["base"]["steps_per_request"]


def test_parity_holds_at_c1_only_and_on_warm_runs_too():
    s = _committed()["served"]
    for c in ("c1", "c4"):
        # vLLM's first run is its slowest in both orders (cold start), so
        # the README also gives second-run ratios
        assert s[c]["vllm_ngram"]["first_run_is_slowest"]
    # c1: the ranges touch, and warm vLLM does not pull ahead
    assert s["c1"]["fix"]["tok_s_min"] <= s["c1"]["vllm_ngram"]["tok_s_max"]
    assert all(1.0 <= r < 1.05 for r in s["c1"]["fix_over_vllm_second_runs"].values())
    # c4: behind a warm vLLM in both orders, not a tie
    assert all(r < 0.97 for r in s["c4"]["fix_over_vllm_second_runs"].values())
    # parity is in throughput only: nanoserve's TTFT is higher on warm runs
    assert (
        s["c1"]["fix"]["ttft_ms_by_run"][1] > s["c1"]["vllm_ngram"]["ttft_ms_by_run"][1]
    )


def test_the_fix_saves_nearly_the_whole_poll_at_c1():
    s = _committed()["served"]["c1"]
    assert 0.2 < s["request_s_saved"] <= 0.25
