"""Attention v2's T4 summary is rebuilt from the committed raw results, and
the negative result the README states holds in them."""

from __future__ import annotations

import json
import math
import os

from bench import attnv2_summary as s2


def _committed() -> dict:
    with open(os.path.join(s2.ROOT, "results", "attnv2_t4_summary.json")) as f:
        return json.load(f)


def _close(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def test_committed_summary_matches_a_rebuild():
    assert _close(s2.build(), _committed())


def test_the_flag_was_on_and_off_where_the_files_say():
    s = _committed()
    assert s["commit"] == "c79b7f7"
    assert s["flag_by_file"] == {
        "vllm_first": "1",
        "off_1": "0",
        "off_2": "0",
        "nanoserve_first": "1",
    }


def test_the_kernel_is_correct_but_slower_everywhere():
    s = _committed()
    assert s["spec_check_divergences"] == 0
    assert s["outputs"]["prompts_with_more_than_one_text"] == 0
    assert s["outputs"]["errors"] == 0
    for m in s["microbench"]:
        assert m["max_abs_diff_vs_per_row"]["verify"] < 1e-3
        assert m["verify_over_per_row"] > 1.5  # slower in every cell
    for B in ("B1", "B4"):
        assert s["offline_step_ms"]["on"][B] > s["offline_step_ms"]["off"][B]
    for c in ("c1", "c4"):
        assert s["served"][c]["every_on_run_below_every_off_run"]
