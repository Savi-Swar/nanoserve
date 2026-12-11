"""docs/mac_demo_defaults.md: the prediction for the Mac demo on main's defaults.
Every pilot figure the doc quotes is recomputed here from the committed
admitprof run, so the prediction rests on the data it names."""

from __future__ import annotations

import json
import os
import re
import statistics

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, "docs", "mac_demo_defaults.md")
CAL = os.path.join(
    ROOT, "results", "mac_demo_defaults", "pilot", "admitprof_mps.json"
)


@pytest.fixture(scope="module")
def doc() -> str:
    with open(DOC) as f:
        return " ".join(f.read().split())


@pytest.fixture(scope="module")
def cal() -> dict:
    with open(CAL) as f:
        return json.load(f)


def bursts(cal: dict, workload: str, c: int, on: bool) -> list[dict]:
    rows = [
        r
        for r in cal["burst"]
        if r["workload"] == workload and r["c"] == c and r["prefill_first"] is on
    ]
    return sorted(rows, key=lambda r: r["rep"])


def test_the_pilot_ran_on_the_demos_settings(cal):
    env, args = cal["environment"], cal["args"]
    assert env["device"] == "mps" and env["engine"] == "paged"
    assert env["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert env["git"] == "77a4243" and env["git_dirty"] is False
    assert env["bench_lock"].split()[2] == "HARD"
    assert args["max_batch"] == 4 and args["concurrency"] == [1, 4]
    assert args["batches"] == [1, 4] and args["reps"] == 5


def test_the_gate_log_records_a_quiet_start():
    with open(os.path.join(os.path.dirname(CAL), "calib_gate.log")) as f:
        lines = f.read().splitlines()
    i = next(n for n, x in enumerate(lines) if "HARD taken" in x)
    before = lines[i - 1]
    assert "ac=1" in before and "hot=[]" in before
    assert float(re.search(r"load1=([\d.]+)", before).group(1)) <= 2.5
    assert "load1=2.13" in before and "02:50:33" in lines[i]
    assert any("admitprof rc=0" in x for x in lines[i:])


def test_step_and_admission_figures(cal, doc):
    s = cal["step_b1"]
    assert (round(s["step_ms_median"], 1), round(s["step_ms_min"], 1)) == (34.5, 33.1)
    assert round(s["step_ms_max"], 1) == 39.1
    assert "34.5 ms median (33.1 to 39.1)" in doc
    miss = {r["B"]: r for r in cal["split"] if r["path"] == "miss"}
    assert round(miss[1]["admit_ms_median"], 1) == 53.8
    assert round(miss[4]["admit_ms_median"], 1) == 77.5
    assert "53.8 ms for 1, 77.5 ms for 4" in doc


def test_burst_figures_at_four(cal, doc):
    off = bursts(cal, "short", 4, False)
    on = bursts(cal, "short", 4, True)
    p_off = [r["ttft_p50_ms"] for r in off]
    p_on = [r["ttft_p50_ms"] for r in on]
    assert round(statistics.median(p_off)) == 159
    assert (round(min(p_off), 1), round(max(p_off), 1)) == (147.9, 544.4)
    assert round(statistics.median(p_on)) == 95
    assert (round(min(p_on), 1), round(max(p_on), 1)) == (89.7, 121.0)
    saved = [a - b for a, b in zip(p_off, p_on)]
    assert round(statistics.median(saved), 1) == 58.4
    assert round(min(saved), 1) == 38.0
    for figure in (
        "rule off: 159 ms median of the 5 bursts (147.9 to 544.4)",
        "rule on: 95 ms median (89.7 to 121.0)",
        "the rule saved 58.4 ms (median), 38.0 ms at the least",
    ):
        assert figure in doc
    splits = [tuple(r["prefills"]) for r in off + on]
    assert splits.count((1, 3)) == 8 and splits.count((2, 2)) == 2
    assert "8 of the 10 bursts were admitted as 1 then 3, and 2 as 2 then 2" in doc
    assert "as 8 of 10 pilot bursts did" in doc
    # with the rule off a decode step ran before the burst was all admitted
    assert all(r["steps_before_full"] == 1 for r in off)
    assert all(r["steps_before_full"] == 0 for r in on)


def test_bursts_of_one_overlap(cal, doc):
    off = [r["ttft_p50_ms"] for r in bursts(cal, "short", 1, False)]
    on = [r["ttft_p50_ms"] for r in bursts(cal, "short", 1, True)]
    assert max(min(off), min(on)) <= min(max(off), max(on))
    assert (round(min(off), 1), round(max(off), 1)) == (45.2, 85.6)
    assert (round(min(on), 1), round(max(on), 1)) == (44.9, 68.6)
    assert "rule off 45.2 to 85.6 ms, on 44.9 to 68.6 ms" in doc


def test_the_prediction_and_rule_are_stated(doc):
    assert "An item holds only if it holds in each order and pooled." in doc
    for n in range(1, 6):
        assert f" {n}. **" in doc
    assert "by 25 to 90 ms" in doc
    assert "## Decision rule (written before the run)" in doc
    assert "NANOSERVE_PREFILL_FIRST=0" in doc
    assert "It needs its own go-ahead after this result" in doc


def test_the_pilot_is_labelled_and_kept_out_of_the_score(doc):
    assert "## Pilot (measured before this prediction)" in doc
    assert "none of its data enters the scored result" in doc
    assert "The A/B below is fresh runs, made after this prediction is pushed" in doc
    # the pilot holds only the admitprof run and its logs, no bench.compare cell
    pilot = os.path.dirname(CAL)
    assert sorted(os.listdir(pilot)) == [
        "admitprof_mps.json",
        "calib_gate.log",
        "calib_run.log",
    ]
