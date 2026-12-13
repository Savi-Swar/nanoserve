"""docs/mac_demo_defaults.md: the prediction for the Mac demo on main's defaults.
Every pilot figure the doc quotes is recomputed here from the committed
admitprof run, so the prediction rests on the data it names."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import statistics
import subprocess
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, "docs", "mac_demo_defaults.md")
CAL = os.path.join(ROOT, "results", "mac_demo_defaults", "pilot", "admitprof_mps.json")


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


SMOKE = os.path.join(ROOT, "results", "mac_demo_defaults", "smoke")


def test_the_correctness_check_is_recorded(doc):
    with open(os.path.join(SMOKE, "smoke.json")) as f:
        smoke = json.load(f)
    with open(os.path.join(SMOKE, "provenance.json")) as f:
        prov = json.load(f)
    a, b = smoke["a"], smoke["b"]
    assert (a["port"], b["port"]) == (8790, 8791)
    assert len(a["out"]) == len(b["out"]) == 5
    for x, y in zip(a["out"], b["out"]):
        assert x["prompt"] == y["prompt"]
        assert x["text"] == y["text"]
        assert x["completion_tokens"] == y["completion_tokens"] == 48
    assert smoke["all_match"] is True and smoke["match"] == [True] * 5
    # the old code has no prefill_first in /info; main's reports it on
    assert "prefill_first" not in a["info"] and b["info"]["prefill_first"] is True
    assert (prov["a"]["commit"], prov["b"]["commit"]) == ("6671ef2", "77a4243")
    assert prov["utc"] == smoke["utc"] == "2026-12-10T18:11:22Z"
    assert "results/mac_demo_defaults/smoke/" in doc
    assert "5 of 5" in doc


def test_the_scored_sessions_are_named_before_the_run(doc):
    for order in ("off_first", "on_first"):
        for ext in ("json", "md"):
            assert f"results/mac_demo_defaults/ab/{order}.{ext}" in doc
    assert "--servers nanoserve nanoserve_default" in doc
    assert "--servers nanoserve_default nanoserve" in doc
    assert (
        "The result is the first complete `off_first` session and the first "
        "complete `on_first` session." in doc
    )
    assert "not substituted" in doc
    assert "A ratio is the ratio of the arms' medians of the run figures" in doc
    assert "4 requests at concurrency 1, not scored" in doc


# --- the addendum (2026-12-11) -------------------------------------------------

FROZEN_AT = "93f9a3c"  # the merge of the prediction (PR 59)
UNSCORED = os.path.join(ROOT, "results", "mac_demo_defaults", "unscored")
ATTEMPT = os.path.join(UNSCORED, "2026-12-11T1627Z")
DRIVER = os.path.join(ROOT, "results", "mac_demo_defaults", "driver")


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def test_the_prediction_above_the_addendum_is_the_merged_text():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    merged = git("show", f"{FROZEN_AT}:docs/mac_demo_defaults.md").stdout
    assert merged and "## Addendum" not in merged
    with open(DOC) as f:
        text = f.read()
    assert text.startswith(merged)
    assert (
        text[len(merged) :]
        .lstrip()
        .startswith(
            "## Addendum (2026-12-11, written and pushed before any further run)"
        )
    )


def test_the_unscored_session_is_recorded_as_the_addendum_says(doc):
    with open(os.path.join(ATTEMPT, "on_first.json")) as f:
        on = json.load(f)
    env = on["environment"]
    assert on["complete"] is True and env["git"] == FROZEN_AT
    assert env["bench_lock"].split()[2] == "HARD"
    assert env["foreign_cpu_at_start"] == [
        ["IntelligencePlatformComputeService", 103.3],
        ["XProtectRemediatorSheepSwap", 96.3],
    ]
    seen = {
        (c["concurrency"], r["run"]): r["foreign_cpu"]
        for c in on["cells"]
        if "prefill_first" in c["server"]
        for r in c["runs"]
        if r["foreign_cpu"]
    }
    assert seen == {
        (4, 1): [["Google Chrome Helper (Aperitif Renderer)", 20.5]],
        (4, 2): [["WindowServer", 35.3]],
    }
    with open(os.path.join(ATTEMPT, "pmset_power_1620_1658Z.log")) as f:
        power = f.read()
    assert "11:36:08 -0500 Sleep" in power and "Clamshell Sleep" in power
    assert "11:41:59 -0500 Wake" in power and "Using Batt" in power
    for figure in (
        "IntelligencePlatformComputeService (103.3% CPU)",
        "XProtectRemediatorSheepSwap (96.3%)",
        "Chrome's renderer (20.5%)",
        "WindowServer (35.3%)",
        "16:36:13Z to 16:41:59Z",
        "16:56:45Z",
    ):
        assert figure in doc


def test_the_gate_log_backs_the_attempts(doc):
    with open(os.path.join(UNSCORED, "gate_to_1700Z.log")) as f:
        log = f.read()
    assert "GATE NEVER PASSED" in log
    assert "16:22:09 end off_first rc=2" in log and "16:22:26 end on_first rc=2" in log
    assert "16:27:52 ABORT off_first" in log
    assert "dswapMB=190 dswapins=4 dswapouts=12124" in log
    assert "16:56:45 end on_first rc=0" in log and "ac=0" in log
    assert "12,124 swap-outs and +190 MB" in doc and "after 41 s" in doc
    with open(os.path.join(ATTEMPT, "off_first.log")) as f:
        assert "REFUSING" not in f.read()  # the 16:27Z abort was the monitor's


def test_the_rules_are_stated(doc):
    assert "reported in full, but not scored" in doc
    assert (
        "the median of its runs' TTFT p50 is 407 ms with the rule on and 228 ms "
        "with it off (the means in its table are 445 and 303)" in doc
    )
    with open(os.path.join(ATTEMPT, "on_first.json")) as f:
        c4 = {
            "prefill_first" in c["server"]: [r["ttft_p50_ms"] for r in c["runs"]]
            for c in json.load(f)["cells"]
            if c["concurrency"] == 4
        }
    assert round(statistics.median(c4[True])) == 407
    assert round(statistics.median(c4[False])) == 228
    assert round(statistics.mean(c4[True])) == 445
    assert round(statistics.mean(c4[False])) == 303
    assert "whether the verdict would change if the unscored session had been" in doc
    assert "stays on AC throughout is scored" in doc
    assert "--max-swap-gb 5" in doc
    assert "swap growth over 0.25 GB from the window's start" in doc
    assert "Startup swap is recorded per cell as a condition, but does not abort" in doc
    assert "aborted the moment AC is lost or the lid is closed" in doc
    assert "The driver starts no session until this addendum is merged" in doc
    with open(os.path.join(DRIVER, "ab3.sh")) as f:
        driver = f.read()
    assert "merged()" in driver and "lidopen" in driver
    # addendum 3 dropped the start cap; compare runs with 0 and only 0
    assert "--max-swap-gb 0" in driver
    assert "--max-swap-gb 5" not in driver and "--max-swap-gb 7" not in driver
    assert "checkout -q --detach origin/main" in driver
    with open(os.path.join(DRIVER, "abmon.py")) as f:
        mon = f.read()
    assert 'reason = f"lid closed at' in mon and 'reason = f"AC lost at' in mon


def _abmon():
    spec = importlib.util.spec_from_file_location(
        "abmon", os.path.join(DRIVER, "abmon.py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _s(perf, swap, outs, ac=True):
    return {
        "perf": perf,
        "utc": f"t{perf}",
        "swap_mb": swap,
        "swapouts": outs,
        "swapins": 0,
        "ac": ac,
    }


def test_the_monitor_ignores_startup_and_aborts_inside_a_window():
    m = _abmon()
    assert m.SWAP_GROWTH_MB == 256
    win = [{"cell": "x c4", "start": 10.0, "end": 20.0}]
    # paging before the window (startup) and after it does not abort
    log = [_s(0, 4000, 0), _s(5, 4300, 900), _s(9, 4300, 900), _s(15, 4400, 900)]
    log.append(_s(25, 4900, 5000))
    assert m.check(log, win) is None
    # one swap-out inside the window aborts
    assert "swap-outs 1" in m.check([*log[:3], _s(15, 4300, 901)], win)
    # growth over 256 MB from the window's start aborts; 256 does not
    assert m.check([*log[:3], _s(15, 4556, 900)], win) is None
    assert "swap grew 257 MB" in m.check([*log[:3], _s(15, 4557, 900)], win)
    rows = m.summarize(log, win)
    assert rows[0]["startup"]["swapouts_delta"] == 900
    assert rows[0]["startup"]["swap_mb_delta"] == 300
    assert rows[0]["timed"]["swapouts_delta"] == 0
    assert rows[0]["timed"]["swap_mb_delta"] == 100
    # addendum 2: swap used at the start of startup and of the window, on every row
    assert rows[0]["startup"]["swap_mb_at_start"] == 4000
    assert rows[0]["timed"]["swap_mb_at_start"] == 4300


def test_the_monitor_reads_windows_from_the_partial_result():
    m = _abmon()
    wins = m.windows(os.path.join(ATTEMPT, "on_first.json"), 3)
    assert len(wins) == 4 and all(w["end"] is not None for w in wins)
    assert all(w["start"] < w["end"] for w in wins)
    assert [w["start"] for w in wins] == sorted(w["start"] for w in wins)


def test_a_window_starts_at_run_0s_first_request(tmp_path):
    m = _abmon()
    run = {"samples": [{"t_send": 12.0, "t_first": 12.5, "t_end": 30.0}]}
    first = {
        "samples": [
            {"t_send": 10.0, "t_first": 10.4, "t_end": 25.0},
            {"t_send": 11.0, "t_first": 11.4, "t_end": 26.0},
        ]
    }
    p = tmp_path / "partial.json"
    p.write_text(
        json.dumps(
            {"cells": [{"server": "s", "concurrency": 4, "runs": [first, run, run]}]}
        )
    )
    (w,) = m.windows(str(p), 3)
    assert (w["start"], w["end"]) == (10.0, 30.0)


ADDENDUM_AT = "50a14ef"  # the merge of the addendum (PR 60)


def test_the_addendum_as_merged_is_a_prefix_of_the_doc():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    merged = git("show", f"{ADDENDUM_AT}:docs/mac_demo_defaults.md").stdout
    assert merged and "### Driver fix" not in merged
    with open(DOC) as f:
        text = f.read()
    assert text.startswith(merged)
    assert (
        text[len(merged) :]
        .lstrip()
        .startswith("### Driver fix (2026-12-11, before any session)")
    )


def test_the_driver_checks_survive_pipefail_and_gate_on_itself():
    with open(os.path.join(DRIVER, "ab3.sh")) as f:
        driver = f.read()
    assert "set -o pipefail" in driver
    # grep -q closes its input early; under pipefail the producer's SIGPIPE fails it
    assert "grep -q" not in driver
    assert "grep -c '\"AppleClamshellState\" = No' >/dev/null" in driver
    assert "SELF=${0:A}" in driver
    assert (
        "git -C $W show origin/main:results/mac_demo_defaults/driver/ab3.sh 2>/dev/null"
        ' | cmp -s - "$SELF"' in driver
    )


DRIVER_FIX_AT = "3b58e46"  # the merge of the driver fix (PR 61)


def test_addendum_2_follows_the_merged_text():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    merged = git("show", f"{DRIVER_FIX_AT}:docs/mac_demo_defaults.md").stdout
    assert merged and "### Addendum 2" not in merged
    with open(DOC) as f:
        text = f.read()
    assert text.startswith(merged)
    assert (
        text[len(merged) :]
        .lstrip()
        .startswith(
            "### Addendum 2 (2026-12-12, written and pushed before any further session)"
        )
    )


def test_the_attempt_5_gate_log_backs_addendum_2(doc):
    with open(os.path.join(UNSCORED, "gate_attempt5_0038_1238Z.log")) as f:
        lines = f.read().splitlines()
    samples = [ln for ln in lines if "swapMB=" in ln]
    assert len(samples) == 205
    assert all(" ac=0 " in ln for ln in samples)
    assert sum(" lid_open=0 " in ln for ln in samples) == 114
    assert not any("HARD" in ln or " start " in ln for ln in lines)
    assert lines[-1] == "attempt5 GATE NEVER PASSED"
    swap = {ln.split()[0]: int(ln.split("swapMB=")[1].split()[0]) for ln in samples}
    first, last = samples[0].split()[0], samples[-1].split()[0]
    assert (first, swap[first]) == ("00:38:31", 4884)
    assert (last, swap[last]) == ("12:31:39", 5905)
    peak = max(swap, key=swap.get)
    assert (peak, swap[peak]) == ("05:33:33", 7432)
    early = [v for k, v in swap.items() if k < "05:21"]
    assert (min(early), max(early)) == (4812, 4884)
    assert swap["05:21:47"] == 4948
    assert "/Applications/Google" in next(ln for ln in samples if ln.startswith(peak))
    for s in (
        "In all 205 of its samples the Mac was on battery, and in 114 of them the lid "
        "was closed",
        "it rose from 4,948 to 7,432 MB",
        "between 4,812 and 4,884 MB until 05:21Z",
        "to 5,905 MB at 12:31:39Z",
        "Swap in use was 4,884 MB when the gate started",
        "Rule 2's cap rises from `--max-swap-gb 5` to `--max-swap-gb 7`",
        "or on swap growth over 0.25 GB from the window's start",
        "1 GB since the session's start",
    ):
        assert s in doc, s


def test_the_driver_pins_its_monitor_and_deletes_the_lock():
    with open(os.path.join(DRIVER, "ab3.sh")) as f:
        driver = f.read()
    assert "grep -c '^### Addendum 2 (2026-12-12' >/dev/null" in driver
    assert (
        "git -C $W show origin/main:results/mac_demo_defaults/driver/abmon.py 2>/dev/null"
        ' | cmp -s - "${SELF:h}/abmon.py"' in driver
    )
    # the monitor that runs is the one the gate compared
    assert "$PY -I ${SELF:h}/abmon.py $job" in driver
    # an empty lock file still throttles every session: delete it, never truncate
    assert ": > $L" not in driver
    assert "= nanoserve-demo ] && rm -f $L" in driver


ADDENDUM_2_AT = "995403f"  # the merge of addendum 2 (PR 62)


def test_addendum_3_follows_the_merged_text():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    merged = git("show", f"{ADDENDUM_2_AT}:docs/mac_demo_defaults.md").stdout
    assert merged and "### Addendum 3" not in merged
    with open(DOC) as f:
        text = f.read()
    assert text.startswith(merged)
    assert (
        text[len(merged) :]
        .lstrip()
        .startswith(
            "### Addendum 3 (2026-12-12, written and pushed before any further session)"
        )
    )


def test_the_attempt_6_gate_log_backs_addendum_3(doc):
    with open(os.path.join(UNSCORED, "gate_attempt6_1556_1604Z.log")) as f:
        lines = f.read().splitlines()
    samples = [ln for ln in lines if "swapMB=" in ln]
    assert len(samples) == 23
    assert all(" ac=1 lid_open=1 " in ln for ln in samples)
    assert not any("HARD" in ln or " start " in ln for ln in lines)
    swap = [int(ln.split("swapMB=")[1].split()[0]) for ln in samples]
    load = [float(ln.split("load1=")[1].split()[0]) for ln in samples]
    assert (min(load), max(load)) == (3.14, 9.39)
    assert swap[0] == 7060 and swap[1] == 7879 and max(swap) == 7879
    assert samples[1].startswith("15:56:28") and samples[-1].startswith("16:03:31")
    assert swap[-1] == 7367
    assert all(s > 7 * 1024 for s in swap[1:]) and swap[0] <= 7 * 1024
    assert "lock held by other: search-engine-wandprof" in lines[-2]
    assert lines[-1].startswith("=== attempt6 stopped 16:03:58 before any session")
    for s in (
        "The Mac was on AC with the lid open in all 23 samples",
        "which ran from 3.14 to 9.39",
        "Swap went from 7,060 MB to 7,879 MB at 15:56:28Z and was 7,367 MB at 16:03:31Z",
        "`bench.compare` runs with `--max-swap-gb 0`",
        "right after the first window with 0 swap-outs",
        "If no window is clean within 10 minutes, it deletes its lock",
        "any swap-out, or swap growth over 0.25 GB from the window's start",
        "1 GB since the session's start",
    ):
        assert s in doc, s


def test_the_burst_note_lists_what_the_log_shows(doc):
    with open(os.path.join(UNSCORED, "gate_attempt5_0038_1238Z.log")) as f:
        log = {ln.split()[0]: ln for ln in f.read().splitlines() if "swapMB=" in ln}
    assert "XcodeDefault.xctoolchain/usr/bin/clang" in log["05:21:27"]
    assert "python@3.15" in log["05:26:30"]
    assert ":top " in log["05:28:11"] and ":top " in log["05:29:31"]
    assert "Claude.app" in log["05:30:31"]
    for t in ("05:30:51", "05:31:11"):
        assert "pre-push" in log[t] and ":9" in log[t]
    assert "swapMB=6003" in log["05:33:12"] and "swapMB=7432" in log["05:33:33"]
    assert "85777:99.1:/Applications/Google" in log["05:33:33"]
    assert "The log does not show which process caused the burst" in doc


def test_the_driver_settles_before_hard():
    with open(os.path.join(DRIVER, "ab3.sh")) as f:
        driver = f.read()
    assert "grep -c '^### Addendum 3 (2026-12-12' >/dev/null" in driver
    soft = driver.index("SOFT mps A/B $A: settling (0 swap-outs for 60 s) before HARD")
    hard = driver.index('HARD mps A/B $A (~25 min)" > $L')
    loop = driver.index("while [ $(( $(date +%s) - t0 )) -lt 600 ]; do")
    assert soft < loop < hard
    assert "a=$(swapouts); sleep 60; d=$(( $(swapouts) - a ))" in driver
    assert '[ $d -eq 0 ] && [ -n "$l" ] && awk' in driver
    assert "&& { settled=1; break; }" in driver
    give_up = driver[loop:hard]
    assert "= nanoserve-demo ] && rm -f $L" in give_up and "exit 7" in give_up
    assert "swapouts() { vm_stat | awk '/^Swapouts:/" in driver


ADDENDUM_3_PUSHED = "46e13b6"  # addendum 3 as first pushed (PR 63)


def test_the_note_on_addendum_3_follows_the_pushed_text(doc):
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    pushed = git("show", f"{ADDENDUM_3_PUSHED}:docs/mac_demo_defaults.md").stdout
    assert pushed and "### Note on Addendum 3" not in pushed
    with open(DOC) as f:
        text = f.read()
    assert text.startswith(pushed)
    assert (
        text[len(pushed) :]
        .lstrip()
        .startswith("### Note on Addendum 3 (2026-12-12, before it merged)")
    )
    with open(os.path.join(UNSCORED, "gate_attempt6_1556_1604Z.log")) as f:
        log = f.read()
    assert "duetexpertd" in log and "searchcore" in log
    assert "16:03:51 lock held by other: search-engine-wandprof" in log
    assert "control replaces the swap cap with a settle gate" in log
    assert "Search's SOFT lock had appeared 7 seconds earlier, at 16:03:51Z" in doc


def test_a_settle_window_counts_only_if_the_start_gates_still_hold():
    with open(os.path.join(DRIVER, "ab3.sh")) as f:
        driver = f.read()
    loop = driver[driver.index("settled=0; t0=$(date +%s)") : driver.index("exit 7")]
    assert (
        "[ $d -eq 0 ] && [ -n \"$l\" ] && awk -v l=$l 'BEGIN{exit !(l<=2.5)}'"
        ' && [ -z "$h" ]'
        " && { settled=1; break; }" in loop
    )
    assert "l=$(sysctl -n vm.loadavg | awk '{print $2}'); h=$(hot)" in loop
    assert "load1=$l hot=[$h]" in loop
    hard_line = next(ln for ln in driver.splitlines() if "HARD taken:" in ln)
    assert "load1=" in hard_line and "hot=[$(hot)]" in hard_line


ADDENDUM_3_AT = "53ad645"  # the merge of addendum 3 (PR 63)
ADDENDUM_4_COMPARE = "7cbe62b"  # bench/compare.py as addendum 4 left it (PR 64)
AB = os.path.join(ROOT, "results", "mac_demo_defaults", "ab")
A7 = os.path.join(UNSCORED, "attempt7_2026-12-12T1839Z")
A8 = os.path.join(UNSCORED, "attempt8_2026-12-12T1905Z")


def _j(*p):
    with open(os.path.join(*p)) as f:
        return json.load(f)


def test_addendum_4_follows_the_merged_text():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    merged = git("show", f"{ADDENDUM_3_AT}:docs/mac_demo_defaults.md").stdout
    assert merged and "### Addendum 4" not in merged
    with open(DOC) as f:
        text = f.read()
    assert text.startswith(merged)
    assert (
        text[len(merged) :]
        .lstrip()
        .startswith(
            "### Addendum 4 (2026-12-12, written and pushed before any further session)"
        )
    )


def test_attempts_7_and_8_are_as_addendum_4_says(doc):
    off7 = _j(A7, "off_first_mon_summary.json")
    (c,) = off7["cells"]
    assert c["startup"]["swap_mb_delta"] == 1507.4
    assert c["startup"]["swapouts_delta"] == 98520
    assert c["timed"]["swapouts_delta"] == 0
    assert off7["first"]["utc"] == "18:39:57" and off7["first"]["swap_mb"] == 5720.25
    with open(os.path.join(A7, "off_first.log")) as f:
        assert "ABORTING: swap grew 1.5 GB since the start (limit 1.0 GB)" in f.read()
    on7 = _j(A7, "on_first_mon_summary.json")
    assert on7["aborted"] == "lid closed at 18:50:44"
    assert [c["timed"]["swapouts_delta"] for c in on7["cells"]] == [0]
    off8 = _j(A8, "off_first_mon_summary.json")
    (c,) = off8["cells"]
    assert c["startup"]["swap_mb_delta"] == 1036.0
    assert c["startup"]["swapouts_delta"] == 68864
    assert c["timed"]["swapouts_delta"] == 51416
    assert off8["aborted"] == (
        "nanoserve/paged c1: swap-outs 1848 at 19:08:07 inside the timed window"
    )
    assert off8["first"]["swap_mb"] == 6034.88
    for s in (
        "paged 98,520 times, and swap grew 1,507 MB",
        "paged 68,864 times, and swap grew 1,036 MB",
        "by 19:08:07Z there were 1,848 swap-outs in it",
        "the window held 51,416 swap-outs",
        "Attempt 7's `off_first` grew 1,507 MB during its first server's startup, and "
        "attempt 8's grew 1,036 MB",
        "Swap was 7,834 MB at its start",
        "Its cells' startups paged 244, 37,696, 0 and 5,044 times",
    ):
        assert s in doc, s


def test_attempt_8s_on_first_passed_either_growth_count(doc):
    # scored under addendum 4, withdrawn by addendum 5; moved to unscored/ by the result
    on = _j(A8, "on_first.json")
    env = on["environment"]
    assert on["complete"] is True and env["git"] == "53ad645" and not env["git_dirty"]
    assert "HARD mps A/B attempt8" in env["bench_lock"]
    assert env["swap_used_mb_at_start"] == 7834.25
    assert round(env["swap_growth_mb_max"]) == 177
    assert on["args"]["max_swap_gb"] == 0.0 and on["args"]["max_swap_growth_gb"] == 1.0
    mon = _j(A8, "on_first_mon_summary.json")
    assert mon["aborted"] is None
    assert mon["ac_throughout"] and mon["lid_open_throughout"]
    assert [c["timed"]["swapouts_delta"] for c in mon["cells"]] == [0, 0, 0, 0]
    assert [c["startup"]["swapouts_delta"] for c in mon["cells"]] == [
        244,
        37696,
        0,
        5044,
    ]
    with open(os.path.join(A8, "on_first_mon.jsonl")) as f:
        log = [json.loads(ln) for ln in f if '"perf"' in ln]
    assert round(max(s["swap_mb"] for s in log) - log[0]["swap_mb"]) == 201
    for c in mon["cells"]:
        w = [
            s for s in log if c["timed"]["from_utc"] <= s["utc"] <= c["timed"]["to_utc"]
        ]
        assert max(s["swap_mb"] for s in w) <= w[0]["swap_mb"]
    assert "its swap grew at most 177 MB over the session's start" in doc
    assert "(201 MB by the monitor's)" in doc


ADDENDUM_5_BASE = "1baf642"  # main when addendum 5 was written (PR 65's merge)


def _addendum5_commit(path: str) -> str | None:
    """A scored order's recorded commit, if that commit holds addendum 5."""
    if not os.path.exists(path):
        return None
    at = _j(path)["environment"]["git"]
    doc = git("show", f"{at}:docs/mac_demo_defaults.md").stdout
    return at if "### Addendum 5 (2026-12-13" in doc else None


def test_the_scored_orders_run_the_same_measured_code():
    """Addendum 5 withdrew attempt 8's on_first and with it the pairing this
    test used to check (ruling (a) on addendum 4). Both orders now score
    afresh: between their recorded commits, and from 1baf642, nothing the A/B
    runs may differ (its import closure, plus the monitor). Until a scored
    addendum-5 order exists, HEAD is what the next session would run."""
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    commits = [
        c
        for c in (
            _addendum5_commit(os.path.join(AB, f"{o}.json"))
            for o in ("off_first", "on_first")
        )
        if c
    ] or ["HEAD"]
    measured = sorted(_ab_closure() | {"results/mac_demo_defaults/driver/abmon.py"})
    assert "bench/compare.py" in measured and "server/engine.py" in measured
    for at in commits:
        changed = git(
            "diff", "--name-only", ADDENDUM_5_BASE, at, "--", *measured
        ).stdout.split()
        assert changed == [], (at, changed)
    # compare.py is still addendum 4's blob (ruling (a) on addendum 4, item 2)
    for at in commits:
        blob = git("rev-parse", f"{at}:bench/compare.py").stdout.strip()
        pinned = git("rev-parse", f"{ADDENDUM_4_COMPARE}:bench/compare.py").stdout
        assert blob and blob == pinned.strip()


# Files the old pairing test let change between the arms (verifier's ruling on
# the uptime PR, a condition-2 change): none is code the A/B runs, which the
# next test checks. An explicit list, never a pattern. Since addendum 5 the
# measured-code test diffs only the A/B's import closure, which by that check
# holds none of these.
OUTSIDE_THE_AB = (
    "README.md",
    ".github/workflows/uptime.yml",
    "bench/uptime.py",
)


def _repo_module(name: str) -> str | None:
    """The repo file for a module name, or None if it is not this repo's."""
    base = os.path.join(ROOT, *name.split("."))
    for path in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(path):
            return os.path.relpath(path, ROOT)
    return None


def _import_closure(entries: list[str]) -> set[str]:
    """Repo files reachable by import from the entry files: every import
    statement anywhere in a file (function-level ones too), resolved to this
    repo's modules, followed to a fixed point."""
    import ast

    seen: set[str] = set()
    todo = list(entries)
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        pkg = os.path.dirname(rel).replace(os.sep, ".")
        with open(os.path.join(ROOT, rel)) as f:
            tree = ast.parse(f.read(), rel)
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = pkg.split(".") if pkg else []
                    parts = parts[: len(parts) - (node.level - 1)]
                    mod = ".".join(parts + ([node.module] if node.module else []))
                else:
                    mod = node.module or ""
                names = [mod] + [
                    f"{mod}.{a.name}" if mod else a.name for a in node.names
                ]
            for n in names:
                parts = n.split(".")
                for i in range(len(parts), 0, -1):  # the module and its packages
                    hit = _repo_module(".".join(parts[:i]))
                    if hit and hit not in seen:
                        todo.append(hit)
    return seen


def _ab_closure() -> set[str]:
    """What the A/B runs: serve.py, server/, bench/compare.py and the monitor,
    and every repo module they import."""
    server = [
        os.path.relpath(os.path.join(d, f), ROOT)
        for d, _, fs in os.walk(os.path.join(ROOT, "server"))
        for f in fs
        if f.endswith(".py")
    ]
    entries = [
        "serve.py",
        "bench/compare.py",
        "results/mac_demo_defaults/driver/abmon.py",
    ]
    return _import_closure(entries + server)


def test_nothing_outside_the_ab_is_run_by_the_ab():
    closure = _ab_closure()
    # the closure is real: it reaches the engine and compare's own imports
    assert {"serve.py", "bench/compare.py", "server/engine.py"} <= closure
    assert not closure & set(OUTSIDE_THE_AB), closure & set(OUTSIDE_THE_AB)
    # and nothing in it, nor the driver, names a listed file or module
    texts = closure | {"results/mac_demo_defaults/driver/ab3.sh"}
    for rel in sorted(texts):
        with open(os.path.join(ROOT, rel)) as f:
            src = f.read()
        for p in OUTSIDE_THE_AB:
            assert p not in src, (rel, p)
        assert "bench.uptime" not in src and "import uptime" not in src, rel


def test_the_driver_settles_each_cell_and_counts_growth_from_there():
    with open(os.path.join(DRIVER, "ab3.sh")) as f:
        driver = f.read()
    assert "grep -c '^### Addendum 4 (2026-12-12' >/dev/null" in driver
    assert (
        "--max-swap-gb 0 --settle-swapouts-s 60 --settle-timeout-s 600 "
        "--swap-growth-from cell" in driver
    )
    # an unreadable load fails both load checks (verifier, PR 63)
    assert driver.count('[ -n "$l" ] && awk -v l=$l') == 2


ADDENDUM_4_PUSHED = "7cbe62b"  # addendum 4 as first pushed (PR 64)


def test_the_rulings_follow_the_pushed_addendum_4(doc):
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    pushed = git("show", f"{ADDENDUM_4_PUSHED}:docs/mac_demo_defaults.md").stdout
    assert pushed and "### The verifier's rulings on Addendum 4" not in pushed
    with open(DOC) as f:
        text = f.read()
    assert text.startswith(pushed)
    rest = text[len(pushed) :].lstrip()
    assert rest.startswith(
        "### The verifier's rulings on Addendum 4 (2026-12-12, before it merged)"
    )
    for s in (
        "Attempt 8's `on_first` stands, with no re-run",
        "The `off_first` is the first complete `off_first` under Addendum 4",
        "`driver/abmon.py` is byte-identical to 53ad645's",
        "`bench/compare.py` is the blob of 7cbe62b",
        "each `off_first` cell's `pre_run.settle.waited_s`",
    ):
        assert s in doc, s


ADDENDUM_4_MERGED = "1baf642"  # main with addendum 4 and its rulings, before addendum 5


def test_addendum_5_follows_the_merged_text():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    merged = git("show", f"{ADDENDUM_4_MERGED}:docs/mac_demo_defaults.md").stdout
    assert merged and "### Addendum 5" not in merged
    with open(DOC) as f:
        text = f.read()
    assert text.startswith(merged)
    assert (
        text[len(merged) :]
        .lstrip()
        .startswith(
            "### Addendum 5 (2026-12-13, written and pushed before any further session): "
            "the timed processes ran at background priority"
        )
    )


def test_addendum_5_states_what_it_withdraws_and_checks(doc):
    for s in (
        "Attempt 8's `on_first` is withdrawn from scoring",
        "Both orders run again, scored afresh",
        "PRI 31 and nice 0",
        "(exit 8), and there is no session",
        "aborts the session (exit 91)",
        "The pushed prediction stays as written",
        "`OMP_NUM_THREADS=4`",
        "at PRI 20, without",
        "went against item 2",
        "verdict that item would have had if attempt 8's `on_first` had been scored",
    ):
        assert s in doc, s


def test_addendum_5_quotes_the_withdrawn_session_as_item_2_counts_it(doc):
    """Verifier's condition 1 on PR 66: the withdrawn on_first's c4 TTFT, by
    item 2's statistic (the median of the runs' p50s), from its own record."""
    on = _j(A8, "on_first.json")
    assert on["environment"]["git"] == "53ad645"
    c4 = {c["server"]: c for c in on["cells"] if c["concurrency"] == 4}
    runs = {k: sorted(r["ttft_p50_ms"] for r in c["runs"]) for k, c in c4.items()}
    rule_on = runs["nanoserve/paged+prefill_first+skip_idle"]
    rule_off = runs["nanoserve/paged"]
    assert statistics.median(rule_on) > statistics.median(rule_off)
    fmt = ", ".join
    assert (
        f"was {statistics.median(rule_on):.1f} ms with the rule on (runs "
        f"{fmt(f'{x:.1f}' for x in rule_on[:-1])} and {rule_on[-1]:.1f} ms)"
    ) in " ".join(doc.split())
    assert (
        f"{statistics.median(rule_off):.1f} ms with it off (runs "
        f"{fmt(f'{x:.1f}' for x in rule_off[:-1])} and {rule_off[-1]:.1f} ms)"
    ) in " ".join(doc.split())


def test_addendum_5s_records_are_committed(doc):
    u = os.path.join(ROOT, "results", "mac_demo_defaults", "unscored")
    for d, files in (
        (
            "attempt12_2026-12-13",
            ("off_first.json", "off_first_mon_summary.json", "NOTES.md"),
        ),
        (
            "attempt13_2026-12-13",
            ("off_first.json", "off_first_mon_summary.json", "NOTES.md"),
        ),
        ("attempt14_2026-12-13", ("off_first.log", "NOTES.md")),
    ):
        for f in files:
            assert os.path.exists(os.path.join(u, d, f)), (d, f)
    assert _j(u, "attempt12_2026-12-13", "off_first_mon_summary.json")["aborted"] == (
        "lid closed at 04:03:21"
    )
    s13 = _j(u, "attempt13_2026-12-13", "off_first_mon_summary.json")
    assert s13["aborted"] == "AC lost at 04:25:03"
    assert [c["timed"]["swapouts_delta"] for c in s13["cells"]] == [0, 0]
    with open(os.path.join(u, "gate_attempt10_to_14.log")) as f:
        log = f.read()
    for line in (
        "03:56:17 HARD taken: nanoserve-demo 2026-12-13T03:56:17Z HARD mps A/B attempt12",
        "04:13:11 HARD taken: nanoserve-demo 2026-12-13T04:13:11Z HARD mps A/B attempt13",
        "06:06:41 HARD taken: nanoserve-demo 2026-12-13T06:06:41Z HARD mps A/B attempt14",
        "attempt14 STOPPED by hand",
        "attempt11 GAVE UP",
    ):
        assert line in log, line
    with open(os.path.join(u, "attempt14_2026-12-13", "off_first.log")) as f:
        assert "gave up waiting after 900s; running anyway" in f.read()


def test_the_driver_runs_the_timed_work_at_normal_priority():
    with open(os.path.join(DRIVER, "ab3.sh")) as f:
        driver = f.read()
    assert "\nsetopt NO_BG_NICE" in driver
    assert "grep -c '^### Addendum 5 (2026-12-13' >/dev/null" in driver
    # the probe starts the way compare does, and must read PRI 31 / nice 0
    probe = "GUARDED_OWNER=nanoserve-demo ~/Projects/bin/guarded zsh -c 'ps -o pri=,nice= -p $$'"
    assert probe in driver
    assert (
        "GUARDED_OWNER=nanoserve-demo ~/Projects/bin/guarded $PY -m bench.compare"
        in driver
    )
    assert '[ "$ppri" -ge 31 ] && [ "$pnice" -le 0 ]' in driver
    # the driver's own priority gates too, and heads each order's qos log
    assert '[ "$dpri" -ge 31 ] && [ "$dnice" -le 0 ]' in driver
    assert (
        "driver pid $$ pri=$dpri nice=$dnice; rows: time pid pri nice command" in driver
    )
    assert "QOS GATE FAILED" in driver and "\n  exit 8\n" in driver
    # the probe runs after HARD and before any order
    assert (
        driver.index("HARD taken")
        < driver.index(probe)
        < driver.index("for tag in $tags")
    )
    # the watch: compare itself and everything under it, every 10 s
    assert "for p in $job $(desc $job); do" in driver
    assert 'if [ "$1" -lt 31 ] || [ "$2" -gt 0 ]; then' in driver
    assert "[ -e $D/${tag}_qos_abort ] && r=91" in driver
    assert "[ $r = 91 ] && break" in driver


def _watch_block() -> str:
    with open(os.path.join(DRIVER, "ab3.sh")) as f:
        lines = f.read().splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith("  ( while kill -0 $job"))
    j = next(n for n, l in enumerate(lines) if l.strip() == "qw=$!")
    fns = [l for l in lines if l.startswith(("desc() ", "killtree() "))]
    return "\n".join(fns + lines[i : j + 1])


@pytest.mark.skipif(
    not (os.path.exists("/usr/sbin/taskpolicy") and os.path.exists("/bin/zsh")),
    reason="macOS taskpolicy and zsh",
)
@pytest.mark.parametrize("bg", [False, True])
def test_the_watch_aborts_a_background_priority_python_and_only_that(tmp_path, bg):
    """The driver's watch block, run as written: a python job at normal
    priority passes; one under taskpolicy -b is aborted (91) and killed."""
    import sys

    if not bg and os.getpriority(os.PRIO_PROCESS, 0) != 0:
        # the job inherits this process's nice (guarded runs tests at 10), and
        # the watch rightly aborts anything above 0
        pytest.skip("the normal-priority case needs this test run at nice 0")
    py = sys.executable
    # the background job would sleep 30 s: the watch must kill it, not only mark it
    launch = (
        f"taskpolicy -b {py} -c 'import time; time.sleep(30)'"
        if bg
        else (f"{py} -c 'import time; time.sleep(4)'")
    )
    script = tmp_path / "w.sh"
    script.write_text(
        "#!/bin/zsh\nsetopt NO_BG_NICE\n"
        f"D={tmp_path}; LOG=$D/gate.log; tag=t\n"
        f'zsh -c "{launch}; true" &\njob=$!\n'
        # in the driver a session runs for minutes; here, let python exist
        # before the first 10 s check so the job cannot end between checks
        "for i in {1..100}; do ps -o comm= -p $(pgrep -P $job | tr '\\n' ,)0 "
        "2>/dev/null | grep -qi python && break; sleep 0.05; done\n"
        + _watch_block()
        + "\nwait $job; r=$?\nkill $qw 2>/dev/null; wait $qw 2>/dev/null\n"
        "[ -e $D/${tag}_qos_abort ] && r=91\necho r=$r\n"
    )
    t0 = time.monotonic()
    out = subprocess.run(
        ["/bin/zsh", str(script)], capture_output=True, text=True, timeout=60
    )
    took = time.monotonic() - t0
    if bg:
        assert took < 15, took
    assert out.stdout.strip() == ("r=91" if bg else "r=0"), out.stdout + out.stderr
    qos = (tmp_path / "t_qos.log").read_text()
    if bg:
        assert qos.splitlines()[-1].split()[2] == "4", qos
        assert "QOS ABORT t:" in (tmp_path / "gate.log").read_text()
    else:
        assert all(l.split()[2:4] == ["31", "0"] for l in qos.splitlines()), qos


# --- the result (2026-12-13) ----------------------------------------------

ADDENDUM_5_MERGED = "13bb5a9"  # main with addendum 5; attempt 15 ran on it
MDD = os.path.join(ROOT, "results", "mac_demo_defaults")
A15 = os.path.join(AB, "attempt15")


def _score_module():
    spec = importlib.util.spec_from_file_location(
        "mdd_score", os.path.join(MDD, "score.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_result_follows_the_merged_addendum_5():
    if git("rev-parse", "--is-shallow-repository").stdout.strip() != "false":
        pytest.skip("needs the full history")
    merged = git("show", f"{ADDENDUM_5_MERGED}:docs/mac_demo_defaults.md").stdout
    assert merged and "## Result (2026-12-13)" not in merged
    with open(DOC) as f:
        text = f.read()
    assert text.startswith(merged)
    assert text[len(merged) :].lstrip().startswith("## Result (2026-12-13)")


def test_addendum_5_keeps_condition_2_as_written(doc):
    # verifier's note on PR 66: the condition-2 sentence had no test
    assert "It does not leave this only to a table further down." in doc


def test_the_scored_sessions_are_attempt_15s_and_clean():
    for order in ("off_first", "on_first"):
        d = _j(AB, f"{order}.json")
        env = d["environment"]
        assert d["complete"] is True and env["git"] == ADDENDUM_5_MERGED
        assert not env["git_dirty"] and env["bg_work"] is False
        assert "HARD mps A/B attempt15" in env["bench_lock"]
        mon = _j(A15, f"{order}_mon_summary.json")
        assert mon["aborted"] is None
        assert [c["timed"]["swapouts_delta"] for c in mon["cells"]] == [0, 0, 0, 0]


def test_the_scored_sessions_ran_at_normal_priority(doc):
    with open(os.path.join(A15, "gate.log")) as f:
        gate = f.read()
    # the first session armed after addendum 5 merged, and the only one
    assert gate.startswith(
        "=== attempt15 armed (both orders) with main 13bb5a9's driver"
    )
    assert gate.count(" armed ") == 2 and gate.count("HARD taken") == 1
    assert "qos probe through guarded: pri=31 nice=0; driver pri=31 nice=0" in gate
    assert "attempt15 lock released rc=0" in gate
    counts = {}
    for order in ("off_first", "on_first"):
        with open(os.path.join(A15, f"{order}_qos.log")) as f:
            head, *rows = f.read().splitlines()
        assert "pri=31 nice=0" in head
        assert rows and all(r.split()[2:4] == ["31", "0"] for r in rows)
        counts[order] = len(rows)
    assert (
        f"{counts['off_first']} readings in `off_first` and {counts['on_first']} in "
        "`on_first`, all"
    ) in " ".join(doc.split())


def test_the_scorer_reproduces_the_committed_results():
    sc = _score_module()
    a8 = os.path.join(A8, "on_first.json")
    off, on = os.path.join(AB, "off_first.json"), os.path.join(AB, "on_first.json")
    flagged = [("nanoserve/paged", 4, 1)]
    for name, o, n in (
        ("result.json", sc.load(off), sc.load(on)),
        ("result_counterfactual_attempt8.json", sc.load(off), sc.load(a8)),
        ("result_without_flagged_run.json", sc.load(off, flagged), sc.load(on)),
    ):
        assert json.loads(json.dumps(sc.score(o, n))) == _j(MDD, name), name


def test_the_flagged_run_is_the_one_the_result_names():
    with open(os.path.join(A15, "off_first.log")) as f:
        log = f.read()
    assert log.count("gave up waiting after 900s; running anyway") == 1
    cell = log[: log.index("gave up waiting")].rsplit("=== ", 1)[1]
    assert cell.startswith("nanoserve/paged  concurrency=4")
    assert "waiting for a quiet machine before run 1" in cell
    with open(os.path.join(A15, "on_first.log")) as f:
        assert "gave up waiting" not in f.read()


def _verdict_word(holds: bool, item: str) -> str:
    return "holds" if holds else ("misses on size" if item == "2" else "misses")


def test_the_summary_states_the_scores(doc):
    flat = " ".join(doc.split())
    res = _j(MDD, "result.json")
    cf = _j(MDD, "result_counterfactual_attempt8.json")
    orders = ("off_first", "on_first", "pooled")
    assert res["verdict"] == {"1": True, "2": False, "3": True, "4": True, "5": True}
    assert cf["verdict"] == {"1": False, "2": False, "3": True, "4": True, "5": False}
    assert res["claim_first_token_sooner"] and not cf["claim_first_token_sooner"]
    assert not res["prefill_first_off"] and not cf["prefill_first_off"]
    # item 2 misses on size only: sooner with ranges apart everywhere
    assert all(res[o]["2"]["sooner_with_ranges_apart"] for o in orders)
    sav = ", ".join(f"{res[o]['2']['saving_ms']:.1f}" for o in orders[:2])
    assert f"the saving is {sav} and {res['pooled']['2']['saving_ms']:.1f} ms" in flat
    for row, key, fmt in (
        ("1", "tokens_per_s_ratio", "{:.4f}"),
        ("3", "tpot_ratio", "{:.4f}"),
        ("4", "tokens_per_s_ratio", "{:.4f}"),
    ):
        for r in (res, cf):
            assert ", ".join(fmt.format(r[o][row][key]) for o in orders) in flat, (
                row,
                r,
            )
    for r in (res, cf):
        for i in "12345":
            assert f"**{_verdict_word(r['verdict'][i], i)}**" in flat
    a, b = res["5"]["nanoserve_c1_median_tokens_per_s"].values()
    assert f"{a:.2f} against {b:.2f} tok/s ({res['5']['diff_pct']:.2f}%)" in flat
    a, b = cf["5"]["nanoserve_c1_median_tokens_per_s"].values()
    assert f"{a:.2f} against {b:.2f} tok/s ({cf['5']['diff_pct']:.0f}%)" in flat
    i2 = cf["on_first"]["2"]
    assert f"(median {i2['median_on']} against {i2['median_off']} ms)" in flat
    nf = _j(MDD, "result_without_flagged_run.json")
    assert nf["verdict"] == res["verdict"]
    assert (
        f"`off_first`'s saving becomes {nf['off_first']['2']['saving_ms']} ms" in flat
    )


def test_the_timer_table_follows_the_timer_record(doc):
    with open(os.path.join(MDD, "timer", "timer_20261213.jsonl")) as f:
        rows = [json.loads(ln) for ln in f if '"arm"' in ln]
    flat = " ".join(doc.split())
    for arm, pri in (("normal", 31), ("utility", 20), ("bg", 4)):
        r = [x for x in rows if x["arm"] == arm]
        assert (
            len(r) == 4
            and {x["pri"] for x in r} == {pri}
            and {x["nice"] for x in r} == {0}
        )
        p50 = sorted(x["wake_ms_p50"] for x in r)
        p99 = sorted(x["wake_ms_p99"] for x in r)
        nd = 2 if arm == "normal" else 1
        assert f"| {pri} / 0 | {p50[0]:.{nd}f} to {p50[-1]:.{nd}f} ms | " in flat, arm
        assert f"{p99[0]:.{nd}f} to {p99[-1]:.{nd}f} ms |" in flat, arm


def test_the_scorer_reads_ranges_and_bands_as_the_prediction_does():
    sc = _score_module()

    def sess(on4, off4, tpot=(20.0, 20.0), tps4=(100.0, 100.0)):
        def runs(ttft, tp, tps):
            return [
                {"run": i, "ttft_p50_ms": t, "tpot_p50_ms": tp, "tokens_per_s": tps}
                for i, t in enumerate(ttft)
            ]

        return {
            (sc.ON, 1): runs([25, 26, 27], 17.0, 56.0),
            (sc.OFF, 1): runs([25, 26, 27], 17.0, 56.0),
            (sc.ON, 4): runs(on4, tpot[0], tps4[0]),
            (sc.OFF, 4): runs(off4, tpot[1], tps4[1]),
        }

    # 30 ms sooner, apart: holds; 20 ms: direction only; touching ranges: not apart
    s = sess([60, 61, 62], [90, 91, 92])
    assert sc.score(s, s)["verdict"]["2"] is True
    s = sess([60, 61, 62], [80, 81, 82])
    r = sc.score(s, s)
    assert r["verdict"]["2"] is False and r["claim_first_token_sooner"] is True
    s = sess([60, 61, 82], [82, 90, 100])
    assert sc.score(s, s)["claim_first_token_sooner"] is False
    # worse with ranges apart in one order turns the flag off
    worse = sess([100, 101, 102], [60, 61, 62])
    assert (
        sc.score(sess([60, 61, 62], [90, 91, 92]), worse)["prefill_first_off"] is True
    )

    # TPOT band 0.97-1.03; throughput band 0.99-1.04
    def ok(i, **kw):
        s = sess([60] * 3, [90] * 3, **kw)
        return sc.score(s, s)["verdict"][i]

    assert ok("3", tpot=(20.5, 20.0)) and not ok("3", tpot=(20.7, 20.0))
    assert ok("4", tps4=(103.5, 100.0)) and not ok("4", tps4=(98.0, 100.0))
    # a slower decode with ranges apart turns the flag off on its own
    slow = sess([60] * 3, [90] * 3, tpot=(25.0, 20.0))
    assert sc.score(slow, slow)["prefill_first_off"] is True
    # ranges that touch overlap: item 1 still holds when c1 TTFTs share an end
    t = sess([60] * 3, [90] * 3)
    t[(sc.OFF, 1)] = [
        dict(r, ttft_p50_ms=v) for r, v in zip(t[(sc.OFF, 1)], [27, 28, 29])
    ]
    assert sc.score(t, t)["verdict"]["1"] is True


def _secs(a: str, b: str) -> int:
    h1, m1, s1 = map(int, a.split(":"))
    h2, m2, s2 = map(int, b.split(":"))
    return (h2 * 3600 + m2 * 60 + s2) - (h1 * 3600 + m1 * 60 + s1)


def test_off_firsts_extra_time_is_one_cells_quiet_waits(doc):
    """Verifier on PR 67: off_first ran 3x on_first's wall time; the records say why."""
    long = []
    for order in ("off_first", "on_first"):
        d = _j(AB, f"{order}.json")
        assert all(c["pre_run"]["settle"]["waited_s"] == 60.0 for c in d["cells"])
        for c in _j(A15, f"{order}_mon_summary.json")["cells"]:
            st, tw = c["startup"], c["timed"]
            assert 85 <= _secs(st["from_utc"], st["to_utc"]) <= 89
            w = _secs(tw["from_utc"], tw["to_utc"])
            if w > 90:
                long.append((order, c["cell"], tw["from_utc"], tw["to_utc"], w))
    assert long == [("off_first", "nanoserve/paged c4", "07:34:40", "07:57:45", 1385)]
    with open(os.path.join(A15, "off_first.log")) as f:
        cell = f.read().split("=== nanoserve/paged  concurrency=4")[1].split("===")[0]
    assert "waiting for a quiet machine before run 1" in cell
    assert "gave up waiting after 900s" in cell
    assert "waiting for a quiet machine before run 2" in cell
    assert "timed window ran from 07:34:40Z to 07:57:45Z: 23 min 5 s" in " ".join(
        doc.split()
    )


def test_the_summary_gives_the_priority_speedup_from_the_runs(doc):
    def med(path, server, conc, k):
        (c,) = [
            x
            for x in _j(path)["cells"]
            if x["server"] == server and x["concurrency"] == conc
        ]
        return statistics.median(r[k] for r in c["runs"])

    new, old = os.path.join(AB, "on_first.json"), os.path.join(A8, "on_first.json")
    srv = "nanoserve/paged"
    ratios = [
        med(new, srv, c, "tokens_per_s") / med(old, srv, c, "tokens_per_s")
        for c in (1, 4)
    ] + [
        med(old, srv, c, "tpot_p50_ms") / med(new, srv, c, "tpot_p50_ms")
        for c in (1, 4)
    ]
    lo, hi = min(ratios), max(ratios)
    summary = doc.split("### Summary")[1].split("### The runs")[0]
    assert f"ran {lo:.1f} to {hi:.1f} times faster" in " ".join(summary.split())


def test_the_contended_runs_are_the_ones_compare_lists(doc):
    """Verifier on PR 67: compare's CONTENTION blocks name three runs, not one."""
    listed = []
    for order in ("off_first", "on_first"):
        with open(os.path.join(A15, f"{order}.log")) as f:
            block = f.read().split("CONTENTION:")[1].split("Output agreement")[0]
        listed += [(order, ln) for ln in block.splitlines() if ln.startswith("- ")]
    assert listed == [
        (
            "off_first",
            "- nanoserve/paged concurrency 4 run 0: Claude Helper (Renderer) 1177 MB resident",
        ),
        (
            "off_first",
            "- nanoserve/paged concurrency 4 run 1: Claude Helper (Renderer) 1204 MB resident",
        ),
        ("on_first", "- nanoserve/paged concurrency 1 run 0: Python 85.5% CPU"),
    ]
    sc = _score_module()
    off = sc.load(
        os.path.join(AB, "off_first.json"),
        [("nanoserve/paged", 4, 0), ("nanoserve/paged", 4, 1)],
    )
    on = sc.load(os.path.join(AB, "on_first.json"), [("nanoserve/paged", 1, 0)])
    r = json.loads(json.dumps(sc.score(off, on)))
    assert r == _j(MDD, "result_without_contended_runs.json")
    assert r["verdict"] == _j(MDD, "result.json")["verdict"]
    assert r["claim_first_token_sooner"] and not r["prefill_first_off"]
    flat = " ".join(doc.split())
    assert f"`off_first`'s saving is {r['off_first']['2']['saving_ms']} ms" in flat
    assert f"with item 5's difference at {r['5']['diff_pct']}%" in flat
    off_only = sc.score(off, sc.load(os.path.join(AB, "on_first.json")))
    assert (
        f"`on_first`'s stays {off_only['on_first']['2']['saving_ms']} ms and the pooled saving "
        f"is {off_only['pooled']['2']['saving_ms']} ms"
    ) in flat


def test_the_scorer_checks_item_1s_overlap_and_item_3s_lower_band():
    # verifier's surviving mutants on PR 67, equivalent on the real data
    sc = _score_module()

    def sess(c1_off, tpot_on):
        def runs(ttft, tp):
            return [
                {"run": i, "ttft_p50_ms": t, "tpot_p50_ms": tp, "tokens_per_s": 56.0}
                for i, t in enumerate(ttft)
            ]

        return {
            (sc.ON, 1): runs([25, 26, 27], 17.0),
            (sc.OFF, 1): runs(c1_off, 17.0),
            (sc.ON, 4): runs([60, 61, 62], tpot_on),
            (sc.OFF, 4): runs([90, 91, 92], 20.0),
        }

    s = sess([30, 31, 32], 20.0)  # c1 TTFT ranges apart: item 1 misses
    assert sc.score(s, s)["verdict"]["1"] is False
    s = sess([25, 26, 27], 19.2)  # TPOT ratio 0.96: under 0.97
    assert sc.score(s, s)["verdict"]["3"] is False
    s = sess([25, 26, 27], 19.5)  # 0.975: inside
    assert sc.score(s, s)["verdict"]["3"] is True


def test_the_priority_comparison_is_labelled_an_inference(doc):
    """Verifier on PR 67: two sessions, not an A/B of priority, against one session."""
    flat = " ".join(doc.split())
    summary = " ".join(doc.split("### Summary")[1].split("### The runs")[0].split())
    assert "(attributed to priority)" in summary
    assert "an inference from two sessions, not a controlled comparison" in summary
    assert "than in attempt 8's `on_first`, which ran at background priority" in summary
    assert "of every earlier session" not in flat
    section = " ".join(
        doc.split("### Normal priority against background priority")[1]
        .split("### The live demo")[0]
        .split()
    )
    assert "attributed to priority, as an inference" in section
    assert "not an A/B of priority" in section
    a8 = _j(A8, "on_first.json")["environment"]
    a15 = _j(AB, "on_first.json")["environment"]
    assert a8["git"] == "53ad645" and round(a8["swap_used_mb_at_start"]) == 7834
    assert f"({round(a8['swap_used_mb_at_start']):,} MB, against" in section
    assert a15["git"] == ADDENDUM_5_MERGED
    assert (
        f"against {round(a15['swap_used_mb_at_start']):,} MB at the start of attempt 15's"
    ) in section
