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
    assert "[ $d -eq 0 ] && awk" in driver and "&& { settled=1; break; }" in driver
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
        "[ $d -eq 0 ] && awk -v l=$l 'BEGIN{exit !(l<=2.5)}' && [ -z \"$h\" ]"
        " && { settled=1; break; }" in loop
    )
    assert "l=$(sysctl -n vm.loadavg | awk '{print $2}'); h=$(hot)" in loop
    assert "load1=$l hot=[$h]" in loop
    hard_line = next(ln for ln in driver.splitlines() if "HARD taken:" in ln)
    assert "load1=" in hard_line and "hot=[$(hot)]" in hard_line
