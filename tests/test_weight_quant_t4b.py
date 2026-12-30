"""Session 2 of weight-only int8 on the served T4 engine: the scorer
(bench/weight_quant_t4b_summary.py) on hand-made sessions, the addendum in
docs/weight_quant_t4.md against the scorer's bands and the committed files
it cites, and the Kaggle script (scripts/kaggle_weight_quant_t4b.py), read
without running it."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re

import pytest

from bench import weight_quant_served as wq
from bench import weight_quant_t4b_summary as qb
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "weight_quant_t4.md"
SCRIPT = ROOT / "scripts" / "kaggle_weight_quant_t4b.py"
S1 = ROOT / "results" / "weight_quant_t4" / "session"
SHA = "b" * 40


def _cell(c, ratio, per_round=None, tokens=None):
    tokens = tokens if tokens is not None else qb.SERVED_ARGS["waves"] * c * 48
    perms = wq.orders(("fp16", "int8"))
    rounds = []
    for r in range(6):
        x = per_round[r] if per_round else ratio
        res = {
            a: {"tok_s": 100.0 * (x if a == "int8" else 1.0), "tokens": tokens}
            for a in ("fp16", "int8")
        }
        rounds.append({"round": r, "order": list(perms[r % 2]), "arms": res})
    return {
        "rounds": rounds,
        "ratio": {"int8": wq.ratios(rounds, "int8")},
        "tok_s": {a: [x["arms"][a]["tok_s"] for x in rounds] for a in ("fp16", "int8")},
        "not_done": 0,
    }


def _session(
    tmp_path,
    *,
    c1=0.37,
    c8=0.32,
    c1_rounds=None,
    served_args=None,
    setup=None,
    tests_ok=True,
    rc=0,
    complete=True,
    tokens=None,
    errors=None,
    drop=(),
):
    d = tmp_path / "out"
    d.mkdir(parents=True, exist_ok=True)
    sv = {
        "args": {**qb.SERVED_ARGS, "label": None, "out": "x", **(served_args or {})},
        "environment": {"gpu": "Tesla T4", "capability": [7, 5]},
        "complete": complete,
        "arms": ["fp16", "int8"],
        "errors": errors or {},
        "info": {"fp16": {"quant": None}, "int8": {"quant": "int8"}},
        "cells": {
            "1": _cell(1, c1, c1_rounds, tokens),
            "8": _cell(8, c8, None, tokens),
        },
    }
    files = {
        "setup.result.json": {
            "sha": SHA,
            "dirty": "",
            **{k: 0 for k in qb.SETUP_RCS},
            **(setup or {}),
        },
        "tests.result.json": {"rc": 0, "ok": tests_ok},
        "served.result.json": {"rc": rc},
        qb.SERVED_JSON: sv,
    }
    for name, obj in files.items():
        if name not in drop:
            (d / name).write_text(json.dumps(obj))
    return str(d)


def _score(tmp_path, **kw):
    return qb.summarize(_session(tmp_path, **kw), SHA[:12])


def test_a_session_as_predicted_hits_every_item(tmp_path):
    res = _score(tmp_path)
    assert {k: v["hit"] for k, v in res["items"].items()} == {
        "1": True,
        "2": True,
        "3": True,
        "4": True,
    }
    assert res["row"]["row"] == qb.PREDICTED_ROW == "missed"


@pytest.mark.parametrize(
    "kw,check",
    [
        ({"setup": {"sha": "f" * 40}}, "sha"),
        ({"setup": {"dirty": " M x"}}, "clean"),
        ({"setup": {"rc_sync": 1}}, "setup_rc"),
        ({"tests_ok": False}, "tests"),
        ({"rc": 124}, "served_rc"),
        ({"served_args": {"waves": 8}}, "served_as_written"),
        ({"served_args": {"max_tokens": 128}}, "served_as_written"),
        ({"served_args": {"engine": "paged"}}, "served_as_written"),
        ({"errors": {"int8@c8": "boom"}}, "int8_served"),
        ({"complete": False}, "complete"),
        ({"tokens": 40}, "rounds"),
    ],
)
def test_each_check_of_item_1_fails_alone(tmp_path, kw, check):
    res = _score(tmp_path, **kw)
    checks = res["items"]["1"]["checks"]
    assert [k for k, v in checks.items() if not v] == [check], checks
    assert res["row"]["row"] == "not called" and not res["items"]["4"]["hit"]


def test_a_file_cut_short_is_not_called(tmp_path):
    d = pathlib.Path(_session(tmp_path, complete=False))
    sv = json.loads((d / qb.SERVED_JSON).read_text())
    sv["cells"]["8"]["rounds"] = sv["cells"]["8"]["rounds"][:2]
    (d / qb.SERVED_JSON).write_text(json.dumps(sv))
    res = qb.summarize(str(d), SHA[:12])
    assert not res["items"]["1"]["checks"]["rounds"]
    assert res["row"]["row"] == "not called"
    assert res["unscored"]["rounds_written"] == {"1": 6, "8": 2}


def test_a_missing_session_does_not_raise(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    assert qb.summarize(str(d), SHA[:12])["row"]["row"] == "not called"


def test_every_c1_round_faster_meets_the_row(tmp_path):
    per = [1.2, 1.2, 1.2, 1.0001, 1.2, 1.2]
    res = _score(tmp_path, c1_rounds=per)
    assert res["row"]["row"] == "met" and not res["items"]["4"]["hit"]
    per[3] = 1.0
    assert _score(tmp_path / "b", c1_rounds=per)["row"]["row"] == "missed"


def test_the_size_items_do_not_decide_the_row(tmp_path):
    res = _score(tmp_path, c1=0.9, c8=0.9)
    assert not res["items"]["2"]["hit"] and not res["items"]["3"]["hit"]
    assert res["row"]["row"] == "missed" and res["items"]["4"]["hit"]


def test_each_order_must_be_in_band(tmp_path):
    first = [
        p["mode_first"] for p in wq.ratios(_cell(1, 1.0)["rounds"], "int8")["per_round"]
    ]
    per = [0.62 if f else 0.30 for f in first]  # mean 0.46, in band
    it = _score(tmp_path, c1_rounds=per)["items"]["2"]
    assert qb.C1[0] <= it["mean"] <= qb.C1[1]
    assert it["mode_first"] == pytest.approx(0.62) and not it["hit"]


# --- the script, read -----------------------------------------------------------


def _script():
    spec = importlib.util.spec_from_file_location("kaggle_weight_quant_t4b", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_script_runs_what_the_scorer_expects():
    m = _script()
    a = vars(wq.parse_args(m.SERVED_ARGS.split()))
    assert {k: a[k] for k in qb.SERVED_ARGS} == qb.SERVED_ARGS
    assert m.SERVED_JSON == qb.SERVED_JSON and m.SHA == "__SHA__"
    assert [m.CAPS_S[k] // 60 for k in ("tests", "served")] == [12, 30]
    assert "weight_quant_study" not in SCRIPT.read_text()  # no quality step
    assert "int4" not in m.SERVED_ARGS


# --- the addendum ---------------------------------------------------------------


def _addendum() -> str:
    text = DOC.read_text()
    i = text.index("## 2026-12-23: session 2, the prediction")
    j = text.find("## 2026-12-23: session 2, the outcome", i)
    return text[i : j if j > 0 else None]


def _flat() -> str:
    return re.sub(r" +\|", " |", " ".join(_addendum().split()))


def test_the_addendum_follows_session_1s_outcome():
    text = DOC.read_text()
    assert text.index("## 2026-12-23: the outcome") < text.index(
        "## 2026-12-23: session 2, the prediction"
    )
    assert re.findall(r"^\| (\d) +\|", _addendum(), re.M) == ["1", "2", "3", "4"]


def test_the_addendum_states_the_scorers_bands_and_rules():
    flat = _flat()
    for text in (
        f"at concurrency 1, int8 over fp16 tok/s is {qb.C1[0]:.2f} to {qb.C1[1]:.2f} in "
        "the mean and in each order (point estimate 0.37)",
        f"at concurrency 8, the same ratio is {qb.C8[0]:.2f} to {qb.C8[1]:.2f} in the "
        "mean and in each order (point estimate 0.32)",
        f"| 4 | the row: {qb.PREDICTED_ROW} |",
        "Session 1 stays the primary result for this row: not called.",
        "The README reports both sessions.",
        "The bands below were set after seeing it, and are sized from what is expected, "
        "not from what would pass",
        "so the row is predicted missed",
        "every arm 2 x concurrency x 48 tokens",
        "marks its file complete",
        "A harness cap or a harness bug is not a host failure: it is recorded as a miss "
        "for this attempt, and there is no third session.",
        "int4 (not run: sm75; not retried)",
        "The served cap is 30 minutes, a 2.1 times margin.",
        "the tests (cap 12 minutes)",
    ):
        assert text in flat, text


def test_the_addendums_session_is_the_scripts():
    m = _script()
    sec = _addendum().split("## Session 2")[1].split("| item |")[0]
    assert re.findall(r"`(tests/test_[a-z0-9_]+\.py)`", sec) == re.findall(
        r"tests/test_[a-z0-9_]+\.py", m.TESTS
    )
    flat = " ".join(sec.split())
    args = m.SERVED_ARGS.split()
    for k, v in zip(args, args[1:] + [""]):
        if k.startswith("--") and k != "--model":
            want = f"`{k} {v}`" if not v.startswith("--") else f"`{k}`"
            if k == "--concurrency":
                want = "`--concurrency 1 8`"
            assert want in flat, want


def test_the_addendums_figures_are_the_committed_files():
    q8 = json.loads((S1 / "weight_quant_t4_int8.json").read_text())["results"]
    e8 = q8["int8"]["speed"]["1"][0]["tok_s"]
    e16 = q8["none"]["speed"]["1"][0]["tok_s"]
    g = json.loads((ROOT / "results" / "gemv_c1" / "summary.json").read_text())
    c1 = g["session"]["cells"]["1"]["vllm_first"]["gemv"]["mean"]
    f = json.loads((ROOT / "results" / "fused_default" / "summary.json").read_text())
    c8 = f["session"]["cells"]["8"]["vllm_first"]["default"]["mean"]
    step16, step8 = 1e3 / e16, 1e3 / e8
    kernel = step8 - step16 - 6.0
    graphed = 1e3 / c1 + kernel
    a = qb.SERVED_ARGS
    toks = {c: a["rounds"] * a["waves"] * c * a["max_tokens"] for c in a["concurrency"]}
    pess = sum(t / e8 + t / e16 for t in toks.values())
    minutes = (pess + 300) / 60
    got = {
        "eager": (f"{e8:.1f}", f"{e16:.1f}", f"{e8 / e16:.2f}"),
        "steps": (f"{step16:.2f}", f"{step8:.2f}", f"{step8 - step16:.1f}"),
        "kernel": (
            f"{kernel:.1f}",
            f"{1e3 / c1:.2f}",
            f"{graphed:.1f}",
            f"{1e3 / c1 / graphed:.2f}",
        ),
        "c8": f"{8e3 / c8:.1f}",
        "cap": (f"{pess:.0f}", f"{minutes:.1f}", f"{30 / minutes:.1f}"),
    }
    assert got == {
        "eager": ("14.5", "25.1", "0.58"),
        "steps": ("39.77", "69.08", "29.3"),
        "kernel": ("23.3", "13.80", "37.1", "0.37"),
        "c8": "16.3",
        "cap": ("564", "14.4", "2.1"),
    }
    assert 196 * 3 == 588
    flat = _flat()
    for text in (
        "int8 decoded at 14.5 tokens/s and fp16 at 25.1 at batch 1 in the quality step, "
        "0.58 times",
        "an fp16 step took 39.77 ms and an int8 step 69.08 ms, 29.3 ms more",
        "three extra casts on each of 196 projections, 588 small kernels",
        "The rest, about 23.3 ms, is kernel time the graph keeps",
        "fp16 step at concurrency 1 takes 13.80 ms",
        "an int8 step should take about 37.1 ms: 0.37 times fp16's tokens/s",
        "(fp16 16.3 ms a step)",
        "the 6 rounds would take 564 s; with 5 minutes to load both models and capture "
        "the graphs, 14.4 minutes",
    ):
        assert text in flat, text
    assert qb.C1[0] < 1e3 / c1 / graphed < qb.C1[1]


# --- frozen at the push ---------------------------------------------------------

ADDENDUM_END = (
    16491  # the doc's bytes at PUSHED, session 1's outcome and session 2's prediction
)
PUSHED = "f2b120eb61d5efc2702a2e4af2606566974cccf4"
# sha256 of the doc at PUSHED (git show PUSHED:docs/weight_quant_t4.md | shasum -a 256)
ADDENDUM_SHA256 = "d711a061c8cbaa82e26f31164043f818e424409fdc9e9044fa26f3e8b6d5840c"


def test_the_addendum_scorer_and_script_are_the_pushed_bytes():
    import hashlib
    import subprocess

    data = DOC.read_bytes()
    assert hashlib.sha256(data[:ADDENDUM_END]).hexdigest() == ADDENDUM_SHA256
    assert len(data) == ADDENDUM_END or data[ADDENDUM_END:].startswith(
        b"\n## 2026-12-2"
    )
    for path in (
        "bench/weight_quant_t4b_summary.py",
        "scripts/kaggle_weight_quant_t4b.py",
    ):
        pushed = subprocess.run(
            ["git", "show", f"{PUSHED}:{path}"],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout
        assert (ROOT / path).read_bytes() == pushed, path


# --- the outcome ----------------------------------------------------------------

RES2 = ROOT / "results" / "weight_quant_t4b"


def _outcome2() -> str:
    text = DOC.read_text()
    return re.sub(
        r" +\|",
        " |",
        " ".join(text[text.index("## 2026-12-23: session 2, the outcome") :].split()),
    )


def test_the_summary_is_the_frozen_scorers_output_on_session_2():
    got = qb.summarize(str(RES2 / "session"), PUSHED[:12])
    assert json.loads(json.dumps(got)) == json.loads(
        (RES2 / "summary.json").read_text()
    )
    s = json.loads((RES2 / "session" / "setup.result.json").read_text())
    assert s["sha"] == s["sha_pinned"] == PUSHED and s["dirty"] == ""
    assert {k: v["hit"] for k, v in got["items"].items()} == {
        "1": True,
        "2": False,
        "3": False,
        "4": True,
    }
    assert got["row"]["row"] == "missed" and got["row"]["c1_max"] < 1.0


def test_session_2s_outcome_states_the_files():
    import statistics as st

    summ = json.loads((RES2 / "summary.json").read_text())
    sv = json.loads((RES2 / "session" / qb.SERVED_JSON).read_text())
    srv = json.loads((RES2 / "session" / "served.result.json").read_text())
    tests = json.loads((RES2 / "session" / "tests.result.json").read_text())
    q8 = json.loads((S1 / "weight_quant_t4_int8.json").read_text())["results"]
    i2, i3 = summ["items"]["2"], summ["items"]["3"]
    t = {c: {a: v for a, v in sv["cells"][c]["tok_s"].items()} for c in ("1", "8")}
    m = {c: {a: st.fmean(v) for a, v in t[c].items()} for c in t}
    eager8 = 1e3 / q8["int8"]["speed"]["1"][0]["tok_s"]
    s1_minutes = json.loads((S1 / "served.result.json").read_text())["minutes"]
    s1_load = sum(max(c, 2) * 16 + 6 * 8 * c * 128 for c in (1, 8))
    s1_min = (
        (2 * 16 + 6 * 8 * 128) / m["1"]["int8"]
        + (8 * 16 + 6 * 64 * 128) / m["8"]["int8"]
    ) / 60
    assert all(x < 1.0 for x in (i2["max"], i3["max"]))
    assert sv["complete"] is True and srv["rc"] == 0
    flat = _outcome2()
    for text in (
        f"for {srv['minutes']} minutes",
        f"{tests['last'].split()[0]} tests passed",
        "the row is **missed**, as predicted. Session 1 stays the primary result (not called)",
        f"| 2 | at concurrency 1, int8 over fp16 0.25 to 0.60 | {i2['mean']:.3f} "
        f"({i2['min']:.3f} to {i2['max']:.3f}; int8 first {i2['mode_first']:.3f}, after "
        f"{i2['mode_second']:.3f}) | no |",
        f"| 3 | at concurrency 8, the same 0.15 to 0.55 | {i3['mean']:.3f} "
        f"({i3['min']:.3f} to {i3['max']:.3f}; int8 first {i3['mode_first']:.3f}, after "
        f"{i3['mode_second']:.3f}) | no |",
        "| 1 | session 2 runs as written | as written, complete, 12 of 12 rounds | yes |",
        "| 4 | the row: missed | missed | yes |",
        f"int8 decoded at {m['1']['int8']:.1f} tokens/s ({min(t['1']['int8']):.1f} to "
        f"{max(t['1']['int8']):.1f} over the rounds) against fp16's {m['1']['fp16']:.1f} "
        f"({min(t['1']['fp16']):.1f} to {max(t['1']['fp16']):.1f}); 8 at a time, "
        f"{m['8']['int8']:.1f} against {m['8']['fp16']:.1f}",
        f"int8 is {1 / i2['mean']:.1f} times slower than fp16 at concurrency 1 and "
        f"{1 / i3['mean']:.1f} times slower at 8",
        "**This is a negative result.**",
        f"{q8['int8']['bytes'] / 1e6:,.0f} MB of weights against "
        f"{q8['none']['bytes'] / 1e6:,.0f} MB",
        f"{1e3 / m['1']['int8']:.1f} ms at concurrency 1 (from its tokens/s, prefill "
        f"included), is no shorter than its eager step in session 1 ({eager8:.2f} ms)",
        f"a step of 8 tokens takes {8e3 / m['8']['int8']:.1f} ms, "
        f"{(8e3 / m['8']['int8']) / (1e3 / m['1']['int8']):.1f} times the time at 1, where "
        f"fp16's grows from {1e3 / m['1']['fp16']:.1f} to {8e3 / m['8']['fp16']:.1f} ms",
        f"session 1's served load (about {round(s1_load, -3):,.0f} tokens per arm) would "
        f"have needed about {s1_min:.0f} minutes for the int8 arm alone",
        "it is an estimate from session 2's rates, not a measurement in session 1",
        f"The two sessions ran for {s1_minutes} and {srv['minutes']} minutes, about "
        f"{(s1_minutes + srv['minutes']) / 60:.1f} GPU-hours together, under the 1.2 cap",
        "a 7B model in fp16 does not fit a 16 GB T4, and the Modal spend limit is $0.",
    ):
        assert text in flat, text
    assert 1e3 / m["1"]["int8"] >= eager8  # "no shorter"
    for word in ("row met", "is met", "would have hit", "a speedup"):
        assert word not in flat, word


def test_the_readme_states_session_2():
    summ = json.loads((RES2 / "summary.json").read_text())
    sv = json.loads((RES2 / "session" / qb.SERVED_JSON).read_text())
    i2, i3 = summ["items"]["2"], summ["items"]["3"]

    def mean(c, a):
        v = sv["cells"][c]["tok_s"][a]
        return sum(v) / len(v)

    readme = " ".join((ROOT / "README.md").read_text().split())

    # against nanoserve (tests/readme_numbers.json): int8's ratio and tok/s
    # round down, the fp16 baseline's tok/s up
    def down(v, fmt="{:.3f}"):
        return directed(v, fmt, "down")

    def up(v):
        return directed(v, "{:.1f}", "up")

    for text in (
        "The second, registered after seeing the first, ran as written and missed the "
        "row, as it predicted",
        f"int8 decoded at {down(i2['mean'])} times fp16's tokens/s one request at a time "
        f"({down(mean('1', 'int8'), '{:.1f}')} against {up(mean('1', 'fp16'))}; "
        f"{down(i2['min'])} to {down(i2['max'])} over 6 rounds in both orders) and "
        f"{down(i3['mean'])} times at 8 "
        f"({down(mean('8', 'int8'), '{:.1f}')} against {up(mean('8', 'fp16'))})",
        "weight-only int8 saves memory and costs speed",
        "Read from its source, torch 2.15's CUDA int8 kernel computes one output per "
        "thread, which fits these figures; on this card",
        "and int4 not running at all (torch has no int4 kernel for the T4's compute "
        "capability 7.5; 0 of 196 projections converted)",
        "[session 2](results/weight_quant_t4b/summary.json)",
    ):
        assert text in readme, text
