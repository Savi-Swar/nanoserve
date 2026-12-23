"""The scored T4 session of the int8 GEMV (docs/int8_gemv_t4.md): the
scorer (bench/int8_gemv_t4_summary.py) on hand-made sessions, the Kaggle
script (scripts/kaggle_int8_gemv_t4.py) read without running it, and every
figure the doc states about the second profile, built from its files."""

from __future__ import annotations

import ast
import json
import pathlib
import shlex
import statistics as st

import pytest

from bench import int8_gemv_t4_summary as sm

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "int8_gemv_t4.md"
SCRIPT = ROOT / "scripts" / "kaggle_int8_gemv_t4.py"
PROF = ROOT / "results" / "int8_gemv_t4" / "profile"
REF = "abcdef123456"


def _flat(text: str) -> str:
    return " ".join(text.split())


def _consts(path) -> dict:
    out = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                if isinstance(node.value, ast.JoinedStr):
                    out[node.targets[0].id] = "".join(
                        v.value if isinstance(v, ast.Constant) else "{MODEL}"
                        for v in node.value.values
                    )
    return out


# --- the scorer on hand-made sessions -------------------------------------------


def _ratio(mean, lo=None, hi=None, first=None, second=None):
    return {
        "mean": mean,
        "min": mean if lo is None else lo,
        "max": mean if hi is None else hi,
        "mode_first": mean if first is None else first,
        "mode_second": mean if second is None else second,
        "n_mode_first": 3,
        "per_round": [],
    }


def _write_session(tmp_path, c1=0.62, c8=0.13, calls=500, ppl=13.36, agree=0.984):
    d = tmp_path / "out"
    d.mkdir(parents=True)

    def w(name, obj):
        (d / name).write_text(json.dumps(obj))

    w(
        "setup.result.json",
        {"sha": REF + "0" * 28, "dirty": "", **dict.fromkeys(sm.SETUP_RCS, 0)},
    )
    w("tests.result.json", {"rc": 0, "ok": True})
    w("quality8.result.json", {"rc": 0})
    w("served.result.json", {"rc": 0})
    w(
        sm.QUALITY8_JSON,
        {
            "args": dict(sm.QUALITY8_ARGS, batches=1),
            "results": {
                "none": {"perplexity": 13.35, "top1_agreement": [0.996]},
                "int8": {"perplexity": ppl, "top1_agreement": [agree]},
            },
        },
    )

    def cell(c, r):
        want = sm.SERVED_ARGS["waves"] * c * sm.SERVED_ARGS["max_tokens"]
        rounds = [
            {"arms": {a: {"tokens": want} for a in ("fp16", "int8")}}
            for _ in range(sm.SERVED_ARGS["rounds"])
        ]
        return {"rounds": rounds, "not_done": 0, "ratio": {"int8": r}, "tok_s": {}}

    w(
        sm.SERVED_JSON,
        {
            "args": dict(sm.SERVED_ARGS, label=None),
            "info": {"fp16": {"quant": None}, "int8": {"quant": "int8"}},
            "errors": {},
            "complete": True,
            "int8_gemv": {"kernel_calls": calls, "table_entries": 15},
            "cells": {
                "1": cell(1, c1 if isinstance(c1, dict) else _ratio(c1)),
                "8": cell(8, c8 if isinstance(c8, dict) else _ratio(c8)),
            },
        },
    )
    return d


def _hits(res):
    return {k: v["hit"] for k, v in res["items"].items()}


def test_the_predicted_session_hits_every_item(tmp_path):
    res = sm.summarize(str(_write_session(tmp_path)), REF)
    assert _hits(res) == dict.fromkeys("12345", True)
    assert res["row"]["row"] == "missed"


def test_int8_faster_in_every_c1_round_meets_the_row(tmp_path):
    res = sm.summarize(str(_write_session(tmp_path, c1=_ratio(1.2, lo=1.05))), REF)
    assert res["row"]["row"] == "met" and not res["items"]["5"]["hit"]
    assert not res["items"]["3"]["hit"]  # 1.2 is outside the band
    # one round at or below 1 is not faster in every round
    res = sm.summarize(str(_write_session(tmp_path / "b", c1=_ratio(1.2, lo=1.0))), REF)
    assert res["row"]["row"] == "missed"


def test_quality_outside_the_bar_misses_the_row_even_when_fast(tmp_path):
    res = sm.summarize(
        str(_write_session(tmp_path, c1=_ratio(1.2, lo=1.1), ppl=13.35 * 1.04)), REF
    )
    assert res["row"]["row"] == "missed" and not res["row"]["quality_bar"]
    assert not res["items"]["2"]["hit"]


def test_no_kernel_launch_means_not_called(tmp_path):
    res = sm.summarize(str(_write_session(tmp_path, calls=0)), REF)
    assert not res["items"]["1"]["checks"]["kernel_ran"]
    assert res["row"]["row"] == "not called" and not res["items"]["5"]["hit"]


@pytest.mark.parametrize(
    "c1,hit",
    [
        (_ratio(0.62, first=0.70), False),  # one order outside
        (_ratio(0.55), False),
        (_ratio(0.56), True),
        (_ratio(0.68), True),
    ],
)
def test_item_3_needs_the_mean_and_both_orders_in_band(tmp_path, c1, hit):
    res = sm.summarize(str(_write_session(tmp_path, c1=c1)), REF)
    assert res["items"]["3"]["hit"] is hit


def test_a_missing_session_is_not_called(tmp_path):
    (tmp_path / "out").mkdir()
    res = sm.summarize(str(tmp_path / "out"), REF)
    assert res["row"]["row"] == "not called"
    assert not any(_hits(res).values())


# --- the script -----------------------------------------------------------------


def test_the_script_runs_what_the_scorer_scores():
    c, sc = _consts(SCRIPT), sm
    assert c["QUALITY8_JSON"] == sc.QUALITY8_JSON
    assert c["SERVED_JSON"] == sc.SERVED_JSON
    served = shlex.split(c["SERVED_ARGS"])

    def arg(name):
        return served[served.index(name) + 1]

    assert arg("--engine") == sc.SERVED_ARGS["engine"]
    assert arg("--rounds") == str(sc.SERVED_ARGS["rounds"])
    assert arg("--waves") == str(sc.SERVED_ARGS["waves"])
    assert arg("--max-tokens") == str(sc.SERVED_ARGS["max_tokens"])
    assert arg("--max-batch") == str(sc.SERVED_ARGS["max_batch"])
    assert (
        served[served.index("--modes") + 1 : served.index("--concurrency")]
        == (sc.SERVED_ARGS["modes"])
    )
    i = served.index("--concurrency")
    assert [int(x) for x in served[i + 1 : i + 3]] == sc.SERVED_ARGS["concurrency"]
    q = shlex.split(c["QUALITY_ARGS"])
    assert q[q.index("--gen") + 1] == str(sc.QUALITY8_ARGS["gen"])
    # the table is the profile's, as the bench wrote it
    assert json.loads((ROOT / c["TABLE"]).read_text()) == json.loads(
        (PROF / "int8_gemv_table_t4.json").read_text()
    )
    assert c["CAPS_S"] == {"tests": 300, "quality8": 360, "served": 900}
    # the served cap is at least 2x a pessimistic estimate: int8 at torch's
    # kernel's speed, which took 6.4 min in PR 105's session 2
    s2 = json.loads(
        (ROOT / "results/weight_quant_t4b/session/served.result.json").read_text()
    )
    assert c["CAPS_S"]["served"] >= 2 * s2["part_minutes"] * 60
    assert c["SESSION_S"] <= 0.5 * 3600
    text = SCRIPT.read_text()
    assert 'ENV = {"NANOSERVE_INT8_GEMV_TABLE": TABLE}' in text
    assert 'SHA = os.environ.get("NANOSERVE_SHA", "__SHA__")' in text
    assert text.count('cap("') == 2 and "cap(name)" in text
    assert "env=ENV" in text.split("def quality_part")[1].split("def main")[0]
    assert text.split("def main")[1].count("env=ENV") == 1


# --- the doc --------------------------------------------------------------------


def test_the_prediction_states_the_scorers_bands():
    doc = _flat(DOC.read_text())
    pred = doc[doc.index("## The prediction") :]
    for text in (
        f"int8 over fp16 tokens/s {sm.C1[0]} to {sm.C1[1]}: the mean and each "
        "order's mean",
        f"at concurrency 8, the same {sm.C8[0]} to {sm.C8[1]} |",
        f"int8 perplexity {sm.PPL_RATIO[0]} to {sm.PPL_RATIO[1]} times fp16's, mean "
        f"top-1 agreement at least {sm.AGREE}",
        f"perplexity at most {sm.BAR_PPL} times fp16's, agreement at least "
        f"{sm.BAR_AGREE}",
        f"| 5 | the row: **{sm.PREDICTED_ROW}** |",
        "These bands were set after the profile, and the profile's figures inform them",
        "A harness cap or a harness bug is a recorded miss with no rerun.",
        "(0.222 times fp16 at concurrency 1, 0.068 at 8) and against the 1.74 "
        "ceiling, whatever the outcome",
    ):
        assert text in pred, text


def test_the_profile_outcome_states_the_files():
    doc = _flat(DOC.read_text())
    out = doc[doc.index("## 2026-12-23: the second profile's outcome") :]
    out = out[: out.index("## The prediction")]
    setup = json.loads((PROF / "setup.result.json").read_text())
    tests = json.loads((PROF / "tests.result.json").read_text())
    b = json.loads((PROF / "int8_gemv_bench_t4.json").read_text())
    sv = json.loads((PROF / "int8_gemv_served_profile.json").read_text())
    comp = b["compile"]
    secs = sorted(v["seconds"] for v in comp["done"].values())
    kernel_log = (PROF / "kernel.log").read_text()
    end = max(
        float(x.split(",")[0])
        for x in kernel_log.split('"time":')[1:]
        if x.split(",")[0].replace(".", "").isdigit()
    )
    step = b["step_ms"]
    rows = b["rows"]

    def gbs(arm, M):
        v = [r["gbs_best"][arm] for r in rows if r["M"] == M]
        return min(v), max(v)

    t = {
        c: {a: st.fmean(v) for a, v in sv["cells"][c]["tok_s"].items()}
        for c in sv["cells"]
    }
    r1, r8 = sv["cells"]["1"]["ratio"], sv["cells"]["8"]["ratio"]
    assert setup["sha"].startswith("4403abbb") and setup["dirty"] == ""
    k1, f1, k8 = gbs("kernel", 1), gbs("fp16", 1), gbs("kernel", 8)
    for text in (
        f"the kernel log ends at {end:.0f} s",
        f"**tests:** {tests['last'].split()[0]} passed",
        f"{comp['jobs']} (rows, bias, config) jobs, each under a "
        f"{comp['timeout_s']:.0f} s timeout: {len(comp['timeouts'])} timed out, "
        f"{len(comp['errors'])} failed; the median took "
        f"{secs[len(secs) // 2]:.1f} s and the slowest {secs[-1]:.1f} s",
        *(
            f"| {M} | {step[str(M)]['fp16']:.1f} ms | {step[str(M)]['aten']:.1f} ms | "
            f"{step[str(M)]['kernel']:.1f} ms |"
            for M in (1, 4, 8)
        ),
        f"streamed its int8 weights at {k1[0]:.0f} to {k1[1]:.0f} GB/s, where fp16 "
        f"cuBLAS read its weights at {f1[0]:.0f} to {f1[1]:.0f} GB/s (a device copy "
        f"ran at {b['copy_bandwidth']['gbs']['mean']:.0f})",
        f"At 8 rows the kernel fell to {k8[0]:.0f} to {k8[1]:.0f} GB/s",
        f"int8 decoded at {t['1']['int8']:.1f} tokens/s against fp16's "
        f"{t['1']['fp16']:.1f}, {r1['int8']['mean']:.3f} times "
        f"({r1['int8']['min']:.3f} to {r1['int8']['max']:.3f}), and torch's kernel "
        f"at {t['1']['int8_aten']:.1f}, {r1['int8_aten']['mean']:.3f} times",
        f"8 at a time, {t['8']['int8']:.1f} against {t['8']['fp16']:.1f}, "
        f"{r8['int8']['mean']:.3f} times ({r8['int8']['min']:.3f} to "
        f"{r8['int8']['max']:.3f}), and torch's kernel {r8['int8_aten']['mean']:.3f} "
        "times",
        f"the kernel is {t['1']['int8'] / t['1']['int8_aten']:.1f} times torch's "
        f"kernel one request at a time and {t['8']['int8'] / t['8']['int8_aten']:.1f} "
        "times at 8",
        "2 rounds, fp16 first in both, so no order split",
    ):
        assert text in out, text
    assert all(r["numerics"]["ok"] for r in rows)
    assert all(
        x["arms"] and next(iter(x["arms"])) == "fp16"
        for x in sv["cells"]["1"]["rounds"]
    )
    assert sum(s["count"] for s in rows if s["M"] == 1) == 196
    # the prediction quotes the same served ratios
    pred = doc[doc.index("## The prediction") :]
    assert (
        f"the served ratios {r1['int8']['mean']:.3f} at concurrency 1 and "
        f"{r8['int8']['mean']:.3f} at 8"
    ) in pred


def test_the_doc_states_the_ceiling_from_session_1s_bytes():
    q8 = json.loads(
        (ROOT / "results/weight_quant_t4/session/weight_quant_t4_int8.json").read_text()
    )["results"]
    a, b = q8["none"]["bytes"], q8["int8"]["bytes"]
    doc = _flat(DOC.read_text())
    assert f"{b / 1e6:,.0f} MB of weights against fp16's {a / 1e6:,.0f} MB" in doc
    assert f"{a / 1e6:,.0f} / {b / 1e6:,.0f} = {a / b:.2f} times" in doc


def test_the_outcome_states_the_scored_session():
    doc = _flat(DOC.read_text())
    out = doc[doc.index("## 2026-12-23: the outcome: not called, on my bug") :]
    sess = ROOT / "results" / "int8_gemv_t4" / "session"
    s = json.loads((ROOT / "results" / "int8_gemv_t4" / "summary.json").read_text())
    setup = json.loads((sess / "setup.result.json").read_text())
    tests = json.loads((sess / "tests.result.json").read_text())
    log = (sess / "tests.log").read_text()
    kl = (sess / "kernel.log").read_text()
    end = max(
        float(x.split(",")[0])
        for x in kl.split('"time":')[1:]
        if x.split(",")[0].replace(".", "").isdigit()
    )
    # the summary is the scorer's on the committed session files
    assert sm.summarize(str(sess), "5dce0c05")["items"] == s["items"]
    assert s["row"]["row"] == "not called"
    assert {k: v["hit"] for k, v in s["items"].items()} == dict.fromkeys("12345", False)
    assert setup["sha"] == "5dce0c0540742d9d0e8cacef3486815434ddc849"
    assert tests["last"].startswith("1 failed, 52 passed")
    assert "{'kernel_calls': 27} != {'kernel_calls': 0}" in log
    assert "FAILED" not in log or "test_the_file_records_the_int8_gemv_launches" in log
    assert not (sess / "served.result.json").exists()
    assert not (sess / "quality8.result.json").exists()
    for text in (
        f"its kernel log ends at {end:.0f} s",
        "52 passed, 1 failed",
        "`test_the_file_records_the_int8_gemv_launches`",
        "had launched the kernel 27 times",
        "the row is **not called**",
        "a harness bug is a recorded miss with no rerun",
        "The kernel and the scorer are unchanged.",
    ):
        assert text in out, text


def test_the_addendum_states_the_order_check_and_the_only_change():
    doc = _flat(DOC.read_text())
    add = doc[doc.index("## 2026-12-23 addendum: a second registered session") :]
    o = ROOT / "results" / "int8_gemv_t4" / "order_check"
    plain, dirty = (o / "plain.log").read_text(), (o / "dirty.log").read_text()
    old = (o / "dirty_on_5dce0c05_harness.log").read_text()
    assert plain.strip().splitlines()[-1].startswith("27 passed, 26 skipped")
    assert dirty.strip().splitlines()[-1].startswith("27 passed, 26 skipped")
    assert "dirty counters set" in dirty
    assert old.strip().splitlines()[-1].startswith("1 failed, 26 passed, 26 skipped")
    assert "{'kernel_calls': 27} != {'kernel_calls': 0}" in old
    # the Kaggle tests part ran the same 53 tests (52 passed, 1 failed)
    s1 = json.loads(
        (ROOT / "results/int8_gemv_t4/session/tests.result.json").read_text()
    )
    assert s1["last"].startswith("1 failed, 52 passed")
    for text in (
        "Session 1's outcome above stays as written and stays primary: it is not "
        "called.",
        "`test_the_file_records_the_int8_gemv_launches`, now sets the counter to 27",
        f"concurrency 1: {sm.C1[0]} to {sm.C1[1]}; concurrency 8: {sm.C8[0]} to "
        f"{sm.C8[1]}",
        f"row prediction, **{sm.PREDICTED_ROW}**",
        "27 passed, 26 skipped",
        "If session 2 fails on a harness or test bug, it is recorded as not called.",
    ):
        assert text in add, text


def _break(d, what):
    sv = d / sm.SERVED_JSON
    j = json.loads(sv.read_text())
    if what == "table":
        j["int8_gemv"]["table_entries"] = 0
    elif what == "not_done":
        j["cells"]["8"]["not_done"] = 1
    elif what == "rounds":
        j["cells"]["1"]["rounds"].pop()
    elif what == "tokens":
        j["cells"]["8"]["rounds"][0]["arms"]["int8"]["tokens"] -= 1
    elif what == "complete":
        j["complete"] = False
    elif what == "arm":
        j["cells"]["1"]["rounds"][0]["arms"].pop("fp16")
    elif what == "errors":
        j["errors"] = {"int8": "boom"}
    elif what in ("sha", "clean"):
        st_ = json.loads((d / "setup.result.json").read_text())
        st_.update({"sha": "f" * 40} if what == "sha" else {"dirty": " M x"})
        (d / "setup.result.json").write_text(json.dumps(st_))
        return
    elif what == "served_args":
        j["args"]["rounds"] = 5
    elif what == "quality_args":
        q = d / sm.QUALITY8_JSON
        qj = json.loads(q.read_text())
        qj["args"]["gen"] = 32
        q.write_text(json.dumps(qj))
        return
    sv.write_text(json.dumps(j))


@pytest.mark.parametrize(
    "what",
    [
        "table",
        "not_done",
        "rounds",
        "tokens",
        "complete",
        "arm",
        "errors",
        "sha",
        "clean",
        "served_args",
        "quality_args",
    ],
)
def test_each_item_1_check_fails_the_session(tmp_path, what):
    d = _write_session(tmp_path)
    _break(d, what)
    res = sm.summarize(str(d), REF)
    assert not res["items"]["1"]["hit"]
    assert res["row"]["row"] == "not called"


def test_item_3_needs_the_second_order_in_band(tmp_path):
    res = sm.summarize(str(_write_session(tmp_path, c1=_ratio(0.62, second=0.50))), REF)
    assert not res["items"]["3"]["hit"]
    res = sm.summarize(
        str(_write_session(tmp_path / "b", c8=_ratio(0.13, second=0.20))), REF
    )
    assert not res["items"]["4"]["hit"] and res["items"]["3"]["hit"]


def test_session_2s_outcome_is_the_scorers_and_stays_secondary():
    doc = _flat(DOC.read_text())
    out = doc[doc.index("## 2026-12-23: session 2's outcome (secondary)") :]
    base = ROOT / "results" / "int8_gemv_t4"
    sess = base / "session2"
    s = json.loads((base / "summary2.json").read_text())
    assert sm.summarize(str(sess), "fc1be1b1") == s
    setup = json.loads((sess / "setup.result.json").read_text())
    assert setup["sha"] == "fc1be1b181dfd1b4a2e3abcfc505e3a8fda0f98b"
    assert setup["dirty"] == ""
    # session 1 stays primary and unchanged
    s1 = json.loads((base / "summary.json").read_text())
    assert s1["row"]["row"] == "not called"
    it = s["items"]
    q, c1, c8 = it["2"], it["3"], it["4"]
    sv = json.loads((sess / sm.SERVED_JSON).read_text())
    t = {c: {a: st.fmean(v) for a, v in sv["cells"][c]["tok_s"].items()} for c in "18"}
    kl = (sess / "kernel.log").read_text()
    end = max(
        float(x.split(",")[0])
        for x in kl.split('"time":')[1:]
        if x.split(",")[0].replace(".", "").isdigit()
    )
    tests = json.loads((sess / "tests.result.json").read_text())
    assert {k: v["hit"] for k, v in it.items()} == dict.fromkeys("12345", True)
    assert s["row"]["row"] == "missed"
    assert all(r["arms"] for r in sv["cells"]["1"]["rounds"])
    for text in (
        "**Session 1's \"not called\" stays the row's scored outcome.**",
        "it hitting item 5 does not make the frozen prediction's item 5 hit",
        f"Its kernel log ends at {end:.0f} s, about {end / 3600:.2f} GPU-hours",
        f"tests {tests['last'].split()[0]} passed",
        f"the kernel launched {s['unscored']['int8_gemv']['kernel_calls']:,} times at "
        f"the {s['unscored']['int8_gemv']['table_entries']}-shape table",
        f"| {q['ppl_ratio']:.4f} ({q['ppl']:.3f} against {q['ppl_fp16']:.3f}), "
        f"agreement {q['agreement']:.3f} | yes |",
        f"| {c1['mean']:.3f} ({c1['min']:.3f} to {c1['max']:.3f}); int8 first "
        f"{c1['mode_first']:.3f}, fp16 first {c1['mode_second']:.3f} | yes |",
        f"| {c8['mean']:.3f} ({c8['min']:.3f} to {c8['max']:.3f}); int8 first "
        f"{c8['mode_first']:.3f}, fp16 first {c8['mode_second']:.3f} | yes |",
        f"decoded at {t['1']['int8']:.1f} tokens/s against fp16's {t['1']['fp16']:.1f}; "
        f"8 at a time, at {t['8']['int8']:.1f} against {t['8']['fp16']:.1f}",
        f"{q['bytes'] / 1e6:,.0f} MB of weights against fp16's "
        f"{q['bytes_fp16'] / 1e6:,.0f} MB",
        f"perplexity {sm.PPL_RATIO[0]} to {sm.PPL_RATIO[1]} times fp16's and top-1 "
        f"agreement at least {sm.AGREE}",
        "Its kernel log ends at 543 s, which is 0.15.",
    ):
        assert text in out, text
    # the row's GPU total by kernel logs
    logs = [543, 577, 112, end]
    assert f"0.15 + 0.16 + 0.03 + 0.10 = {sum(logs) / 3600:.2f} hours" in out
