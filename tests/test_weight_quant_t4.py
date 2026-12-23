"""bench/weight_quant_t4_summary.py on hand-made sessions, the prediction
(docs/weight_quant_t4.md) against the scorer's bands and the committed files
it cites, and the Kaggle script (scripts/kaggle_weight_quant_t4.py), read
without running it."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re

import pytest

from bench import weight_quant_served as wq
from bench import weight_quant_study as ws
from bench import weight_quant_t4_summary as qs

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "weight_quant_t4.md"
SCRIPT = ROOT / "scripts" / "kaggle_weight_quant_t4.py"
SHA = "e" * 40


def _cell(c, ratio, arms=("fp16", "int8"), tokens=None, per_round=None):
    """Six rounds; int8 at `ratio` (or per_round[r]) times fp16's tok/s."""
    tokens = tokens if tokens is not None else 8 * c * 128
    perms = wq.orders(tuple(arms))
    orders = [list(perms[r % len(perms)]) for r in range(6)]
    rounds = []
    for r, order in enumerate(orders):
        x = per_round[r] if per_round else ratio
        res = {
            a: {"tok_s": 100.0 * (x if a == "int8" else 1.0), "tokens": tokens}
            for a in arms
        }
        rounds.append({"round": r, "order": order, "arms": res})
    return {
        "rounds": rounds,
        "ratio": {"int8": wq.ratios(rounds, "int8")},
        "tok_s": {a: [x["arms"][a]["tok_s"] for x in rounds] for a in arms},
        "not_done": 0,
    }


def _session(
    tmp_path,
    *,
    c1=1.25,
    c8=0.9,
    c1_rounds=None,
    ppl=13.37,
    agree=0.99,
    served_args=None,
    q_args=None,
    rc4=1,
    setup=None,
    tests_ok=True,
    rc=0,
    tokens=None,
    drop=(),
):
    d = tmp_path / "out"
    d.mkdir(parents=True, exist_ok=True)
    arms = ("fp16", "int8")
    sv = {
        "args": {**qs.SERVED_ARGS, "label": None, "out": "x", **(served_args or {})},
        "environment": {"gpu": "Tesla T4", "capability": [7, 5]},
        "arms": list(arms),
        "errors": {},
        "info": {a: {"quant": None if a == "fp16" else a} for a in arms},
        "cells": {
            "1": _cell(1, c1, arms, tokens, c1_rounds),
            "8": _cell(8, c8, arms, tokens),
        },
    }
    q8 = {
        "args": {**qs.QUALITY8_ARGS, "label": "t4_int8", **(q_args or {})},
        "results": {
            "none": {"perplexity": 13.36, "top1_agreement": [1.0] * 4, "bytes": 3},
            "int8": {"perplexity": ppl, "top1_agreement": [agree] * 4, "bytes": 2},
        },
    }
    files = {
        "setup.result.json": {
            "sha": SHA,
            "dirty": "",
            **{k: 0 for k in qs.SETUP_RCS},
            **(setup or {}),
        },
        "tests.result.json": {"rc": 0, "ok": tests_ok},
        "quality8.result.json": {"rc": 0},
        "quality4.result.json": {"rc": rc4},
        "served.result.json": {"rc": rc},
        qs.QUALITY8_JSON: q8,
        qs.SERVED_JSON: sv,
    }
    for name, obj in files.items():
        if name not in drop:
            (d / name).write_text(json.dumps(obj))
    return str(d)


def _score(tmp_path, **kw):
    return qs.summarize(_session(tmp_path, **kw), SHA[:12])


def test_a_session_as_predicted_hits_every_item(tmp_path):
    res = _score(tmp_path)
    assert {k: v["hit"] for k, v in res["items"].items()} == {
        str(i): True for i in range(1, 6)
    }, res["items"]
    assert res["row"]["row"] == qs.PREDICTED_ROW == "met"


@pytest.mark.parametrize(
    "kw,check",
    [
        ({"setup": {"sha": "f" * 40}}, "sha"),
        ({"setup": {"dirty": " M x"}}, "clean"),
        ({"setup": {"rc_sync": 1}}, "setup_rc"),
        ({"tests_ok": False}, "tests"),
        ({"q_args": {"gen": 16}}, "quality_as_written"),
        ({"rc": 124}, "served_rc"),
        ({"served_args": {"engine": "paged"}}, "served_as_written"),
        ({"served_args": {"rounds": 5}}, "served_as_written"),
        ({"served_args": {"device": "cpu"}}, "served_as_written"),
        ({"tokens": 100}, "rounds"),
    ],
)
def test_each_check_of_item_1_fails_alone(tmp_path, kw, check):
    res = _score(tmp_path, **kw)
    checks = res["items"]["1"]["checks"]
    assert [k for k, v in checks.items() if not v] == [check], checks
    assert res["row"]["row"] == "not called"


def test_int4_is_recorded_not_scored(tmp_path):
    def status(sub, **kw):
        res = _score(tmp_path / sub, **kw)
        assert set(res["items"]) == {"1", "2", "3", "4", "5"}
        assert res["row"]["row"] == "met"  # int4 never moves the row
        return res["unscored"]["int4"]["status"]

    assert status("a", rc4=1, setup={"capability": "(7, 5)"}) == "not run: sm75"
    assert status("b", rc4=1, setup={"capability": "(8, 9)"}) == "failed: rc 1"
    assert status("c", rc4=0) == "ran"
    assert status("d", drop=("quality4.result.json",)) == "missing"


def test_a_missing_served_file_is_not_called(tmp_path):
    res = _score(tmp_path, drop=(qs.SERVED_JSON,))
    assert not res["items"]["1"]["hit"] and res["row"]["row"] == "not called"


def test_one_round_at_or_below_fp16_misses_the_row(tmp_path):
    per = [1.3, 1.3, 1.3, 1.0, 1.3, 1.3]
    res = _score(tmp_path, c1_rounds=per)
    assert res["items"]["3"]["hit"]  # the mean and both orders are in band
    assert res["row"]["row"] == "missed" and not res["items"]["5"]["hit"]
    per[3] = 1.0001
    assert _score(tmp_path / "b", c1_rounds=per)["row"]["row"] == "met"


@pytest.mark.parametrize("kw", [{"ppl": 13.36 * 1.031}, {"agree": 0.949}])
def test_the_quality_bar_decides_too(tmp_path, kw):
    res = _score(tmp_path, **kw)
    assert res["row"]["row"] == "missed" and not res["row"]["quality_bar"]


def test_the_quality_bar_holds_at_its_edges(tmp_path):
    res = _score(tmp_path, ppl=13.36 * 1.029, agree=0.951)
    assert res["row"]["quality_bar"] and res["row"]["row"] == "met"
    assert not res["items"]["2"]["hit"]  # outside the predicted band, inside the bar


def test_the_size_items_do_not_decide_the_row(tmp_path):
    res = _score(tmp_path, c1=1.8, c8=0.3, rc4=0)
    assert not any(res["items"][k]["hit"] for k in ("3", "4"))
    assert res["row"]["row"] == "met"


def test_a_ratio_in_band_in_one_order_only_misses_item_3(tmp_path):
    # the two orders alternate, fp16 first in round 1
    first = [wq.ratios(_cell(1, 1.0)["rounds"], "int8")["per_round"][r]["mode_first"]
             for r in range(6)]  # fmt: skip
    per = [1.7 if f else 1.1 for f in first]
    it = _score(tmp_path, c1_rounds=per)["items"]["3"]
    assert it["mode_first"] == pytest.approx(1.7) and it[
        "mode_second"
    ] == pytest.approx(1.1)
    assert _in_band(it["mean"]) and not it["hit"]


def _in_band(x):
    return qs.C1[0] <= x <= qs.C1[1]


def test_a_missing_session_is_not_called_and_does_not_raise(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    res = qs.summarize(str(d), SHA[:12])
    assert res["row"]["row"] == "not called"


# --- the Kaggle script, read ------------------------------------------------


def _script():
    spec = importlib.util.spec_from_file_location("kaggle_weight_quant_t4", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_script_runs_what_the_scorer_expects():
    m = _script()
    a = vars(wq.parse_args(m.SERVED_ARGS.split()))
    assert {k: a[k] for k in qs.SERVED_ARGS} == qs.SERVED_ARGS
    q = vars(ws.parse_args((m.QUALITY_ARGS + " --modes none int8").split()))
    assert {k: q[k] for k in qs.QUALITY8_ARGS} == qs.QUALITY8_ARGS
    assert (m.QUALITY8_JSON, m.QUALITY4_JSON, m.SERVED_JSON) == (
        qs.QUALITY8_JSON,
        qs.QUALITY4_JSON,
        qs.SERVED_JSON,
    )
    # the study names its file from --label: results/weight_quant_<label>.json
    assert "weight_quant_" + "t4_int8" + ".json" == qs.QUALITY8_JSON
    assert m.SHA == "__SHA__"
    caps = [m.CAPS_S[k] // 60 for k in ("tests", "quality8", "quality4", "served")]
    assert caps == [12, 10, 10, 30]


# --- the doc ------------------------------------------------------------------


def _prediction() -> str:
    text = DOC.read_text()
    i = text.find("\n## 20")
    return text if i < 0 else text[:i]


def _flat() -> str:
    return re.sub(r" +\|", " |", " ".join(_prediction().split()))


def test_the_docs_table_has_the_scorers_items():
    assert re.findall(r"^\| (\d+) +\|", _prediction(), re.M) == [
        str(i) for i in range(1, 6)
    ]


def test_the_doc_states_the_scorers_bands():
    flat = _flat()
    for text in (
        f"int8's perplexity is {qs.PPL_RATIO[0]:.2f} to {qs.PPL_RATIO[1]:.2f} times "
        f"fp16's, and its mean top-1 agreement is at least {qs.AGREE:.2f}",
        f"at concurrency 1, int8 over fp16 tok/s is {qs.C1[0]:.2f} to {qs.C1[1]:.2f} "
        "in the mean and in each order",
        f"at concurrency 8, the same ratio is {qs.C8[0]:.2f} to {qs.C8[1]:.2f} in the "
        "mean and in each order (point estimate 0.90)",
        "(point estimate 1.25)",
        f"| 5 | the row: {qs.PREDICTED_ROW} |",
        "not a miss and not a pass, and no item predicts it",
        "the row is missed and that is a valid negative result",
        "the README names it a 1.5B result on a T4",
        "a 7B model in fp16 does not fit a 16 GB T4, and the Modal spend limit is $0",
        f"(perplexity at most {qs.BAR_PPL:.2f} times fp16's and mean top-1 agreement "
        f"at least {qs.BAR_AGREE:.2f}",
        "the smallest paired ratio above 1.0",
        "The parts' caps (12 + 10 + 10 + 30 minutes)",
    ):
        assert text in flat, text


def test_the_docs_session_is_the_scripts():
    m = _script()
    session = _prediction().split("## The session")[1].split("## The prediction")[0]
    listed = re.findall(r"`(tests/test_[a-z0-9_]+\.py)`", session)
    assert listed == re.findall(r"tests/test_[a-z0-9_]+\.py", m.TESTS)
    flat = " ".join(session.split())
    for f in m.SERVED_ARGS.split():
        if f.startswith("--") and f != "--model":
            assert f in flat, f
    assert f"`{qs.MODEL}`, `--gen 64`" in flat


def test_the_docs_figures_are_the_committed_files():
    w = json.loads((ROOT / "results" / "weight_quant.json").read_text())["results"]
    b16, b8 = w["none"]["bytes"], w["int8"]["bytes"]
    g = json.loads((ROOT / "results" / "gemv_c1" / "summary.json").read_text())
    c1 = g["session"]["cells"]["1"]["vllm_first"]["gemv"]["mean"]
    f = json.loads((ROOT / "results" / "fused_default" / "summary.json").read_text())
    c8 = f["session"]["cells"]["8"]["vllm_first"]["default"]["mean"]
    step = 1e3 / c1
    o = 1.5
    bw = b16 / ((step - o) / 1e3) / 1e9

    def t8(e):
        return b8 / (bw * 1e9 * e) * 1e3 + o

    got = {
        "bytes": (f"{b16 / 1e6:,.0f}", f"{b8 / 1e6:,.0f}", f"{b8 / b16:.3f}"),
        "c1": (
            f"{c1:.2f}",
            f"{step:.2f}",
            f"{b16 / (step / 1e3) / 1e9:.0f}",
            f"{bw:.0f}",
        ),
        "e": [(f"{t8(e):.2f}", f"{step / t8(e):.2f}") for e in (1.0, 0.75, 0.55)],
        "c8": (f"{c8:.1f}", f"{8e3 / c8:.1f}"),
        "mac": (
            f"{w['int8']['perplexity']:.3f}",
            f"{w['none']['perplexity']:.3f}",
            f"{sum(w['int8']['top1_agreement']) / 4:.3f}",
            f"{sum(w['none']['top1_agreement']) / 4:.3f}",
        ),
    }
    s8 = w["int8"]["speed"]["8"]
    n8 = w["none"]["speed"]["8"]
    mac8 = (sum(x["tok_s"] for x in s8) / len(s8)) / (
        sum(x["tok_s"] for x in n8) / len(n8)
    )
    assert got == {
        "bytes": ("3,087", "1,779", "0.576"),
        "c1": ("72.49", "13.80", "224", "251"),
        "e": [("8.58", "1.61"), ("10.94", "1.26"), ("14.38", "0.96")],
        "c8": ("490.6", "16.3"),
        "mac": ("13.358", "13.365", "0.988", "0.996"),
    }
    assert f"{mac8:.2f}" == "0.93"
    flat = _flat()
    for text in (
        "cut the weights from 3,087 MB to 1,779 MB (0.576 of fp16), held perplexity "
        "(13.358 against 13.365) and top-1 agreement (0.988 against fp16's own 0.996)",
        "decode 72.49 tokens/s at concurrency 1",
        "so a step takes 13.80 ms. Reading 3,087 MB of weights in it is 224 GB/s",
        "the weights stream at 251 GB/s. int8 reads 1,779 MB.",
        "a step takes 8.58 ms, 1.61 times the rate; at 75% of that rate, 10.94 ms and "
        "1.26 times; at 55%, 14.38 ms and 0.96 times",
        "serve 490.6 tokens/s",
        "a 16.3 ms step for 8 rows",
        "On the Mac int8 was 0.93 times fp16 at batch 8",
    ):
        assert text in flat, text
    # the c1 band spans the estimate's cases; the point is the middle one
    assert qs.C1[0] < step / t8(0.55) and step / t8(1.0) < qs.C1[1]


# --- frozen at the push ---------------------------------------------------------

PREDICTION_BYTES = 8535
PUSHED = "18e64fe6e46d0a1ee2388416c66476170469e572"
# sha256 of the doc at PUSHED (git show PUSHED:docs/weight_quant_t4.md | shasum -a 256)
PREDICTION_SHA256 = "e3c60d1232bdf015c13a2ef0935cc0c6f0fa8afdbf44a69fc697f6df5bf3156d"


def test_the_prediction_scorer_and_script_are_the_pushed_bytes():
    import hashlib
    import subprocess

    data = DOC.read_bytes()
    assert hashlib.sha256(data[:PREDICTION_BYTES]).hexdigest() == PREDICTION_SHA256
    assert len(data) == PREDICTION_BYTES or data[PREDICTION_BYTES:].startswith(
        b"\n## 2026-12-2"
    )
    # the scorer and the script are frozen with the prediction
    for path in (
        "bench/weight_quant_t4_summary.py",
        "scripts/kaggle_weight_quant_t4.py",
    ):
        pushed = subprocess.run(
            ["git", "show", f"{PUSHED}:{path}"],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout
        assert (ROOT / path).read_bytes() == pushed, path


# --- the outcome ----------------------------------------------------------------

RES = ROOT / "results" / "weight_quant_t4"


def _outcome_flat() -> str:
    text = DOC.read_text()
    i = text.index("## 2026-12-23: the outcome")
    j = text.find("## 2026-12-23: session 2", i)
    return re.sub(r" +\|", " |", " ".join(text[i : j if j > 0 else None].split()))


def test_the_summary_is_the_frozen_scorers_output_on_the_session():
    got = qs.summarize(str(RES / "session"), PUSHED[:12])
    assert json.loads(json.dumps(got)) == json.loads((RES / "summary.json").read_text())
    s = json.loads((RES / "session" / "setup.result.json").read_text())
    assert s["sha"] == s["sha_pinned"] == PUSHED and s["dirty"] == ""
    assert {k: v["hit"] for k, v in got["items"].items()} == {
        "1": False, "2": True, "3": False, "4": False, "5": False,
    }  # fmt: skip
    assert got["row"]["row"] == "not called" and got["row"]["quality_bar"]
    bad = [k for k, ok in got["items"]["1"]["checks"].items() if not ok]
    assert bad == ["served_rc", "served_as_written", "int8_served", "rounds"]


def test_the_outcome_states_the_files():
    d = RES / "session"
    setup = json.loads((d / "setup.result.json").read_text())
    tests = json.loads((d / "tests.result.json").read_text())
    served = json.loads((d / "served.result.json").read_text())
    q8 = json.loads((d / qs.QUALITY8_JSON).read_text())["results"]
    q4 = json.loads((d / qs.QUALITY4_JSON).read_text())["results"]
    summ = json.loads((RES / "summary.json").read_text())
    i2 = summ["items"]["2"]
    rep = q4["int4"]["quant_report"]
    errs = {x.split(": ", 1)[1].splitlines()[0] for x in rep["skipped"]}
    assert rep["layers"] == 0 and errs == {"CUDA error: named symbol not found"}
    assert q4["int4"]["bytes"] == q4["none"]["bytes"]
    assert q4["int4"]["perplexity"] == q4["none"]["perplexity"]
    assert summ["unscored"]["int4"]["status"] == "ran"  # the rc only
    e8, e16 = q8["int8"]["speed"]["1"][0]["tok_s"], q8["none"]["speed"]["1"][0]["tok_s"]
    agree16 = sum(q8["none"]["top1_agreement"]) / len(q8["none"]["top1_agreement"])
    per_arm = sum(
        max(c, 2) * 16 + qs.SERVED_ARGS["rounds"] * qs.SERVED_ARGS["waves"] * c * 128
        for c in qs.SERVED_ARGS["concurrency"]
    )
    assert (served["rc"], served["part_minutes"], served["minutes"]) == (
        124,
        30.0,
        33.8,
    )
    assert setup["capability"] == "(7, 5)" and setup["torch"] == "2.15.0+cu132"
    flat = _outcome_flat()
    for text in (
        f"(compute capability 7.5, torch {setup['torch']}) for {served['minutes']} minutes",
        f"{tests['last'].split()[0]} tests passed, and both quality runs returned rc 0",
        "ran into its 30-minute cap (rc 124)",
        "Scored by the frozen scorer (`results/weight_quant_t4/summary.json`), the row "
        "is **not called**.",
        f"| 2 | int8 perplexity 0.99 to 1.01 times fp16's, top-1 agreement at least 0.97 | "
        f"{i2['ppl_ratio']:.4f} times ({q8['int8']['perplexity']:.3f} against "
        f"{q8['none']['perplexity']:.3f}), agreement {i2['agreement']:.3f} | yes |",
        "| 1 | the session runs as written | the served run hit its cap, rc 124, no file | no |",
        "| 5 | the row: met | not called | no |",
        f"mean top-1 agreement {i2['agreement']:.3f} against fp16's own {agree16:.3f}",
        f'Each of the {len(rep["skipped"])} projections failed to convert with "CUDA '
        'error: named symbol not found"',
        f"the same bytes and the same perplexity, {q4['none']['perplexity']:.3f}",
        f"`quant_report`: 0 layers, {len(rep['skipped'])} skipped",
        'the status recorded here is "not run: sm75". int4 decides nothing.',
        f"int8 decoded at {e8:.1f} tokens/s and fp16 at {e16:.1f}, {e8 / e16:.2f} times",
        f"about {round(per_arm, -3):,.0f} tokens per arm over both concurrencies, about "
        f"{round(2 * per_arm, -4):,.0f} in all",
        "That is a likely cause, not a measured one",
        "The eager figure is one repetition and was not predicted, so it makes no claim.",
        "It points away from the speedup at concurrency 1 that the row needed.",
        "a 7B model in fp16 does not fit a 16 GB T4, and the Modal spend limit is $0.",
    ):
        assert text in flat, text
    for word in (
        "would have",
        "row met",
        "is met",
        "int8 is a speedup",
        "is faster than fp16",
    ):
        assert word not in flat, word


def test_the_readme_states_the_files():
    q8 = json.loads((RES / "session" / qs.QUALITY8_JSON).read_text())["results"]
    summ = json.loads((RES / "summary.json").read_text())
    readme = " ".join((ROOT / "README.md").read_text().split())
    for text in (
        "On a T4 (`Qwen/Qwen2.5-1.5B-Instruct`, a scored Kaggle session) the row was "
        "not called: the served A/B against fp16 ran into its 30-minute cap and wrote "
        "no figures.",
        f"perplexity {q8['int8']['perplexity']:.3f} against {q8['none']['perplexity']:.3f} "
        f"and top-1 agreement {summ['items']['2']['agreement']:.3f}",
        "0 of 196 projections converted",
        f"int8 decoded at {q8['int8']['speed']['1'][0]['tok_s']:.1f} tok/s against fp16's "
        f"{q8['none']['speed']['1'][0]['tok_s']:.1f} at batch 1, one unpredicted repetition",
        "The roadmap's 7B to 8B row at concurrency 32 against vLLM stays open: a 7B "
        "model in fp16 does not fit a 16 GB T4, and the Modal spend limit is $0.",
    ):
        assert text in readme, text
