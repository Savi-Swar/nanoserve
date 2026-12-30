"""RL session 5's scorer (bench/rl_s5_summary.py) on synthetic session
outputs, built with session 4's test helpers: every item's edges, every
verdict, the kernel's settings against the prediction (docs/rl_s5_t4.md)
and against session 4's kernel, and the doc's figures from the committed
results of sessions 2 and 4."""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import re
import statistics

import pytest

from bench import rl_s4_summary as s4
from bench import rl_s5_summary as s
from tests.test_rl_s4_t4 import _curve, _fast_bootstrap, _patch, _run  # noqa: F401

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/rl_s5_t4.md"
FIRST_HALF = _patch(rec=lambda ls: 0.12 * sum(1 for x in ls if x < 12))


def _evals(run4: dict, boxed100: float = 0.95) -> list[dict]:
    """Session 2's schedule around session 4's synthetic GSM8K lists."""
    g = {e["step"]: e for e in run4["evals"]}
    out = []
    for st in s.SCHEDULE:
        for name, n in s.SETS.items():
            e = {"step": st, "set": name, "n": n, "accuracy": 0.25, "boxed_rate": 0.4}
            if name == "gsm8k":
                e["boxed_rate"] = boxed100 if st == 100 else (0.086 if st == 0 else 0.6)
                if st in g:
                    e.update({k: g[st][k] for k in ("accuracy", "ci95", "correct")})
                else:
                    e["accuracy"] = 0.5
            out.append(e)
    return out


def _run5(boxed100: float = 0.95, patch=FIRST_HALF, **kw) -> dict:
    run = _run(patch=patch, **kw)
    run["evals"] = _evals(run, boxed100)
    return run


def test_a_clean_session_holds_and_says_session_4s_answer_holds():
    out = s.score(_run5())
    assert out["items"] == {str(i): True for i in range(1, 6)}, out["items"]
    assert out["verdict"] == s.HOLDS
    assert out["part3"]["reading"] == "first half"
    assert out["s4_verdict"] == "mixed"  # session 4's own verdict on this run
    assert all(out["ran"].values()) and out["ran"]["session 2's schedule"]
    assert out["boxed"][100] == 0.95 and set(out["boxed"]) == set(s.SCHEDULE)
    assert set(out["accuracy"]["math500"]) == set(s.SCHEDULE)


@pytest.mark.parametrize("b,held", [(0.5, True), (0.4999, False), (0.23, False)])
def test_item_3_edge(b, held):
    out = s.score(_run5(boxed100=b))
    assert out["items"]["3"] is held
    assert out["verdict"] == (s.HOLDS if held else s.NOT_REPRODUCED)


def test_no_boxed_rate_fails_item_3():
    run = _run5()
    for e in run["evals"]:
        if e["step"] == 100 and e["set"] == "gsm8k":
            del e["boxed_rate"]
    out = s.score(run)
    assert out["items"]["3"] is False and out["verdict"] == s.NOT_REPRODUCED


def test_a_late_window_means_the_format_changes_the_answer():
    out = s.score(_run5(patch=_patch()))  # session 4's default: a late window
    assert out["part3"]["reading"] == "second half"
    assert out["items"]["5"] is False and out["verdict"] == s.CHANGES


def test_no_width_reaching_half_means_the_format_changes_the_answer():
    out = s.score(_run5(patch=_patch(rec=lambda ls: 0.01 * len(ls))))
    assert out["part3"]["reading"] == "no width reached half"
    assert out["verdict"] == s.CHANGES


@pytest.mark.parametrize(
    "base,trained,reading",
    [((18, 3.0), (6, 3.0), "earlier"), ((6, 3.0), (18, 3.0), "later")],
)
def test_a_part_2_shift_means_the_format_changes_the_answer(base, trained, reading):
    out = s.score(_run5(sig_base=_curve(*base), sig_trained=_curve(*trained)))
    assert out["part2"]["reading"] == reading
    assert out["items"]["4"] is False and out["verdict"] == s.CHANGES


def test_format_not_reproduced_comes_before_the_readings():
    out = s.score(_run5(boxed100=0.2, patch=_patch()))
    assert out["items"]["5"] is False and out["verdict"] == s.NOT_REPRODUCED


@pytest.mark.parametrize(
    "drop",
    [(0, "gsm8k"), (25, "gsm8k"), (50, "math500"), (75, "math500"), (100, "math500")],
)
def test_item_1_needs_every_evaluation_of_the_schedule(drop):
    run = _run5()
    run["evals"] = [e for e in run["evals"] if (e["step"], e["set"]) != drop]
    out = s.score(run)
    assert out["ran"]["session 2's schedule"] is False
    assert out["items"]["1"] is False and out["verdict"] == s.NOT_MEASURED


def test_item_1_refuses_a_duplicate_or_a_short_evaluation():
    run = _run5()
    run["evals"] = run["evals"] + [run["evals"][3]]
    assert s.score(run)["items"]["1"] is False
    run = _run5()
    for e in run["evals"]:
        if e["set"] == "math500" and e["step"] == 50:
            e["n"] = 499
    assert s.score(run)["items"]["1"] is False


def test_item_1_carries_every_session_4_check():
    run = _run5()
    run["patch_part"] = {"rc": 1}
    out = s.score(run)
    assert out["ran"]["patch rc 0"] is False and out["items"]["1"] is False
    assert out["verdict"] == s.NOT_MEASURED


@pytest.mark.parametrize("boxed100", [0.95, 0.2])
def test_a_part_2_with_no_reading_is_not_measured(boxed100):
    # no probe layer above AUC 0.5 on the trained model: L90 is None while
    # every run check passes; neither the format nor the readings decide
    out = s.score(_run5(boxed100=boxed100, sig_trained=[-3.0] * s4.PROBE_LAYERS))
    assert all(out["ran"].values()) and out["items"]["1"] is True
    assert out["part2"]["l90"]["trained"] is None
    assert out["part2"]["reading"] == s.NOT_MEASURED
    assert out["verdict"] == s.NOT_MEASURED


def test_a_part_3_cut_by_its_deadline_is_not_measured():
    recs, pset, _ = _patch()
    cut = [r for r in recs if r["kind"] != "random"][:20]
    out = s.score(_run5(patch=(cut, pset, {"stopped": "deadline", "width": None})))
    assert out["verdict"] == s.NOT_MEASURED


@pytest.mark.parametrize("acc,held", [(0.49, True), (0.57, True), (0.4899, False)])
def test_item_2_is_session_4s_band(acc, held):
    assert s.score(_run5(acc100=acc))["items"]["2"] is held


def test_the_scorer_is_session_4s_on_the_parts():
    run = _run5()
    a, b = s.score(run), s4.score(run)
    for k in ("part1", "part2", "part3", "gsm8k"):
        assert a[k] == b[k], k
    assert a["s4_items"] == b["items"]


def test_the_summary_is_plain_json(tmp_path, capsys):
    out = s.score(_run5())
    assert json.loads(json.dumps(out))["verdict"] == s.HOLDS


def _kernel(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    return k


def test_the_kernel_runs_session_2s_schedule():
    k = _kernel("kaggle_rl_s5")
    a = k.train_args("/o/train", k.COMMON.format(model="M"), k.DEADLINE_S)
    for flag in (
        "--steps 100", "--lr 3e-6", "--seed 0", "--eval-at 0,25,50,75,100",
        "--math500", "--save-at 100", "--save-dtype fp32", "--save-dir /tmp/ckpt",
        "--reward exact", "--backend nanoserve", "--train-device cuda:0",
        "--roll-device cuda:1", "--prompts 64", "--group 8",
        "--max-tokens 512", "--temperature 1.0",
    ):  # fmt: skip
        assert flag in a, flag
    assert k.EVAL_AT == ",".join(map(str, s.SCHEDULE))
    # session 2's seed 0 evaluated at the same points, both sets
    cfg = json.loads((ROOT / "results/rl_s2_t4/seed0/train/config.json").read_text())
    assert cfg["args"]["eval_at"] == k.EVAL_AT and cfg["args"]["math500"] is True
    for key in ("prompts", "group", "max_tokens", "temperature", "steps", "lr"):
        assert str(cfg["cfg"][key]) in a.replace("3e-6", "3e-06"), key


def test_the_kernel_differs_from_session_4s_only_where_the_doc_says():
    k4, k5 = _kernel("kaggle_rl_s4"), _kernel("kaggle_rl_s5")
    same = (
        "COMMON", "STEPS", "LR", "SAVE_AT", "SEED", "CKPT", "OUT", "DRY", "MODEL_ID",
        "REVISION", "PATCH_MARGIN_S", "SETUP_S",
    )  # fmt: skip
    for name in same:
        assert getattr(k4, name) == getattr(k5, name), name
    caps4, caps5 = dict(k4.CAPS_S), dict(k5.CAPS_S)
    assert caps5.pop("train") == 9300 and caps4.pop("train") == 10800
    assert caps4 == caps5
    m = "M"
    for part in ("weights", "probe", "patch"):
        assert k4.interp_args(part, m, "/e", 5400) == k5.interp_args(
            part, m, "/e", 5400
        )
    assert k4.dry_cmd(m) == k5.dry_cmd(m)
    a4 = k4.train_args("/o", "C", 1).replace("--eval-at 0,100", "")
    a5 = k5.train_args("/o", "C", 1).replace("--eval-at 0,25,50,75,100 --math500", "")
    assert a4 == a5
    assert "tests/test_rl_s5_t4.py" in k5.TESTS and k4.TESTS in k5.TESTS
    assert k5.BUNDLE.endswith("nanoserve_rl_s5.tar.gz")


def test_the_kernels_caps_and_the_week():
    k = _kernel("kaggle_rl_s5")
    assert k.SESSION_S == 14400 and k.HARD_S == k.SESSION_S + 60
    assert k.CAPS_S["train"] - k.DEADLINE_S == 600  # room for the last evaluation
    assert k.DEADLINE_S == 145 * 60
    assert round(10.56 + k.HARD_S / 3600, 2) == 14.58 <= 15
    week = round(10.56 + k.HARD_S / 3600, 2)
    assert f"brings it to at most {week:.2f} of 15 h" in _doc()
    assert "has at most 10.56 h used" in _doc()


def test_the_kernel_refuses_a_short_sha(monkeypatch):
    k = _kernel("kaggle_rl_s5")
    monkeypatch.setattr(k, "SHA", "abc")
    with pytest.raises(SystemExit, match="40-hex"):
        k.main()


def _doc() -> str:
    return " ".join(DOC.read_text().split())


def _ev(path: str) -> dict:
    return {
        (e["step"], e["set"]): e
        for e in map(json.loads, (ROOT / path).read_text().splitlines())
    }


def test_the_doc_states_the_limit_up_front():
    raw = DOC.read_text()
    up = raw.index("**The limit, up front:** one run cannot tell the evaluation")
    assert up < raw.index("## Why the schedule") < raw.index("## The prediction")
    assert up > raw.index("**This session's question:")


def test_the_doc_states_the_scorers_constants():
    d = _doc()
    assert f"is at least {s.BOXED_MIN}." in d
    lo, hi = s4.STEP100_BAND
    assert f"[{lo}, {hi}], session 4's band" in d
    assert "(14,400 s)" in d and "(14,460 s, 4.02 h)" in d
    assert "training stops itself at 145 min" in d
    for verdict in (s.HOLDS, s.CHANGES, s.NOT_REPRODUCED, s.NOT_MEASURED):
        assert f'**"{verdict}":**' in d, verdict
    assert f'**Predicted verdict: "{s.HOLDS}."**' in d


def test_the_doc_quotes_session_4_and_session_2_from_their_results():
    d = _doc()
    sm4 = json.loads((ROOT / "results/rl_s4_t4/summary.json").read_text())
    e4 = _ev("results/rl_s4_t4/train/evals.jsonl")
    b4 = e4[(100, "gsm8k")]["boxed_rate"]
    assert b4 == s.S4_BOXED100
    assert sm4["part2"]["reading"] == s.S4_READINGS["part2"]
    assert sm4["part3"]["reading"] == s.S4_READINGS["part3"]
    e2 = [_ev(f"results/rl_s2_t4/seed{n}/train/evals.jsonl") for n in (0, 1, 2)]
    assert f"put only {b4:.3f} of its step-100 GSM8K" in d
    assert (
        f"put {e2[0][(100, 'gsm8k')]['boxed_rate']:.3f} there, at nearly the same"
        f" accuracy ({sm4['gsm8k']['step100']:.3f} against"
        f" {e2[0][(100, 'gsm8k')]['accuracy']:.3f})" in d
    )
    assert (
        f"rise from {e2[0][(25, 'gsm8k')]['boxed_rate']:.3f} at step 25 to"
        f" {e2[0][(50, 'gsm8k')]['boxed_rate']:.3f} at step 50" in d
    )
    ends = [e[(100, "gsm8k")]["boxed_rate"] for e in e2]
    assert (
        f"ended at {ends[0]:.3f}, {ends[1]:.3f} and {ends[2]:.3f}." in d
        and min(ends) > 0.93
    )
    assert f"0.230 and session 2's {min(ends):.3f} to {max(ends):.3f} counts" in d
    s2 = [json.loads(x) for x in (ROOT / "results/rl_s2_t4/seed0/train/steps.jsonl")
          .read_text().splitlines()]  # fmt: skip
    s4s = [json.loads(x) for x in (ROOT / "results/rl_s4_t4/train/steps.jsonl")
           .read_text().splitlines()]  # fmt: skip
    t4 = statistics.mean(r["completion_len_mean"] for r in s4s[90:100])
    t2 = statistics.mean(r["completion_len_mean"] for r in s2[90:100])
    assert f"they averaged {t4:.0f} tokens against {t2:.0f}." in d
    # "grew shorter from about step 30, where session 2's grew longer"
    m = [statistics.mean(r["completion_len_mean"] for r in x[30:40]) for x in (s4s, s2)]
    assert m[0] < 190 < 220 < m[1]
    assert f"at most {100 * max(sm4['part1']['rel']):.3f}% in session 4" in d
    p = [json.loads(x) for x in (ROOT / "results/rl_s4_t4/interp/patch.jsonl")
         .read_text().splitlines()]  # fmt: skip
    base = next(r for r in p if r["kind"] == "base")["solved"]
    tr = next(r for r in p if r["kind"] == "trained")["solved"]
    w1 = sorted(
        (r for r in p if r["kind"] == "window" and len(r["layers"]) == 1),
        key=lambda r: r["layers"][0],
    )
    w1 = [(r["solved"] - base) / (tr - base) for r in w1]
    assert min(w1[3:12]) > max(w1[16:23])
    assert (
        "single middle layers (3 to 11) recovered the most and late ones (16 to 22)"
        in d
    )
    assert f"{sm4['part3']['stopped'] == 'done' and sm4['part3']['width']}" == "3"
    assert "29 min in session 4, which stopped at width 3" in d
    # 5 + 120.5..130.9 + 6 + 29..75 min
    lo, hi = (5 + 120.5 + 6 + 29) / 60, (5 + 130.9 + 6 + 75) / 60
    # the stated range holds the parts' range: floor and ceil to 0.1 h
    flo, fhi = math.floor(lo * 10) / 10, math.ceil(hi * 10) / 10
    assert (flo, fhi) == (2.6, 3.7) and flo <= lo and hi <= fhi
    assert f"about {flo:.1f} to {fhi:.1f} h" in d
    patch_min = json.loads((ROOT / "results/rl_s4_t4/patch.result.json").read_text())
    assert f"{patch_min['part_minutes']:.0f} min in session 4" in d


def test_the_doc_states_session_2s_training_times():
    d = _doc()
    mins = []
    for n in (0, 1, 2):
        r = json.loads(
            (ROOT / f"results/rl_s2_t4/seed{n}/train.result.json").read_text()
        )
        mins.append(r["part_minutes"])
    assert f"train parts took {min(mins):.1f} to {max(mins):.1f} min with these" in d
    k = _kernel("kaggle_rl_s5")
    assert k.DEADLINE_S / 60 > max(mins)  # the slowest seed fits
    assert re.search(r"averaging about 82 s", d)
    assert round((k.DEADLINE_S - 8 * 60) / 100) == 82
