"""The EAGLE draft-head check's outcome (docs/spec_eagle_check_t4.md): the
committed session scores to the committed summary with the frozen scorer,
and every figure the outcome and the README state is that session's."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import re

from bench import spec_eagle_check_summary as ss
from bench.compare import THROTTLE_REASONS
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/spec_eagle_check_t4.md"
RES = ROOT / "results/spec_eagle_check_t4"
PIN = "3834c36c667d6ec24ab5d48e3662d504e7b1c9a8"  # tag spec-eagle-pin
# the prediction and its addendum, as merged before the session
PINNED_BYTES = 9877
PINNED_SHA256 = "b73c2a699c8f40a638e667030161a851c37b7f1c6c413dfee37a1847bcdb458a"
HEAD = "## Outcome (2026-12-25)"


def _flat(text):
    return re.sub(r"\s+", " ", text)


def _summary():
    return json.loads((RES / "summary.json").read_text())


def _result():
    return json.loads((RES / "session/check/result.json").read_text())


def _outcome():
    return _flat(DOC.read_bytes()[PINNED_BYTES:].decode()).strip()


def test_the_pinned_text_is_a_byte_prefix_of_the_doc():
    raw = DOC.read_bytes()
    assert hashlib.sha256(raw[:PINNED_BYTES]).hexdigest() == PINNED_SHA256
    assert raw[PINNED_BYTES:].decode().startswith(f"\n{HEAD}\n")
    assert raw.decode().count(HEAD) == 1


def test_the_session_scores_to_the_committed_summary():
    got = ss.score(ss.load_dir(str(RES / "session")), PIN)
    assert (RES / "summary.json").read_text() == json.dumps(got, indent=1) + "\n"
    assert got["verdict"] == "no_go" and got["items_held"] == 6
    assert got["items"] == {str(i): True for i in range(1, 7)}
    assert got["sha"] == got["pinned"] == PIN
    assert got["group"] == "scored_code" and got["baseline_steady"] is True
    # the same files with another pin are void: the verdict is this commit's
    other = ss.score(ss.load_dir(str(RES / "session")), "0" * 40)
    assert other["verdict"] == "void"


def test_the_verdict_and_the_table():
    s, out = _summary(), _outcome()
    m, c = s["model"], s["costs"]
    assert m["best_k"] == 2 and m["speedup"] < s["go"] == ss.GO == 1.65
    assert f"models to {m['speedup']:.2f}x on the scored code prompts" in out
    assert "at its best draft length, 2. The go line is 1.65x." in out
    assert out.startswith(f"{HEAD} **No-go.** The session is valid, all six items held")
    r = _result()
    tests = json.loads((RES / "session/tests.result.json").read_text())
    assert tests["last"].startswith("73 passed") and not tests["skipped"]
    assert r["data"]["train_sequences"] == 4800
    row1 = (
        f"| 1. Complete | | 4,800 sequences, {r['train']['seconds']:,.0f} s of training,"
        " 73 tests passed, 381 scored tokens replayed at every draft length | yes |"
    )
    assert row1 in out
    lo, hi = ss.PLAIN_BAND
    assert (
        f"| 2. Plain step, table off | {lo:.1f} to {hi:.1f} ms |"
        f" {c['plain_step_ms']:.2f} ms | yes |" in out
    )
    lo, hi = ss.TABLE_BAND
    assert (
        f"| 3. The table takes off | {lo:.1f} to {hi:.1f} ms |"
        f" {c['table_saves_ms']:.2f} ms | yes |" in out
    )
    lo, hi = ss.HEAD_BAND
    assert (
        f"| 4. Head step | {lo:.1f} to {hi:.1f} ms | {c['head_step_ms']:.2f} ms | yes |"
        in out
    )
    lo, hi = ss.TOKENS_BAND
    assert (
        f"| 5. Tokens a round at draft length 4 | {lo:.1f} to {hi:.1f} |"
        f" {s['tokens_per_round']['4']:.2f} | yes |" in out
    )
    lo, hi = ss.SPEEDUP_BAND
    assert (
        f"| 6. Modelled speedup | {lo:.1f}x to {hi:.1f}x | {m['speedup']:.2f}x | yes |"
        in out
    )
    # predicted about 1.5x in the pinned text; measured lower
    assert "Predicted: no-go, at about 1.5x." in _flat(
        DOC.read_bytes()[:PINNED_BYTES].decode()
    )
    assert m["speedup"] < 1.5 and "The measured figure is lower." in out


def test_why_it_falls_short():
    s, r, out = _summary(), _result(), _outcome()
    c, by = s["costs"], s["model"]["by_k"]
    assert (
        f"A head step is {c['head_step_ms']:.2f} ms against the draft model's 6.08"
        in out
    )
    (h1, n1), (h2, n2) = r["replay"]["scored_code"]["2"]["accept_at"]
    assert (h1, n1, h2, n2) == (126, 186, 71, 125)
    assert f"{100 * h1 / n1:.0f}% of first drafts are accepted (126 of 186" in out
    assert f"and {100 * h2 / n2:.0f}% of second drafts (71 of 125)" in out
    # the draft model's figures, from the 1.53x session's files
    g = json.loads(
        (ROOT / "results/spec_compile_t4/session/cc/summary.json").read_text()
    )["groups"]["code"]
    assert round(g["survival"]["s"][0], 2) == 0.92
    assert "first drafts are accepted 92% of the time" in out
    assert round(g["fixed"]["4"]["tokens_per_round"], 2) == 4.14
    assert (
        f"A round at draft length 4 yields {s['tokens_per_round']['4']:.2f} tokens."
        " The draft model's yields 4.14." in out
    )
    sp = [by[str(k)]["speedup"] for k in range(2, 7)]
    assert sp == sorted(sp, reverse=True)
    assert (
        f"{sp[0]:.2f}x at draft length 2, then {sp[1]:.2f}x, {sp[2]:.2f}x,"
        f" {sp[3]:.2f}x and {sp[4]:.2f}x at 3 to 6" in out
    )
    assert (
        f"A round at 2 costs {by['2']['round_ms']:.2f} ms for"
        f" {by['2']['tokens_per_round']:.2f} tokens." in out
    )
    need = ss.GO * by["2"]["round_ms"] / c["plain_step_table_ms"]
    assert f"needed {need:.2f} of its 3 possible tokens" in out
    assert by["2"]["tokens_per_round"] < need < 3
    # the current drafter on the same baseline, by the pinned text's arithmetic
    assert round(1.53 * 14.7 / 15.74, 2) == 1.43 > round(sp[0], 2)
    assert "The current drafter models to about 1.43x on the same baseline." in out


def _model(s, head_ms, plain_ms):
    c, t = s["costs"], s["tokens_per_round"]
    return {
        k: plain_ms
        * t[str(k)]
        / (k * (head_ms + ss.FUSE_MS) + c["verify_table_ms"][str(k + 1)] + ss.ROUND_MS)
        for k in range(2, 7)
    }


def test_the_verdict_does_not_hang_on_the_heads_cost_or_the_baseline_cell():
    s, out = _summary(), _outcome()
    c = s["costs"]
    # the helper is the scorer's model
    same = _model(s, c["head_step_ms"], c["plain_step_table_ms"])
    for k, v in same.items():
        assert math.isclose(v, s["model"]["by_k"][str(k)]["speedup"], rel_tol=1e-12)
    low = _model(s, ss.HEAD_BAND[0], c["plain_step_table_ms"])
    best = max(low, key=low.get)
    assert best == 3 and low[best] < ss.GO
    assert f"gives at most {low[best]:.2f}x (at draft length 3)" in out
    assert f"With the head step at {ss.HEAD_BAND[0]:.1f} ms" in out
    again = _model(s, c["head_step_ms"], c["plain_step_table_again_ms"])
    assert max(again, key=again.get) == 2
    assert f"{again[2]:.2f}" == f"{s['model']['speedup']:.2f}" == "1.39"
    assert "Scored by the second cell the figure is still 1.39x." in out
    a, b = c["plain_step_table_ms"], c["plain_step_table_again_ms"]
    assert math.isclose(s["costs"]["baseline_spread"], (b - a) / a, rel_tol=1e-9)
    assert (
        f"was {a:.2f} ms before the other cells and {b:.2f} ms after them,"
        f" {100 * (b - a) / a:.2f}% apart" in out
    )
    # far from the go line: the sign of the spread cannot matter here
    assert s["model"]["speedup"] < ss.GO * (1 - ss.BASELINE_AGREE)


def test_what_is_reported_and_not_scored():
    s, r, out = _summary(), _result(), _outcome()
    sec = s["model_vs_plain_without_table"]["speedup"]
    assert f"the 1.53x row's arm: {sec:.2f}x." in out
    o = s["other_groups"]
    assert sorted(o) == [
        "held_code",
        "held_prose",
        "held_sql",
        "scored_prose",
        "scored_rewrite",
    ]
    assert (
        f"held-out code {o['held_code']['speedup']:.2f}x,"
        f" held-out SQL {o['held_sql']['speedup']:.2f}x,"
        f" held-out prose {o['held_prose']['speedup']:.2f}x,"
        f" the scored rewrite prompts {o['scored_rewrite']['speedup']:.2f}x,"
        f" the scored prose prompts {o['scored_prose']['speedup']:.2f}x." in out
    )
    for g in o.values():
        assert g["speedup"] == max(v["speedup"] for v in g["by_k"].values())
    curve = r["train"]["curve"]
    assert r["train"]["k"] == 4 and [round(p["s"] / 300) for p in curve] == [1, 2, 3, 4]
    series = [p["tokens_per_round"]["scored_code"] for p in curve]
    assert f"minutes of training: {', '.join(f'{x:.2f}' for x in series)}." in out
    # "still rising": every reading is above the one before
    assert all(b > a for a, b in zip(series, series[1:]))
    assert "the curve above was still rising when training stopped" in out
    assert f"The last five minutes added {series[-1] - series[-2]:.2f}." in out
    assert series[-1] == r["replay"]["scored_code"]["4"]["tokens_per_round"]
    t = r["train"]
    assert (
        f"The training set was {r['data']['train_positions']:,} positions,"
        f" seen {t['epochs']} times in {t['steps']:,} steps." in out
    )
    assert f"The head has {r['head_params'] / 1e6:.1f} million parameters." in out
    d = r["data"]
    assert d["teacher_forced_agreement_scored"] == 1.0
    assert (
        f"gave back {100 * d['teacher_forced_agreement']:.2f}% of all generated tokens"
        " and every scored one" in out
    )


def test_the_gpu_samples_the_outcome_describes():
    rows = list(csv.reader((RES / "session/check/gpu_samples.csv").open()))[1:]
    load = [r for r in rows if int(r[4].split()[0]) > 50]
    cap = [r for r in load if int(r[5].strip(), 16) == 0x4]
    assert THROTTLE_REASONS[0x4] == "sw_power_cap"
    mhz = [int(r[1].split()[0]) for r in load]
    out = _outcome()
    assert f"{len(cap)} of the {len(load)} samples taken under load" in out
    assert (len(cap), len(load)) == (48, 49)
    assert f"at an SM clock of {min(mhz)} to {max(mhz):,} MHz" in out
    seen = {int(r[5].strip(), 16) for r in rows}
    assert seen == {0x0, 0x1, 0x4}
    assert not any(THROTTLE_REASONS[b].endswith("thermal") for b in seen if b)
    assert "No sample shows a thermal reason." in out


def test_the_time_the_session_took():
    out = _outcome()
    part = {}
    for name in ("setup", "tests", "costs", "dry", "check"):
        d = json.loads((RES / f"session/{name}.result.json").read_text())
        part[name] = d["minutes"] if name == "setup" else d["part_minutes"]
    total = json.loads((RES / "session/summary.result.json").read_text())["minutes"]
    assert round(sum(part.values()), 1) == total == 47.8
    assert "The parts took 47.8 minutes by the wrapper's clock" in out
    assert (
        f"setup {part['setup']} minutes, tests {part['tests']}, costs {part['costs']},"
        f" dry {part['dry']}, check {part['check']}" in out
    )
    log = json.loads((RES / "session/kernel.log").read_text())
    hours = log[-1]["time"] / 3600
    assert f"the kernel {hours:.2f} h by its log" in out
    assert f"the kernel ran {hours:.2f} h" in out and f"{hours:.2f}" == "0.80"
    r = _result()
    assert (
        f"({r['data']['seconds']:,.0f} s of data, {r['train']['seconds']:,.0f} s of"
        f" training, {r['replay_seconds']:.0f} s for the final replays)" in out
    )


def test_the_sessions_fields_are_the_kinds_the_scorer_assumes():
    """Three things the scorer does not refuse (found in review): a NaN
    median, a bool where a count belongs, and a round count that only
    bounds the group. None of them is in this session."""
    s, r = _summary(), _result()
    costs = json.loads((RES / "session/check/costs.json").read_text())
    cells = [costs[k] for k in ("plain_step_ms", "plain_step_table_ms")]
    cells += [costs["head_step_ms"], costs["plain_step_table_again_ms"]]
    cells += list(costs["verify_table_ms"].values())
    assert len(cells) == 11
    for cell in cells:
        assert cell["n"] == ss.REPS == 30
        for key in ("median", "p10", "p90"):
            assert type(cell[key]) is float and math.isfinite(cell[key])
        assert cell["p10"] <= cell["median"] <= cell["p90"]
    d = r["data"]
    assert type(d["train_near_scored"]) is int and d["train_near_scored"] == 0
    assert type(d["teacher_forced_agreement_scored"]) is float
    assert type(d["train_sequences"]) is int
    for k in ss.KS:
        g = r["replay"]["scored_code"][str(k)]
        assert type(g["rounds"]) is int and type(g["tokens"]) is int
        assert g["tokens"] == 381 == 3 * (ss.MAX_TOKENS - 1)
        assert 381 / (k + 1) <= g["rounds"] <= 381
        # a round commits its accepted drafts plus one; a sequence's last
        # round is cut at its end, by at most that one token
        hits = [h for h, _ in g["accept_at"]]
        over = g["rounds"] + sum(hits) - g["tokens"]
        assert 0 <= over <= ss.SCORED_PROMPTS
        assert [n for _, n in g["accept_at"]][0] == g["rounds"]
    assert [r["replay"]["scored_code"][str(k)]["rounds"] for k in ss.KS] == [
        186,
        172,
        168,
        166,
        165,
    ]
    assert s["tokens_per_round"] == {
        str(k): r["replay"]["scored_code"][str(k)]["tokens_per_round"] for k in ss.KS
    }


def test_the_readme_keeps_the_old_miss_and_dates_the_new_one():
    readme = _flat((ROOT / "README.md").read_text())
    s = _summary()
    assert "**Speculative decoding's 1.8x is closed as missed on a T4" in readme
    assert "the best measured result is 1.52x on code" in readme
    new = readme.split("**Reattempted on 2026-12-25 with a cheaper drafter,")[1]
    new = new.split("- **50 LoRA adapters")[0]
    assert new.startswith(" and missed again.**")
    # against nanoserve in README.md: the modelled speedup rounds down, the
    # head's step cost up
    speedup = directed(s["model"]["speedup"], "{:.2f}", "down")
    assert f"models to {speedup}x on the code prompts" in new
    assert "under the 1.65x go line pushed before the run" in new
    assert "(docs/spec_eagle_check_t4.md#outcome-2026-12-25)" in new
    assert (
        f"costs {directed(s['costs']['head_step_ms'], '{:.2f}', 'up')} ms against "
        "the draft model's 6.08" in new
    )
    assert "67% of its first drafts are accepted against the draft model's 92%" in new
    assert "No engine served the head, so the figure is a round model" in new
    assert "does not bound a longer run" in new
    assert "Speculative decoding's target was reattempted on 2026-12-25" in readme
    assert "speculative decoding's target are being reattempted" not in readme
