"""RL session 5's outcome (Kaggle 2xT4, 2026-12-30, seed 0 retrained under
session 2's evaluation schedule): the code and doc it was scored with, and
every figure the doc's outcome section and the README row state, recomputed
from the committed files.

The outcome section is rendered here from the raw files and summary.json and
compared to the doc byte for byte, so no figure in it is typed by hand. The
other tests check what its words claim (the same base side, early, long,
cheap, middle, late, above 0) and re-score the raw files on their own."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import statistics
import subprocess

import pytest

from bench import rl_s4_summary as s4
from bench import rl_s5_summary as s
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rl_s5_t4"
S4 = ROOT / "results/rl_s4_t4"
S2 = ROOT / "results/rl_s2_t4"
DOC = ROOT / "docs/rl_s5_t4.md"
PIN = "dde8ff0892c7a166e832a94f85c7082b71293dec"  # tag rl-s5-pin
HEADING = "## The outcome (2026-12-30)"
# the prediction as merged with the pin (PR 140) stays a byte prefix
BEFORE_OUTCOME_BYTES = 6261
BEFORE_OUTCOME_SHA256 = (
    "af0a4d33ef105efe1239864cea03378c32dd71ac0dba58393b73a57e33368628"
)
# rl.run train's settings that session 5 changed from session 2's seed 0
CONFIG_CHANGES = {"deadline_s", "save_at", "save_dir", "save_dtype"}
README_PREFIX = "| The same analysis on a retrain that boxes its answers"


def _json(p: pathlib.Path):
    return json.loads(p.read_text())


def _jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _summary(run: pathlib.Path = OUT) -> dict:
    return _json(run / "summary.json")


def _evals(run: pathlib.Path) -> dict:
    return {(e["step"], e["set"]): e for e in _jsonl(run / "train/evals.jsonl")}


def _patch(run: pathlib.Path = OUT) -> list[dict]:
    return _jsonl(run / "interp/patch.jsonl")


def _kernel() -> list[dict]:
    return _json(OUT / "kernel.log")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _git_blob(rev_path: str) -> bytes | None:
    """A blob at a commit; None without git or the commit (an export or a
    shallow checkout). GIT_* variables are dropped so a hook's GIT_DIR or
    GIT_INDEX_FILE cannot point git at another repository."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        r = subprocess.run(
            ["git", "show", rev_path],
            cwd=ROOT,
            capture_output=True,
            check=False,
            env=env,
        )
    except FileNotFoundError:
        return None
    return r.stdout if r.returncode == 0 else None


def _f3(x: float) -> str:
    return f"{x:.3f}"


def _e4(x: float) -> str:
    return f"{x * 1e4:.2f}"


def _sg(x: int) -> str:
    return "0" if x == 0 else f"{x:+d}"


def _rng(xs) -> str:
    return f"{_f3(min(xs))} to {_f3(max(xs))}"


def _and(xs) -> str:
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else f"{', '.join(xs[:-1])} and {xs[-1]}"


def _recovery(run: pathlib.Path = OUT) -> tuple[int, int, callable]:
    p = _patch(run)
    base = next(r for r in p if r["kind"] == "base")["solved"]
    trained = next(r for r in p if r["kind"] == "trained")["solved"]
    return base, trained, lambda r: (r["solved"] - base) / (trained - base)


def _windows(w: int, run: pathlib.Path = OUT) -> list[dict]:
    return sorted(
        (r for r in _patch(run) if r["kind"] == "window" and r["width"] == w),
        key=lambda r: r["layers"][0],
    )


def _flat(d: dict, pre: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def _tail_len(run: pathlib.Path) -> float:
    st = _jsonl(run / "train/steps.jsonl")
    return statistics.mean(r["completion_len_mean"] for r in st[90:100])


def _s4_measured(run: pathlib.Path) -> list[str]:
    """What session 4's ten items measured on one run, from its summary and
    raw files."""
    sm = _summary(run)
    p1, p2, p3 = sm["part1"], sm["part2"], sm["part3"]
    layers = p2["layers"]
    cb = s4.control_best([r["control_base"] for r in layers])
    ct = s4.control_best([r["control_trained"] for r in layers])
    bb, bt = p2["best_layer"]["base"], p2["best_layer"]["trained"]
    lo, hi = p2["shift_ci95"]
    ci = sm["gsm8k"]["step100_ci95"]
    bw = p3["best_window"]
    rr = p3["random_recoveries"]
    ntests = _json(run / "tests.result.json")["last"].split()[0]
    records = _json(run / "probe.result.json")["records"]
    return [
        f"{ntests} tests passed; every part rc 0; {records} probe records;"
        f' part 3 stopped "{p3["stopped"]}"',
        f"step-100 GSM8K {_f3(sm['gsm8k']['step100'])} (95% interval"
        f" {_f3(ci[0])} to {_f3(ci[1])})",
        f"top-quarter share {_f3(p1['share'])} (layers {_and(p1['top_quarter'])})",
        f"base: lower end {_f3(layers[bb]['base_ci95'][0])} at position {bb},"
        f" against the controls' best {_f3(cb)}; trained:"
        f" {_f3(layers[bt]['trained_ci95'][0])} at position {bt}, against"
        f" {_f3(ct)}",
        f"L90 at position {p2['l90']['base']} (base) and {p2['l90']['trained']}"
        f" (trained): shift {_sg(p2['shift'])}, interval {_sg(lo)} to {_sg(hi)};"
        f" {p2['shift_dropped']} resamples dropped",
        f"the trained model whole solves {_f3(p3['trained_share'])} of the"
        f" {p3['n']} newly solved problems; the base anchor"
        f" {_f3(p3['base_share'])}",
        f"all 24 layers recover {_f3(p3['all_layers_recovery'])}",
        f"w = {p3['width']}",
        f"the best window at w is layers {bw[0]} to {bw[-1]}",
        f"{_f3(p3['best_window_recovery'])}, against {len(rr)} random sets of"
        f" {p3['width']} layers at {_rng(rr)}",
    ]


S4_ITEMS = [
    ("1. The session ran as planned", "every check"),
    ("2. The retrain lands where session 2's seeds did", "0.49 to 0.57"),
    ("3. Part 1, the change is spread", "0.26 to 0.36"),
    ("4. Part 2 finds signal", "above every shuffle's best"),
    ('5. Part 2 reads "no shift"', '"no shift"'),
    ("6. Part 3's anchors are valid", "at least 0.95; at most 0.05"),
    ("7. The decoder layers carry the change", "at least 0.85"),
    ("8. No single layer, and no handful, decides it", "4 to 12"),
    ("9. The deciding window is late", "starts at layer 12 or later"),
    ("10. The window beats chance", "above all 8"),
]


def render() -> str:
    """The doc's outcome section, from the committed files."""
    sm, sm4 = _summary(), _summary(S4)
    p1, p2, p3 = sm["part1"], sm["part2"], sm["part3"]
    q1, q2, q3 = sm4["part1"], sm4["part2"], sm4["part3"]
    ev, ev4, ev2 = _evals(OUT), _evals(S4), _evals(S2 / "seed0")
    e0, e100 = ev[(0, "gsm8k")], ev[(100, "gsm8k")]
    sha = _json(OUT / "setup.result.json")["sha"]
    ntests = _json(OUT / "tests.result.json")["last"].split()[0]
    records = _json(OUT / "probe.result.json")["records"]
    lo, hi = p2["shift_ci95"]
    bw = p3["best_window"]

    def yes(b: bool) -> str:
        return "yes" if b else "no"

    o = [
        "",
        HEADING,
        "",
        "Run on Kaggle's two T4s on 2026-12-30, once, at the pinned commit",
        f"{sha} (tag rl-s5-pin), merged with",
        "this prediction in PR 140.",
        "",
        "- **results/rl_s5_t4/:** the session's raw output, equal to its bundle,",
        "  plus the kernel log.",
        "- **results/rl_s5_t4/summary.json:** the frozen scorer's output; the",
        "  scorer's bytes are the pin's.",
        "",
        f'**Verdict: "{sm["verdict"]}."** All five items hold,',
        "the predicted verdict. The retrain put"
        f" {_f3(e100['boxed_rate'])} of its step-100 GSM8K answers in a"
        " `\\boxed{}`",
        f'(session 4: {_f3(s.S4_BOXED100)}); part 2 reads "{p2["reading"]}" and'
        " part 3's best window at w",
        f"starts at layer {p3['best_window_start']}, in the first half. Session"
        " 4's own scorer gives",
        f'"{sm["s4_verdict"]}" on this run, as on session 4\'s: its items'
        f" {_and([k for k, v in sm['s4_items'].items() if not v])} fail again.",
        "",
        "Layers are numbered 0 to 23. Part 2's positions count from the embedding",
        "output, position 0; position k is the output of layer k − 1.",
        "",
        "| Item | Measured | Band or rule | Holds |",
        "|---|---|---|---|",
        f"| 1. The session ran as planned | every check of session 4's item 1"
        f" (the pinned commit, clean; two T4s; {ntests} tests passed; the dry"
        " part, the train part (100 steps, the checkpoint saved) and the three"
        f" analysis parts each rc 0; {records} probe records; part 3 stopped"
        f' "{p3["stopped"]}"); all ten evaluations present once, each over its'
        f" full set (1,319 GSM8K problems, 500 MATH-500) | every check |"
        f" {yes(sm['items']['1'])} |",
        f"| 2. The retrain lands where session 2's seeds did | step-100 GSM8K"
        f" {_f3(sm['gsm8k']['step100'])} (95% interval"
        f" {_f3(sm['gsm8k']['step100_ci95'][0])} to"
        f" {_f3(sm['gsm8k']['step100_ci95'][1])}) | 0.49 to 0.57 |"
        f" {yes(sm['items']['2'])} |",
        f"| 3. The retrain boxes its answers | step-100 GSM8K boxed rate"
        f" {_f3(sm['boxed']['100'])}; session 4: {_f3(s.S4_BOXED100)} |"
        f" at least {s.BOXED_MIN} | {yes(sm['items']['3'])} |",
        f'| 4. Part 2 reads as in session 4 | "{p2["reading"]}": L90 at position'
        f" {p2['l90']['base']} (base) and {p2['l90']['trained']} (trained),"
        f" shift {_sg(p2['shift'])}, interval {_sg(lo)} to {_sg(hi)} |"
        f' "no shift" | {yes(sm["items"]["4"])} |',
        f'| 5. Part 3 reads as in session 4 | "{p3["reading"]}": half reached'
        f" at w = {p3['width']}; the best window is layers {bw[0]} to {bw[-1]}"
        f" (recovery {_f3(p3['best_window_recovery'])}) | the best window"
        f" starts before layer 12 | {yes(sm['items']['5'])} |",
        "",
        "**Every evaluation.** Greedy, over the full sets (1,319 GSM8K problems,",
        "500 MATH-500); the boxed rate is the share of answers in a `\\boxed{}`.",
        "Session 2's seed 0, the same seed and configuration, is beside.",
        "",
        "| Step | GSM8K | GSM8K boxed | MATH-500 | MATH-500 boxed |"
        " Session 2's seed 0: GSM8K | Session 2's seed 0: GSM8K boxed |",
        "|---|---|---|---|---|---|---|",
    ]
    for st in s.SCHEDULE:
        g, m, g2 = ev[(st, "gsm8k")], ev[(st, "math500")], ev2[(st, "gsm8k")]
        assert (g["accuracy"], g["boxed_rate"]) == (
            sm["accuracy"]["gsm8k"][str(st)],
            sm["boxed"][str(st)],
        )
        assert m["accuracy"] == sm["accuracy"]["math500"][str(st)]
        o.append(
            f"| {st} | {_f3(g['accuracy'])} | {_f3(g['boxed_rate'])} |"
            f" {_f3(m['accuracy'])} | {_f3(m['boxed_rate'])} |"
            f" {_f3(g2['accuracy'])} | {_f3(g2['boxed_rate'])} |"
        )
    failed = [k for k, v in sm["s4_items"].items() if not v]
    m5, m4 = _s4_measured(OUT), _s4_measured(S4)
    o += [
        "",
        "**Session 4's ten items on this run.** Session 4's scorer, unchanged, on this",
        f'session\'s raw files gives "{sm["s4_verdict"]}":'
        f" {sum(sm['s4_items'].values())} items hold, and items {_and(failed)}"
        " do not,",
        f'as in session 4 ("{sm4["verdict"]}", items'
        f" {_and([k for k, v in sm4['items'].items() if not v])}).",
        "",
        "| Item | This run | Session 4 | Band or rule | Holds (this run; session 4) |",
        "|---|---|---|---|---|",
    ]
    for i, (name, band) in enumerate(S4_ITEMS):
        k = str(i + 1)
        o.append(
            f"| {name} | {m5[i]} | {m4[i]} | {band} |"
            f" {yes(sm['s4_items'][k])}; {yes(sm4['items'][k])} |"
        )
    c0, c100 = e0["correct"], e100["correct"]
    a100, b100 = ev2[(100, "gsm8k")]["correct"], ev4[(100, "gsm8k")]["correct"]
    a0 = ev2[(0, "gsm8k")]["correct"]
    broke = sum(1 for x, z in zip(c0, c100) if x and not z)
    s2new = len(s4.newly_solved(a0, a100))
    s2broke = sum(1 for x, z in zip(a0, a100) if x and not z)
    s4broke = sum(1 for x, z in zip(c0, b100) if x and not z)
    o += [
        "",
        "**The retrain against session 2's seed 0 and session 4.** All three"
        " evaluate the",
        f"same base model at step 0: GSM8K {_f3(e0['accuracy'])}, identical"
        " problem by problem.",
        f"At step 100 this retrain scores {_f3(e100['accuracy'])}, against"
        f" {_f3(ev2[(100, 'gsm8k')]['accuracy'])} (session 2's seed 0)",
        f"and {_f3(ev4[(100, 'gsm8k')]['accuracy'])} (session 4); it agrees with"
        f" them on correctness for {sum(x == z for x, z in zip(c100, a100)):,}"
        f" and {sum(x == z for x, z in zip(c100, b100)):,}",
        f"of the 1,319 problems. Its newly solved set has {p3['n']} problems"
        f" ({s2new} and {q3['n']}), and",
        f"{broke} went the other way ({s2broke} and {s4broke}).",
        "",
        "**Part 1, which layers moved.** Relative change ||W100 − W0|| / ||W0||, in",
        "units of 10⁻⁴; rank 1 moved most. Session 4's figures are beside.",
        "",
        "| Layer | Rank | Both blocks | Attention | MLP | Session 4: rank |"
        " Session 4: both blocks | Session 4: attention | Session 4: MLP |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    rank = {ly: i + 1 for i, ly in enumerate(p1["ranked"])}
    rank4 = {ly: i + 1 for i, ly in enumerate(q1["ranked"])}
    for ly in range(s4.N_LAYERS):
        o.append(
            f"| {ly} | {rank[ly]} | {_e4(p1['rel'][ly])} | {_e4(p1['attn'][ly])} |"
            f" {_e4(p1['mlp'][ly])} | {rank4[ly]} | {_e4(q1['rel'][ly])} |"
            f" {_e4(q1['attn'][ly])} | {_e4(q1['mlp'][ly])} |"
        )

    def low(q: dict) -> list[int]:
        return [ly for ly in range(s4.N_LAYERS) if q["rel"][ly] < 1e-3]

    def rest(q: dict) -> list[float]:
        return [q["rel"][ly] for ly in range(s4.N_LAYERS) if ly not in low(q)]

    attn, attn4 = p1["attn"], q1["attn"]
    o += [
        "",
        "In the same units, the embedding moved"
        f" {_e4(p1['other']['model.embed_tokens.weight'])} (session 4:"
        f" {_e4(q1['other']['model.embed_tokens.weight'])}) and the final norm",
        f"{_e4(p1['other']['model.norm.weight'])}"
        f" ({_e4(q1['other']['model.norm.weight'])}). Layers {_and(low(p1))}"
        f" moved least ({', '.join(_e4(p1['rel'][ly]) for ly in low(p1))};",
        f"session 4: layers {_and(low(q1))}); the other {len(rest(p1))} lie"
        f" between {_e4(min(rest(p1)))} and {_e4(max(rest(p1)))}",
        f"({_e4(min(rest(q1)))} and {_e4(max(rest(q1)))}). The MLP blocks moved"
        f" {_e4(min(p1['mlp']))} to {_e4(max(p1['mlp']))}",
        f"({_e4(min(q1['mlp']))} to {_e4(max(q1['mlp']))}); the attention blocks"
        f" from {_e4(min(attn))} at layer {attn.index(min(attn))} to",
        f"{_e4(max(attn))} at layer {attn.index(max(attn))} ({_e4(min(attn4))}"
        f" at layer {attn4.index(min(attn4))} to {_e4(max(attn4))} at layer"
        f" {attn4.index(max(attn4))}).",
        "",
        "**Part 2, every position.** AUC of the out-of-fold probe scores, with 95%",
        "intervals from the paired bootstrap; the controls are the three shuffles'",
        "AUCs. The base columns are the same in both sessions: the same base",
        "model, problems and labels gave the same base AUCs, intervals and",
        "controls at every position. Session 4's trained columns are beside.",
        "",
        "| Position | Base AUC | Trained AUC | Trained − base | Controls, base |"
        " Controls, trained | Session 4: trained AUC | Session 4: trained − base |"
        " Session 4: controls, trained |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def ci3(c) -> str:
        return f"({_f3(c[0])} to {_f3(c[1])})"

    def dif(r) -> str:
        return (
            f"{r['diff']:+.3f} ({r['diff_ci95'][0]:+.3f} to {r['diff_ci95'][1]:+.3f})"
        )

    def ctl(c) -> str:
        return " / ".join(_f3(x) for x in c)

    layers, layers4 = p2["layers"], q2["layers"]
    for r, r4 in zip(layers, layers4):
        o.append(
            f"| {r['layer']} | {_f3(r['base'])} {ci3(r['base_ci95'])} |"
            f" {_f3(r['trained'])} {ci3(r['trained_ci95'])} | {dif(r)} |"
            f" {ctl(r['control_base'])} | {ctl(r['control_trained'])} |"
            f" {_f3(r4['trained'])} {ci3(r4['trained_ci95'])} | {dif(r4)} |"
            f" {ctl(r4['control_trained'])} |"
        )
    base, trained, rec = _recovery()
    base4, trained4, rec4 = _recovery(S4)
    o += [
        "",
        "**Part 3, every width and every random set.** Recovery over this run's",
        f"{p3['n']} newly solved problems; the base anchor solves {base}, the"
        f" trained model {trained}",
        f"(session 4: {q3['n']} problems; {base4} and {trained4}). This run"
        f" stopped at width {p3['width']}.",
        "",
        "| Width | Windows | Best window | Best recovery | Median recovery |"
        " Session 4: best window | Session 4: best recovery |"
        " Session 4: median recovery |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def where(b: dict) -> str:
        ls = b["layers"]
        return f"layer {ls[0]}" if len(ls) == 1 else f"layers {ls[0]} to {ls[-1]}"

    def best(ws: list[dict], f) -> dict:
        return max(ws, key=lambda r: (f(r), -r["layers"][0]))

    for w in range(1, q3["width"] + 1):
        ws4 = _windows(w, S4)
        theirs = (
            f" {where(best(ws4, rec4))} | {_f3(q3['per_width_best'][str(w)])} |"
            f" {_f3(statistics.median(rec4(r) for r in ws4))} |"
        )
        ws = _windows(w)
        if ws:
            ours = (
                f" {len(ws)} | {where(best(ws, rec))} |"
                f" {_f3(p3['per_width_best'][str(w)])} |"
                f" {_f3(statistics.median(rec(r) for r in ws))} |"
            )
        else:
            ours = " not run | | | |"
        o.append(f"| {w} |{ours}{theirs}")
    rand = [r for r in _patch() if r["kind"] == "random"]
    rand4 = [r for r in _patch(S4) if r["kind"] == "random"]
    o += [
        "",
        "| Random set | Layers | Recovery | Session 4: layers | Session 4: recovery |",
        "|---|---|---|---|---|",
    ]
    for i, (r, r4) in enumerate(zip(rand, rand4)):
        o.append(
            f"| {i + 1} | {', '.join(map(str, r['layers']))} | {_f3(rec(r))} |"
            f" {', '.join(map(str, r4['layers']))} | {_f3(rec4(r4))} |"
        )
    e2, e4 = ev2, ev4
    rr, rr4 = p3["random_recoveries"], q3["random_recoveries"]
    w1 = [rec(r) for r in _windows(1)]
    w14 = [rec4(r) for r in _windows(1, S4)]
    late = [
        max(rec(r) for r in _windows(w) if r["layers"][0] >= 12)
        for w in range(1, p3["width"] + 1)
    ]
    early = [layers[i]["diff"] for i in range(11)]
    early4 = [layers4[i]["diff"] for i in range(1, 13)]
    d3 = [layers[i]["diff"] for i in (22, 23, 24)]
    d34 = [layers4[i]["diff"] for i in (22, 23, 24)]
    k = _kernel()
    span = (k[-1]["time"] - k[0]["time"]) / 3600
    step_mean = statistics.mean(r["step_s"] for r in _jsonl(OUT / "train/steps.jsonl"))
    step4 = statistics.mean(r["step_s"] for r in _jsonl(S4 / "train/steps.jsonl"))
    s2_step = _json(S2 / "summary.json")["seeds"][0]["step_s_mean"]
    s2_train = [
        _json(S2 / f"seed{n}/train.result.json")["part_minutes"] for n in (0, 1, 2)
    ]

    def part(n: str) -> float:
        return _json(OUT / f"{n}.result.json")["part_minutes"]

    def g(st: int, e: dict = ev, key: str = "accuracy") -> float:
        return e[(st, "gsm8k")][key]

    o += [
        "",
        "**Read with care:**",
        "",
        "- **One run cannot separate the schedule from chance,** as the prediction",
        "  says up front. The retrain boxed; that is consistent with session 2's",
        "  schedule mattering and with run-to-run nondeterminism alone.",
        "- **The format came early and the answers grew long.** The boxed rate was",
        f"  {_f3(g(25, key='boxed_rate'))} at step 25, where session 2's seed 0"
        f" had {_f3(g(25, e2, 'boxed_rate'))}. The mean answer",
        f"  length at step 100 was {g(100, key='mean_len'):.0f} tokens (session"
        f" 2's seed 0: {g(100, e2, 'mean_len'):.0f}; session 4:"
        f" {g(100, e4, 'mean_len'):.0f}),",
        "  and training completions over steps 90 to 99 averaged"
        f" {_tail_len(OUT):.0f} tokens",
        f"  ({_tail_len(S2 / 'seed0'):.0f}; {_tail_len(S4):.0f}). This is post"
        " hoc and outside the scored items.",
        "- **Step 100 is not this run's best evaluation.** GSM8K was"
        f" {_f3(g(75))} at step 75",
        f"  and {_f3(g(100))} at step 100 (session 2's seed 0: {_f3(g(75, e2))}"
        f" and {_f3(g(100, e2))}). Item 2",
        "  scores step 100, inside the band.",
        "- **Half the gain is cheap, again.** Single trained layers recover up to",
        f"  {_f3(max(w1))}, and the {len(rr)} random sets of {p3['width']} layers"
        f" {_rng(rr)}. The best window",
        "  beats the best random set by"
        f" {_f3(p3['best_window_recovery'] - max(rr))} (session 4:"
        f" {_f3(q3['best_window_recovery'] - max(rr4))}); w = {p3['width']}",
        "  does not mark a sharp locus.",
        "- **Single layers: middle, not late, again.** Alone, each of layers 3 to 11",
        f"  recovers {_rng(w1[3:12])} (session 4: {_rng(w14[3:12])}); each of"
        f" layers 16 to 22,",
        f"  {_rng(w1[16:23])} ({_rng(w14[16:23])}). The best windows starting at"
        " layer 12 or later",
        f"  recover {_and(_f3(x) for x in late)} at widths"
        f" {_and(range(1, p3['width'] + 1))}.",
        "- **The trained probe's early gap is gone; its late gap is not.** At",
        f"  positions 0 to 10 the trained AUC is below the base's ({min(early):+.3f} to",
        f"  {max(early):+.3f}; every interval includes 0), where session 4's",
        f"  stood above it at positions 1 to 12 ({min(early4):+.3f} to"
        f" {max(early4):+.3f}). The difference is",
        f"  again largest at the last three positions ({_rng(d3)}, each interval",
        f"  above 0; session 4: {_rng(d34)}). The two models have different labels and",
        "  base rates, so this does not compare levels (part 2's own caution).",
        f"- **Time:** {span:.2f} hours by the kernel log, against 2.6 to 3.7"
        " expected and the",
        f"  4.02 h hard stop. Steps averaged {step_mean:.1f} s (session 2's seed"
        f" 0: {s2_step:.1f}; session 4:",
        f"  {step4:.1f}); the train part took {part('train'):.1f} min (session 2's"
        f" train parts: {min(s2_train):.1f}",
        f"  to {max(s2_train):.1f}). Part 2 took {part('probe'):.1f} min and part"
        f" 3 {part('patch'):.1f} min for {len(_patch())} layer sets",
        "  (up to about 75 expected).",
        '- **One seed, one model, one task,** as "Limits" says.',
    ]
    return "\n".join(o) + "\n"


def test_the_pinned_code_and_doc():
    """The scorers, kernel and analyses are the pin's bytes; the prediction
    stays a byte prefix and the outcome only appends."""
    raw = DOC.read_bytes()
    assert _sha(raw[:BEFORE_OUTCOME_BYTES]) == BEFORE_OUTCOME_SHA256
    assert raw[BEFORE_OUTCOME_BYTES:].startswith(f"\n{HEADING}\n".encode())
    if _git_blob(f"{PIN}:bench/rl_s5_summary.py") is None:
        pytest.skip("no git history (an export or a shallow checkout)")
    for path in (
        "bench/rl_s5_summary.py",
        "bench/rl_s4_summary.py",
        "scripts/kaggle_rl_s5.py",
        "rl/interp.py",
    ):
        assert (ROOT / path).read_bytes() == _git_blob(f"{PIN}:{path}"), path
    assert _git_blob(f"{PIN}:docs/rl_s5_t4.md") == raw[:BEFORE_OUTCOME_BYTES]


def test_the_session_ran_the_pin_to_the_end():
    setup = _json(OUT / "setup.result.json")
    assert setup["sha"] == setup["sha_pinned"] == PIN and setup["dirty"] == ""
    assert setup["seed"] == "0" and setup["gpu"] == "Tesla T4" and setup["gpus"] == "2"
    assert setup["revision_in_path"] is True
    assert "060db6499f32faf8b98477b0a26969ef7d8b9987" in setup["model_path"]
    tests = _json(OUT / "tests.result.json")
    assert tests["ok"] and tests["rc"] == 0 and tests["failed"] == []
    assert tests["last"].startswith("243 passed")
    for part in ("dry", "train", "weights", "probe", "patch"):
        assert _json(OUT / f"{part}.result.json")["rc"] == 0, part
    train = _json(OUT / "train.result.json")
    assert train["seed"] == 0 and train["steps"] == 100
    assert [r["step"] for r in _jsonl(OUT / "train/steps.jsonl")] == list(range(100))
    ev = _evals(OUT)
    assert sorted(ev) == sorted((st, n) for st in s.SCHEDULE for n in s.SETS)
    assert all(e["n"] == s.SETS[e["set"]] for e in ev.values())
    assert _json(OUT / "probe.result.json")["records"] == s4.PROBE_RECORDS == 200
    assert _json(OUT / "patch.result.json")["done"] == {"stopped": "done", "width": 2}
    log = "".join(e["data"] for e in _kernel())
    assert re.search(r"\nALL DONE in [0-9.]+ min; bundle at ", log)
    assert "HARD STOP" not in log.upper().replace("_", " ")


def test_the_retrain_is_session_2s_seed_0():
    """The config differs from session 2's seed 0 only in the saved
    checkpoint and the deadline: the evaluation schedule is session 2's."""
    a = _flat(_json(S2 / "seed0/train/config.json"))
    b = _flat(_json(OUT / "train/config.json"))
    assert set(a) - set(b) == set() and set(b) - set(a) == {
        "args.save_dtype",
        "args.save_dir",
    }
    changed = {k.split(".")[-1] for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert changed == CONFIG_CHANGES
    assert b["args.save_dtype"] == "fp32" and b["args.eval_at"] == "0,25,50,75,100"
    assert b["args.math500"] is True


def test_the_committed_summary_is_the_scorers_output():
    assert json.loads(json.dumps(s.score(s.load_dir(str(OUT))))) == _summary()


def test_session_4s_scorer_agrees_on_this_run():
    sm = _summary()
    base = json.loads(json.dumps(s4.score(s4.load_dir(str(OUT)))))
    assert base["items"] == sm["s4_items"] and base["verdict"] == sm["s4_verdict"]
    assert sm["s4_verdict"] == "mixed"
    assert [k for k, v in sm["s4_items"].items() if not v] == ["8", "9"]


def test_the_outcome_section_is_rendered_from_the_files():
    raw = DOC.read_text()
    assert raw[raw.index(f"\n{HEADING}\n") :] == render()


def test_the_verdict_and_items():
    sm = _summary()
    assert sm["verdict"] == s.HOLDS and sm["items_held"] == 5
    assert all(sm["items"].values()) and all(sm["ran"].values())
    assert sm["boxed"]["100"] >= s.BOXED_MIN > s.S4_BOXED100
    assert sm["part2"]["reading"] == s.S4_READINGS["part2"] == "no shift"
    assert sm["part3"]["reading"] == s.S4_READINGS["part3"] == "first half"
    assert sm["part3"]["best_window_start"] < s4.N_LAYERS // 2


def test_part3_recomputed_from_the_raw_records():
    """Recovery, per-width bests, the random sets and the anchors, from
    patch.jsonl alone."""
    sm, (base, trained, rec) = _summary()["part3"], _recovery()
    n = len(_json(OUT / "interp/patch_set.json")["indices"])
    assert n == sm["n"] == 289
    assert (base / n, trained / n) == (sm["base_share"], sm["trained_share"])
    (allr,) = [r for r in _patch() if r["kind"] == "all_layers"]
    assert rec(allr) == sm["all_layers_recovery"]
    for w in (1, 2):
        assert max(rec(r) for r in _windows(w)) == sm["per_width_best"][str(w)]
    assert _windows(3) == []
    assert len(_windows(1)) + len(_windows(2)) == 47 == sm["windows_evaluated"]
    rand = [r for r in _patch() if r["kind"] == "random"]
    assert [rec(r) for r in rand] == sm["random_recoveries"]
    assert all(len(r["layers"]) == 2 for r in rand)
    assert max(rec(r) for r in _windows(2)) == sm["best_window_recovery"]
    assert [r for r in _windows(2) if rec(r) == sm["best_window_recovery"]][0][
        "layers"
    ] == sm["best_window"]
    # width 2 is the first to reach half
    assert sm["per_width_best"]["1"] < s4.HALF <= sm["per_width_best"]["2"]


def test_the_words_of_the_outcome():
    """What the prose claims beyond its figures."""
    sm, sm4 = _summary(), _summary(S4)
    p1, p2, p3 = sm["part1"], sm["part2"], sm["part3"]
    ev, ev4, ev2 = _evals(OUT), _evals(S4), _evals(S2 / "seed0")
    # identical problem by problem at step 0, in all three
    c0 = ev[(0, "gsm8k")]["correct"]
    assert c0 == ev2[(0, "gsm8k")]["correct"] == ev4[(0, "gsm8k")]["correct"]
    # the base columns of part 2 are the same in both sessions
    for r, r4 in zip(p2["layers"], sm4["part2"]["layers"], strict=True):
        for key in ("base", "base_ci95", "control_base"):
            assert r[key] == r4[key], (r["layer"], key)
    # the four least-moved layers are 0, 1, 2 and 8, all under 1e-3, as in
    # session 4
    for q in (p1, sm4["part1"]):
        assert sorted(q["ranked"][-4:]) == [0, 1, 2, 8]
        assert (
            max(q["rel"][ly] for ly in (0, 1, 2, 8))
            < 1e-3
            <= min(q["rel"][ly] for ly in range(24) if ly not in (0, 1, 2, 8))
        )
    # the format came early and the answers grew long
    assert (
        ev[(25, "gsm8k")]["boxed_rate"] > 0.95 > 0.5 > ev2[(25, "gsm8k")]["boxed_rate"]
    )
    assert (
        ev[(100, "gsm8k")]["mean_len"]
        > ev2[(100, "gsm8k")]["mean_len"]
        > ev4[(100, "gsm8k")]["mean_len"]
    )
    assert _tail_len(OUT) > _tail_len(S2 / "seed0") > _tail_len(S4)
    # step 100 is not this run's best evaluation
    acc = sm["accuracy"]["gsm8k"]
    assert max(acc.values()) == acc["75"] > acc["100"]
    # half the gain is cheap: the best window clears chance by under 0.1
    rr = p3["random_recoveries"]
    assert 0 < p3["best_window_recovery"] - max(rr) < 0.1
    # middle, not late
    _, _, rec = _recovery()
    w1 = [rec(r) for r in _windows(1)]
    assert min(w1[3:12]) > max(w1[16:23])
    assert all(
        max(rec(r) for r in _windows(w) if r["layers"][0] >= 12) < s4.HALF
        for w in (1, 2)
    )
    # the early gap is gone (every interval includes 0); session 4's stood
    # above 0; the late gap stays largest, each interval above 0
    layers, layers4 = p2["layers"], sm4["part2"]["layers"]
    assert all(
        layers[i]["diff"] < 0
        and layers[i]["diff_ci95"][0] < 0 < layers[i]["diff_ci95"][1]
        for i in range(11)
    )
    assert all(layers4[i]["diff"] > 0 for i in range(1, 13))
    for ls in (layers, layers4):
        assert all(ls[i]["diff_ci95"][0] > 0 for i in (22, 23, 24))
        assert max(ls[i]["diff"] for i in range(22)) < min(
            ls[i]["diff"] for i in (22, 23, 24)
        )
    # time: inside the 2.6 to 3.7 h expected and under the hard stop;
    # part 3 under its estimate
    k = _kernel()
    span = k[-1]["time"] - k[0]["time"]
    assert 2.6 < span / 3600 < 3.7 and span < 14460
    assert _json(OUT / "patch.result.json")["part_minutes"] < 75
    assert len(_patch()) == 58


def _readme_row() -> str:
    rows = [
        line
        for line in (ROOT / "README.md").read_text().splitlines()
        if line.startswith(README_PREFIX)
    ]
    assert len(rows) == 1, "README row missing or doubled"
    return rows[0]


def readme_row() -> str:
    """The README row, from the committed files, rounded as
    tests/readme_numbers.json directs: the retrain's accuracy, boxed rate and
    best-window recovery are findings and round down; session 4's boxed rate
    is the comparison and rounds in its favour (up); the random sets' range
    rounds outward, so it contains every set (low end down, high end up)."""
    sm = _summary()
    p2, p3 = sm["part2"], sm["part3"]
    rr = p3["random_recoveries"]
    bw = p3["best_window"]

    def d3(x: float, way: str) -> str:
        return directed(x, "{:.3f}", way)

    assert p2["reading"] == "no shift" and p3["best_window_start"] < 12
    assert len(bw) == 2
    return (
        f"{README_PREFIX} (Kaggle, two T4s, Qwen2.5-0.5B; the row above's"
        " retrain, run again under the zero-RL run's evaluation schedule) |"
        " **As predicted, the row above's reading holds on a retrain that"
        f" learned the boxed answer format:** {d3(sm['boxed']['100'], 'down')}"
        " of its step-100 GSM8K answers are boxed (the row above's retrain:"
        f" {d3(s.S4_BOXED100, 'up')}), at GSM8K"
        f" {d3(sm['gsm8k']['step100'], 'down')}; correctness is still not"
        f" decodable earlier (L90 is {p2['l90']['base']} before and"
        f" {p2['l90']['trained']} after; the interval includes no shift), and"
        " half the gain on newly solved problems comes back with the trained"
        f" weights of just {p3['width']} adjacent layers in the first half"
        f" (layers {bw[0]} and {bw[1]}). One run cannot tell the schedule from"
        f" chance | {len(rr)} random sets of {p3['width']} trained layers:"
        f" {d3(min(rr), 'down')} to {d3(max(rr), 'up')} of the gain, against"
        f" {d3(p3['best_window_recovery'], 'down')} for the best window |"
        " [rl_s5_t4.md](docs/rl_s5_t4.md) |"
    )


def test_the_readme_row():
    assert _readme_row() == readme_row()
    lines = (ROOT / "README.md").read_text().splitlines()
    i = next(n for n, x in enumerate(lines) if x.startswith(README_PREFIX))
    assert lines[i - 1].startswith("| What RL changed inside the model")
