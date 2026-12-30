"""RL session 4's outcome (Kaggle 2xT4, 2026-12-29, seed 0 retrained): the code
and doc it was scored with, and every figure the doc's outcome section and the
README row state, recomputed from the committed files.

The outcome section is rendered here from the raw files and summary.json and
compared to the doc byte for byte, so no figure in it is typed by hand. The
other tests check what its words claim (spread, cheap, middle, late, above
0) and recompute the scorer's figures from the raw files on their own."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import statistics
import subprocess

import pytest

from bench import rl_s4_summary as s
from tests.test_readme_numbers import directed

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results/rl_s4_t4"
S2 = ROOT / "results/rl_s2_t4"
DOC = ROOT / "docs/rl_s4_t4.md"
PIN = "3def94e0c0b07408fdacafba3e30198ee25cce9e"  # tag rl-s4-pin
HEADING = "## The outcome (2026-12-29)"
# the doc before the outcome (prediction and the 12-28 addendum) stays a
# byte prefix: the 13,668 bytes merged with the pin
BEFORE_OUTCOME_BYTES = 13668
BEFORE_OUTCOME_SHA256 = (
    "c9ecd9f02b79d13bd1cedb6dace4bd3df0c32beafc1d72ec3f8cffb3aa2022fd"
)
# rl.run train's settings that session 4 changed from session 2's seed 0
CONFIG_CHANGES = {
    "deadline_s",
    "eval_at",
    "math500",
    "save_at",
    "save_dir",
    "save_dtype",
}


def _json(p: pathlib.Path):
    return json.loads(p.read_text())


def _jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def _summary() -> dict:
    return _json(OUT / "summary.json")


def _evals(run: pathlib.Path) -> dict:
    return {(e["step"], e["set"]): e for e in _jsonl(run / "train/evals.jsonl")}


def _patch() -> list[dict]:
    return _jsonl(OUT / "interp/patch.jsonl")


def _kernel() -> list[dict]:
    return _json(OUT / "kernel.log")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _git_blob(rev_path: str) -> bytes | None:
    """A blob at a commit; None without git or the commit (an export or a
    shallow checkout)."""
    try:
        r = subprocess.run(
            ["git", "show", rev_path], cwd=ROOT, capture_output=True, check=False
        )
    except FileNotFoundError:
        return None
    return r.stdout if r.returncode == 0 else None


def _f3(x: float) -> str:
    return f"{x:.3f}"


def _e4(x: float) -> str:
    return f"{x * 1e4:.2f}"


def _rng(xs) -> str:
    return f"{_f3(min(xs))} to {_f3(max(xs))}"


def _recovery() -> tuple[int, int, callable]:
    p = _patch()
    base = next(r for r in p if r["kind"] == "base")["solved"]
    trained = next(r for r in p if r["kind"] == "trained")["solved"]
    return base, trained, lambda r: (r["solved"] - base) / (trained - base)


def _windows(w: int) -> list[dict]:
    return sorted(
        (r for r in _patch() if r["kind"] == "window" and r["width"] == w),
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


def render() -> str:
    """The doc's outcome section, from the committed files."""
    sm = _summary()
    p1, p2, p3 = sm["part1"], sm["part2"], sm["part3"]
    ev, ev2 = _evals(OUT), _evals(S2 / "seed0")
    e0, e100 = ev[(0, "gsm8k")], ev[(100, "gsm8k")]
    s2_100 = ev2[(100, "gsm8k")]
    layers = p2["layers"]
    cb = s.control_best([r["control_base"] for r in layers])
    ct = s.control_best([r["control_trained"] for r in layers])
    bb, bt = p2["best_layer"]["base"], p2["best_layer"]["trained"]
    c0, c100 = e0["correct"], e100["correct"]
    broke = sum(1 for x, z in zip(c0, c100) if x and not z)
    a0, a100 = ev2[(0, "gsm8k")]["correct"], s2_100["correct"]
    agree = sum(x == z for x, z in zip(a100, c100))
    s2new = len(s.newly_solved(a0, a100))
    s2broke = sum(1 for x, z in zip(a0, a100) if x and not z)
    patch = _patch()
    base, trained, rec = _recovery()
    wins = {w: _windows(w) for w in (1, 2, 3)}
    rand = [r for r in patch if r["kind"] == "random"]
    w1 = [rec(r) for r in wins[1]]
    k = _kernel()
    span = (k[-1]["time"] - k[0]["time"]) / 3600
    step_mean = statistics.mean(r["step_s"] for r in _jsonl(OUT / "train/steps.jsonl"))
    s2_step = _json(S2 / "summary.json")["seeds"][0]["step_s_mean"]

    def part(n: str) -> float:
        return _json(OUT / f"{n}.result.json")["part_minutes"]

    def yes(i: int) -> str:
        return "yes" if sm["items"][str(i)] else "no"

    ntests = _json(OUT / "tests.result.json")["last"].split()[0]
    sha = _json(OUT / "setup.result.json")["sha"]
    records = _json(OUT / "probe.result.json")["records"]
    lo, hi = p2["shift_ci95"]
    tq = p1["top_quarter"]
    bw = p3["best_window"]
    rr = p3["random_recoveries"]
    ci = sm["gsm8k"]["step100_ci95"]

    o = [
        "",
        HEADING,
        "",
        "Run on Kaggle's two T4s on 2026-12-29, once, at the pinned commit",
        f"{sha} (tag rl-s4-pin), which",
        "Verifier 2 cleared before the push.",
        "",
        "- **results/rl_s4_t4/:** the session's raw output, equal to its bundle,",
        "  plus the kernel log.",
        "- **results/rl_s4_t4/summary.json:** the frozen scorer's output; the",
        "  scorer's bytes are the pin's.",
        "",
        '**Verdict: "mixed."** Eight of the ten items hold; items 8 and 9 do not.',
        f'Part 2 reads "{p2["reading"]}", and part 3\'s best window at w starts at layer',
        f"{p3['best_window_start']}, in the first half. The prediction was"
        ' "writes the answer out better."',
        "",
        "**Post hoc, read with the verdict: the retrain did not learn session 2's",
        "answer format.** It put"
        f" {_f3(e100['boxed_rate'])} of its step-100 GSM8K answers in a"
        " `\\boxed{}`",
        f"({_f3(e0['boxed_rate'])} at step 0); session 2's seed 0, the same seed"
        f" and configuration, put {_f3(s2_100['boxed_rate'])}",
        f"there, at nearly the same accuracy ({_f3(e100['accuracy'])} against"
        f" {_f3(s2_100['accuracy'])}). Parts 1 to 3 describe this",
        'retrain, which may not be the model that "writes the answer out better"',
        "was about: the prediction took session 2's switch to boxed answers as",
        "given, and none of the items anticipated a retrain without it. This",
        "changes no item; items 8 and 9 fail as scored.",
        "",
        "Layers are numbered 0 to 23. Part 2's positions count from the embedding",
        "output, position 0; position k is the output of layer k − 1.",
        "",
        "| Item | Measured | Band or rule | Holds |",
        "|---|---|---|---|",
        f"| 1. The session ran as planned | the pinned commit, clean; two T4s;"
        f" {ntests} tests passed; the dry part, the train part (100 steps, both"
        " evaluations, the checkpoint saved) and the three analysis parts each"
        f' rc 0; {records} probe records; part 3 stopped "{p3["stopped"]}" |'
        f" every check | {yes(1)} |",
        f"| 2. The retrain lands where session 2's seeds did | step-100 GSM8K"
        f" {_f3(sm['gsm8k']['step100'])} (95% interval {_f3(ci[0])} to"
        f" {_f3(ci[1])}); session 2's seed 0: {_f3(s2_100['accuracy'])} |"
        f" 0.49 to 0.57 | {yes(2)} |",
        f"| 3. Part 1, the change is spread | top-quarter share"
        f" {_f3(p1['share'])} (layers {', '.join(map(str, tq[:-1]))} and"
        f" {tq[-1]}) | 0.26 to 0.36 | {yes(3)} |",
        f"| 4. Part 2 finds signal | base: lower end"
        f" {_f3(layers[bb]['base_ci95'][0])} at position {bb}, against the"
        f" controls' best {_f3(cb)}; trained: {_f3(layers[bt]['trained_ci95'][0])}"
        f" at position {bt}, against {_f3(ct)} | above every shuffle's best |"
        f" {yes(4)} |",
        f'| 5. Part 2 reads "no shift" | L90 at position {p2["l90"]["base"]}'
        f" (base) and {p2['l90']['trained']} (trained): shift {p2['shift']:+d},"
        f" interval {lo:+d} to {hi:+d}; {p2['shift_dropped']} resamples dropped |"
        f' "no shift" | {yes(5)} |',
        f"| 6. Part 3's anchors are valid | the trained model whole solves"
        f" {_f3(p3['trained_share'])} of the {p3['n']} newly solved problems; the"
        f" base anchor {_f3(p3['base_share'])} | at least 0.95; at most 0.05 |"
        f" {yes(6)} |",
        f"| 7. The decoder layers carry the change | all 24 layers recover"
        f" {_f3(p3['all_layers_recovery'])} | at least 0.85 | {yes(7)} |",
        f"| 8. No single layer, and no handful, decides it | w = {p3['width']} |"
        f" 4 to 12 | {yes(8)} |",
        f"| 9. The deciding window is late | the best window at w is layers"
        f" {bw[0]} to {bw[-1]} | starts at layer 12 or later | {yes(9)} |",
        f"| 10. The window beats chance | {_f3(p3['best_window_recovery'])},"
        f" against {len(rr)} random sets of {p3['width']} layers at {_rng(rr)} |"
        f" above all {len(rr)} | {yes(10)} |",
        "",
        "**The retrain against session 2's seed 0.** Both evaluate the same base",
        f"model at step 0: {_f3(e0['accuracy'])}, identical problem by problem."
        " At step 100 the",
        f"retrain scores {_f3(e100['accuracy'])} against"
        f" {_f3(s2_100['accuracy'])}, and the two agree on correctness for"
        f" {agree:,} of the 1,319",
        f"problems. The newly solved set has {p3['n']} problems ({s2new} in"
        " session 2's seed 0),",
        f"and {broke} went the other way ({s2broke}).",
        "",
        "**Part 1, which layers moved.** Relative change ||W100 − W0|| / ||W0||, in",
        "units of 10⁻⁴; rank 1 moved most.",
        "",
        "| Layer | Rank | Both blocks | Attention | MLP |",
        "|---|---|---|---|---|",
    ]
    rank = {ly: i + 1 for i, ly in enumerate(p1["ranked"])}
    for ly in range(s.N_LAYERS):
        o.append(
            f"| {ly} | {rank[ly]} | {_e4(p1['rel'][ly])} | {_e4(p1['attn'][ly])} |"
            f" {_e4(p1['mlp'][ly])} |"
        )
    other = p1["other"]
    low = [ly for ly in range(s.N_LAYERS) if p1["rel"][ly] < 1e-3]
    rest = [p1["rel"][ly] for ly in range(s.N_LAYERS) if ly not in low]
    attn = p1["attn"]
    o += [
        "",
        "In the same units, the embedding moved"
        f" {_e4(other['model.embed_tokens.weight'])} and the final norm"
        f" {_e4(other['model.norm.weight'])}.",
        f"Layers {', '.join(map(str, low[:-1]))} and {low[-1]} moved least"
        f" ({', '.join(_e4(p1['rel'][ly]) for ly in low)}); the other {len(rest)}",
        f"lie between {_e4(min(rest))} and {_e4(max(rest))}. The MLP blocks moved"
        f" almost evenly ({_e4(min(p1['mlp']))} to",
        f"{_e4(max(p1['mlp']))}); the attention blocks moved less and unevenly,"
        f" from {_e4(min(attn))} at layer",
        f"{attn.index(min(attn))} to {_e4(max(attn))} at layer"
        f" {attn.index(max(attn))}.",
        "",
        "**Part 2, every position.** AUC of the out-of-fold probe scores, with 95%",
        "intervals from the paired bootstrap; the controls are the three shuffles'",
        "AUCs.",
        "",
        "| Position | Base AUC | Trained AUC | Trained − base | Controls, base |"
        " Controls, trained |",
        "|---|---|---|---|---|---|",
    ]

    def ci3(c) -> str:
        return f"({_f3(c[0])} to {_f3(c[1])})"

    for r in layers:
        o.append(
            f"| {r['layer']} | {_f3(r['base'])} {ci3(r['base_ci95'])} |"
            f" {_f3(r['trained'])} {ci3(r['trained_ci95'])} | {r['diff']:+.3f}"
            f" ({r['diff_ci95'][0]:+.3f} to {r['diff_ci95'][1]:+.3f}) |"
            f" {' / '.join(_f3(x) for x in r['control_base'])} |"
            f" {' / '.join(_f3(x) for x in r['control_trained'])} |"
        )
    o += [
        "",
        "**Part 3, every width and every random set.** Recovery over the",
        f"{p3['n']} newly solved problems; the base anchor solves {base}, the"
        f" trained model {trained}.",
        "",
        "| Width | Windows | Best window | Best recovery | Median recovery |",
        "|---|---|---|---|---|",
    ]
    for w in (1, 2, 3):
        b = max(wins[w], key=lambda r: (rec(r), -r["layers"][0]))
        where = (
            f"layer {b['layers'][0]}"
            if w == 1
            else f"layers {b['layers'][0]} to {b['layers'][-1]}"
        )
        o.append(
            f"| {w} | {len(wins[w])} | {where} |"
            f" {_f3(p3['per_width_best'][str(w)])} |"
            f" {_f3(statistics.median(rec(r) for r in wins[w]))} |"
        )
    o += ["", "| Random set | Layers | Recovery |", "|---|---|---|"]
    for i, r in enumerate(rand):
        o.append(f"| {i + 1} | {', '.join(map(str, r['layers']))} | {_f3(rec(r))} |")
    late_best = [
        max(rec(r) for r in wins[w] if r["layers"][0] >= 12) for w in (1, 2, 3)
    ]
    tb = [layers[i]["trained"] for i in range(14, 25)]
    d3 = [layers[i]["diff"] for i in (22, 23, 24)]
    o += [
        "",
        "**Read with care:**",
        "",
        "- **The boxed format, in more detail.** Session 2's seed 0 put",
        f"  {_f3(s2_100['boxed_rate'])} of its step-100 answers in a `\\boxed{{}}`;"
        " the retrain, same seed and",
        f"  configuration, put {_f3(e100['boxed_rate'])} there"
        f" ({_f3(e0['boxed_rate'])} at step 0), at nearly the same",
        f"  accuracy. Its mean answer length at step 100 was"
        f" {e100['mean_len']:.0f} tokens, against {s2_100['mean_len']:.0f}.",
        f"  So in this loop the gain to {_f3(e100['accuracy'])} did not need the"
        " switch to boxed",
        "  answers. It does not show the gain is reasoning: the checker reads the",
        "  last number when there is no box, and the boxed share still rose by",
        f"  {_f3(e100['boxed_rate'] - e0['boxed_rate'])}. Item 5's reasoning"
        " leaned on a boxed rate of about 0.95,",
        "  which this run did not reach. This is outside the scored items.",
        "- **Half the gain is cheap.** Single trained layers recover up to",
        f"  {_f3(max(w1))}, and the {len(rr)} random sets of {p3['width']} layers"
        f" recover {_rng(rr)}. The best window",
        f"  beats the best random set by"
        f" {_f3(p3['best_window_recovery'] - max(rr))}. The change is spread so"
        " that a few",
        f"  layers, almost any few, give a large part of it; w = {p3['width']}"
        " does not mark a",
        "  sharp locus.",
        "- **Single layers: middle, not late.** Alone, each of layers 3 to 11 recovers",
        f"  {_rng(w1[3:12])}; each of layers 16 to 22, {_rng(w1[16:23])}. The best"
        " windows starting at",
        f"  layer 12 or later recover {', '.join(_f3(x) for x in late_best)} at"
        " widths 1, 2 and 3.",
        "- **The trained probe stays high to the last position.** The base curve",
        f"  peaks at position {bb} ({_f3(layers[bb]['base'])}) and falls to"
        f" {_f3(layers[24]['base'])} at position 24; the trained",
        f"  curve stays between {_f3(min(tb))} and {_f3(max(tb))} from position 14"
        " on. The difference is",
        f"  largest at the last three positions ({_rng(d3)}, each interval above 0).",
        "  The two models have different labels and base rates, so this does not",
        "  compare levels (part 2's own caution); L90, the scored reading, does not",
        "  move by two positions.",
        f"- **Time:** {span:.2f} hours by the kernel log, against 2.9 to 3.3"
        " expected and the 6.0 h",
        f"  cap. Steps averaged {step_mean:.1f} s (session 2's seed 0:"
        f" {s2_step:.1f}). Part 2 took {part('probe'):.1f} min",
        f"  (about 10 expected) and part 3 {part('patch'):.1f} min for"
        f" {len(patch)} layer sets (40 to 60 expected).",
        '- **One seed, one model, one task,** as "Limits" says.',
    ]
    return "\n".join(o) + "\n"


def test_the_pinned_code_and_doc():
    """The scorer, kernel and analyses are the pin's bytes; the doc up to the
    outcome stays a byte prefix and the outcome only appends."""
    raw = DOC.read_bytes()
    assert _sha(raw[:BEFORE_OUTCOME_BYTES]) == BEFORE_OUTCOME_SHA256
    assert raw[BEFORE_OUTCOME_BYTES:].startswith(f"\n{HEADING}\n".encode())
    if _git_blob(f"{PIN}:bench/rl_s4_summary.py") is None:
        pytest.skip("no git history (an export or a shallow checkout)")
    for path in ("bench/rl_s4_summary.py", "scripts/kaggle_rl_s4.py", "rl/interp.py"):
        assert (ROOT / path).read_bytes() == _git_blob(f"{PIN}:{path}"), path
    assert _git_blob(f"{PIN}:docs/rl_s4_t4.md") == raw[:BEFORE_OUTCOME_BYTES]


def test_the_session_ran_the_pin_to_the_end():
    setup = _json(OUT / "setup.result.json")
    assert setup["sha"] == setup["sha_pinned"] == PIN and setup["dirty"] == ""
    assert setup["seed"] == "0" and setup["gpu"] == "Tesla T4" and setup["gpus"] == "2"
    assert setup["revision_in_path"] is True
    assert "060db6499f32faf8b98477b0a26969ef7d8b9987" in setup["model_path"]
    tests = _json(OUT / "tests.result.json")
    assert tests["ok"] and tests["rc"] == 0 and tests["failed"] == []
    assert tests["last"].startswith("210 passed")
    for part in ("dry", "train", "weights", "probe", "patch"):
        assert _json(OUT / f"{part}.result.json")["rc"] == 0, part
    train = _json(OUT / "train.result.json")
    assert train["seed"] == 0 and train["steps"] == 100
    assert [r["step"] for r in _jsonl(OUT / "train/steps.jsonl")] == list(range(100))
    assert sorted(_evals(OUT)) == [(0, "gsm8k"), (100, "gsm8k")]
    assert all(e["n"] == 1319 for e in _evals(OUT).values())
    assert _json(OUT / "probe.result.json")["records"] == s.PROBE_RECORDS == 200
    assert _json(OUT / "patch.result.json")["done"] == {"stopped": "done", "width": 3}
    log = "".join(e["data"] for e in _kernel())
    assert re.search(r"\nALL DONE in [0-9.]+ min; bundle at ", log)
    assert "HARD STOP" not in log.upper().replace("_", " ")


def test_the_retrain_is_session_2s_seed_0():
    """The config differs from session 2's seed 0 only where the doc's
    setup says: two evaluations, no MATH-500, the saved checkpoint, the
    deadline."""
    a = _flat(_json(S2 / "seed0/train/config.json"))
    b = _flat(_json(OUT / "train/config.json"))
    # session 2 predates --save-dtype and --save-dir: a missing key is None
    assert set(a) - set(b) == set() and set(b) - set(a) == {
        "args.save_dtype",
        "args.save_dir",
    }
    changed = {k.split(".")[-1] for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert changed == CONFIG_CHANGES
    assert b["args.save_dtype"] == "fp32" and b["args.eval_at"] == "0,100"


def test_the_committed_summary_is_the_scorers_output():
    assert json.loads(json.dumps(s.score(s.load_dir(str(OUT))))) == _summary()


def test_the_outcome_section_is_rendered_from_the_files():
    raw = DOC.read_text()
    assert raw[raw.index(f"\n{HEADING}\n") :] == render()


def test_the_verdict_and_items():
    sm = _summary()
    assert sm["verdict"] == "mixed" and sm["items_held"] == 8
    assert [k for k, v in sm["items"].items() if not v] == ["8", "9"]
    assert all(sm["ran"].values())
    assert (
        sm["part2"]["reading"] == "no shift" and sm["part3"]["reading"] == "first half"
    )
    # the frozen verdict rule: "no shift" with the window in the first half
    assert sm["part3"]["best_window_start"] < s.N_LAYERS // 2


def test_part3_recomputed_from_the_raw_records():
    """Recovery, per-width bests, the random sets and the anchors, from
    patch.jsonl alone."""
    sm, (base, trained, rec) = _summary()["part3"], _recovery()
    n = len(_json(OUT / "interp/patch_set.json")["indices"])
    assert n == sm["n"] == 291
    assert (base / n, trained / n) == (sm["base_share"], sm["trained_share"])
    (allr,) = [r for r in _patch() if r["kind"] == "all_layers"]
    assert rec(allr) == sm["all_layers_recovery"]
    for w in (1, 2, 3):
        assert max(rec(r) for r in _windows(w)) == sm["per_width_best"][str(w)]
    assert len(_windows(1)) + len(_windows(2)) + len(_windows(3)) == 69
    assert sm["windows_evaluated"] == 69
    rand = [r for r in _patch() if r["kind"] == "random"]
    assert [rec(r) for r in rand] == sm["random_recoveries"]
    assert all(len(r["layers"]) == 3 for r in rand)
    assert max(rec(r) for r in _windows(3)) == sm["best_window_recovery"]
    assert [r for r in _windows(3) if rec(r) == sm["best_window_recovery"]][0][
        "layers"
    ] == sm["best_window"]
    # width 3 is the first to reach half
    assert sm["per_width_best"]["2"] < s.HALF <= sm["per_width_best"]["3"]


def test_the_words_of_the_outcome():
    """What the prose claims beyond its figures."""
    sm = _summary()
    p1, p2, p3 = sm["part1"], sm["part2"], sm["part3"]
    ev, ev2 = _evals(OUT), _evals(S2 / "seed0")
    # identical problem by problem at step 0
    assert ev[(0, "gsm8k")]["correct"] == ev2[(0, "gsm8k")]["correct"]
    # the four least-moved layers are 0, 1, 2 and 8, all under 1e-3
    assert sorted(p1["ranked"][-4:]) == [0, 1, 2, 8]
    assert (
        max(p1["rel"][ly] for ly in (0, 1, 2, 8))
        < 1e-3
        <= min(p1["rel"][ly] for ly in range(24) if ly not in (0, 1, 2, 8))
    )
    # MLP almost even; attention less and uneven
    assert max(p1["mlp"]) / min(p1["mlp"]) < 1.25
    assert max(p1["attn"]) < min(p1["mlp"]) and max(p1["attn"]) / min(p1["attn"]) > 5
    # nearly the same accuracy, without the boxed switch
    a, b = ev[(100, "gsm8k")], ev2[(100, "gsm8k")]
    assert abs(a["accuracy"] - b["accuracy"]) < 0.005
    assert a["boxed_rate"] < 0.5 < 0.95 < b["boxed_rate"]
    # half the gain is cheap: the best window clears chance by under 0.1
    rr = p3["random_recoveries"]
    assert 0 < p3["best_window_recovery"] - max(rr) < 0.1
    # middle, not late
    _, _, rec = _recovery()
    w1 = [rec(r) for r in _windows(1)]
    assert min(w1[3:12]) > max(w1[16:23])
    assert all(
        max(rec(r) for r in _windows(w) if r["layers"][0] >= 12) < s.HALF
        for w in (1, 2, 3)
    )
    # the trained probe stays high; the base curve peaks at 15 and falls
    layers = p2["layers"]
    assert p2["best_layer"]["base"] == 15
    assert layers[24]["base"] < layers[15]["base"] - 0.07
    assert all(layers[i]["diff_ci95"][0] > 0 for i in (22, 23, 24))
    assert max(layers[i]["diff"] for i in range(22)) < min(
        layers[i]["diff"] for i in (22, 23, 24)
    )
    # time: under the 2.9 h expected; parts 2 and 3 under their estimates
    k = _kernel()
    assert (k[-1]["time"] - k[0]["time"]) / 3600 < 2.9
    assert _json(OUT / "probe.result.json")["part_minutes"] < 10
    assert _json(OUT / "patch.result.json")["part_minutes"] < 40
    assert len(_patch()) == 80


def _readme_row() -> str:
    for line in (ROOT / "README.md").read_text().splitlines():
        if line.startswith("| What RL changed inside the model"):
            return line
    raise AssertionError("README row missing")


def test_the_readme_row():
    row, sm = _readme_row(), _summary()
    p2, p3 = sm["part2"], sm["part3"]
    rr = p3["random_recoveries"]
    assert (
        f"is {p2['l90']['base']} before and {p2['l90']['trained']} after; the"
        " interval includes no shift)" in row
    )
    lo, hi = p2["shift_ci95"]
    assert lo <= 0 <= hi and p2["reading"] == "no shift"
    assert (
        f"trained weights of just {p3['width']} adjacent layers starting in the first half,"
        " not a late window" in row
    )
    ev, ev2 = _evals(OUT), _evals(S2 / "seed0")
    assert ev[(100, "gsm8k")]["boxed_rate"] < 0.5 < ev2[(100, "gsm8k")]["boxed_rate"]
    assert (
        "**Mixed, against the prediction, on a retrain that, unlike the run"
        " above, did not learn the boxed answer format (post hoc):**" in row
    )
    assert p3["best_window_start"] < 12
    # the random sets are the comparison and round in their favour (up);
    # the best window's recovery is the finding and rounds down
    # (tests/readme_numbers.json)
    # a stated range rounds outward, so it contains every random set
    rng = (
        f"{directed(min(rr), '{:.3f}', 'down')} to {directed(max(rr), '{:.3f}', 'up')}"
    )
    best = directed(p3["best_window_recovery"], "{:.3f}", "down")
    assert (
        f"| {len(rr)} random sets of {p3['width']} trained layers:"
        f" {rng} of the gain, against"
        f" {best} for the best window |" in row
    )
    assert row.endswith("| [rl_s4_t4.md](docs/rl_s4_t4.md) |")
