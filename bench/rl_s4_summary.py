"""Score RL session 4 (docs/rl_s4_t4.md, "The prediction"): seed 0 retrained
as in session 2 with its step-100 policy saved, then DECISIONS.md D-P-2's
question in three parts: which layers moved, whether "the greedy answer is
correct" is decodable earlier, and which layers decide the newly solved
problems.

    python -m bench.rl_s4_summary <session out> --out summary.json

The directory is the session's OUT: setup, tests, train, weights, probe and
patch .result.json; train/evals.jsonl and steps.jsonl; interp/weights.json,
probe.jsonl, patch.jsonl, patch_set.json, patch_done.json. Every AUC,
interval, share and recovery is computed here from those raw files. Frozen
with the prediction: the bands below are the prediction's, and a change
after the push goes in a dated addendum.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

N_LAYERS = 24  # Qwen2.5-0.5B's decoder layers
PROBE_LAYERS = N_LAYERS + 1  # the embedding output, then each layer's output
GSM8K_N = 1319
STEPS = 100
SHUFFLES = 3
PROBE_RECORDS = 2 * (1 + SHUFFLES) * PROBE_LAYERS
WIDTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24)
RANDOM_SETS = 8
HALF = 0.5
BOOT, BOOT_SEED = 2000, 0

STEP100_BAND = (0.49, 0.57)  # item 2: the retrain's step-100 GSM8K accuracy
SHARE_BAND = (0.26, 0.36)  # item 3: top-quarter share of the layers' change
L_FRACTION = 0.9  # part 2: L90 = first layer at 90% of the peak AUC - 0.5
SHIFT_MIN = 2  # part 2: an earlier/later shift is at least two layers
TRAINED_ANCHOR_MIN = 0.95  # item 6: the trained model, patched in whole
BASE_ANCHOR_MAX = 0.05  # item 6: the base model, nothing patched
ALL_LAYERS_MIN = 0.85  # item 7: every decoder layer, base embedding and norm
WIDTH_BAND = (4, 12)  # item 8: the narrowest window width reaching half
SECOND_HALF = N_LAYERS // 2  # item 9: the best such window starts here or later


def _within(x, band) -> bool:
    return x is not None and band[0] <= x <= band[1]


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def load_dir(path: str) -> dict:
    p = Path(path)
    return {
        "setup": _json(p / "setup.result.json"),
        "tests": _json(p / "tests.result.json"),
        "train": _json(p / "train.result.json"),
        "dry_part": _json(p / "dry.result.json"),
        "weights_part": _json(p / "weights.result.json"),
        "probe_part": _json(p / "probe.result.json"),
        "patch_part": _json(p / "patch.result.json"),
        "steps": _jsonl(p / "train/steps.jsonl"),
        "evals": _jsonl(p / "train/evals.jsonl"),
        "weights": _json(p / "interp/weights.json"),
        "probe": _jsonl(p / "interp/probe.jsonl"),
        "patch": _jsonl(p / "interp/patch.jsonl"),
        "patch_set": _json(p / "interp/patch_set.json"),
        "patch_done": _json(p / "interp/patch_done.json"),
    }


# ---------------------------------------------------------------- AUC


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks from 1, ties sharing their mean rank."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    starts = np.r_[0, np.flatnonzero(xs[1:] != xs[:-1]) + 1]
    ends = np.r_[starts[1:], len(xs)]
    r = np.empty(len(x))
    r[order] = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    return r


def auc(scores, labels) -> float:
    """The Mann-Whitney AUC, ties counted half; nan with one class."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = _ranks(s)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def l90(curve) -> int | None:
    """The first layer whose AUC - 0.5 reaches L_FRACTION of the peak's;
    None when no layer is above 0.5."""
    c = [v - 0.5 for v in curve]
    peak = max((v for v in c if v == v), default=None)
    if peak is None or peak <= 0:
        return None
    return next(i for i, v in enumerate(c) if v == v and v >= L_FRACTION * peak)


def _pct(xs, q: float):
    xs = sorted(x for x in xs if x is not None and x == x)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def shift_reading(shift, lo, hi) -> str:
    """Part 2's reading of L90's shift and its bootstrap interval."""
    if shift is None or lo is None:
        return "not measured"
    if shift <= -SHIFT_MIN and hi < 0:
        return "earlier"
    if shift >= SHIFT_MIN and lo > 0:
        return "later"
    return "no shift"


def control_best(control) -> float:
    """The controls' figure for item 4: each shuffle's best AUC over every
    position, the largest of the shuffles. The real curve is read at its
    best position, so the controls get the same pick (addendum, 12-28)."""
    return max(max(row[k] for row in control) for k in range(len(control[0])))


def beats_control(lo, best_control) -> bool:
    """Item 4 for one model: the interval's lower end strictly above the
    controls' best."""
    return bool(lo is not None and lo > best_control)


def best_position(curve) -> int:
    """The position with the highest AUC; a tie goes to the earliest."""
    return max(range(len(curve)), key=lambda i: (curve[i], -i))


def newly_solved(correct0, correct100) -> list[int]:
    return [i for i, (x, z) in enumerate(zip(correct0, correct100)) if z and not x]


# ---------------------------------------------------------------- parts


def part1(weights: dict | None) -> dict:
    if not weights or len(weights.get("layers", [])) != N_LAYERS:
        return {"share": None}
    rel = [r["attn_mlp"] for r in weights["layers"]]
    k = N_LAYERS // 4
    share = sum(sorted(rel, reverse=True)[:k]) / sum(rel)
    ranked = sorted(range(N_LAYERS), key=lambda i: -rel[i])
    return {
        "share": share,
        "ranked": ranked,
        "top_quarter": sorted(ranked[:k]),
        "rel": rel,
        "attn": [r["attn"] for r in weights["layers"]],
        "mlp": [r["mlp"] for r in weights["layers"]],
        "other": {k2: v["rel"] for k2, v in weights.get("other", {}).items()},
    }


def part2(probe: list[dict], evals_correct: dict) -> dict:
    """Per-layer AUCs, the paired bootstrap of the trained - base
    difference and of L90's shift, and the shuffled controls."""
    recs = {(r["model"], r["labels"], r["layer"]): r for r in probe}
    want = [
        (m, lab, layer)
        for m in ("base", "trained")
        for lab in ["real"] + [f"shuffle{k}" for k in range(SHUFFLES)]
        for layer in range(PROBE_LAYERS)
    ]
    if any(k not in recs for k in want):
        return {"reading": "not measured", "complete": False}
    for m, step in (("base", 0), ("trained", 100)):
        if recs[(m, "real", 0)]["y"] != evals_correct.get(step):
            return {"reading": "not measured", "complete": False, "labels": "mismatch"}
    y = {
        m: np.asarray(recs[(m, "real", 0)]["y"], dtype=bool)
        for m in ("base", "trained")
    }
    sc = {
        m: np.asarray([recs[(m, "real", ly)]["scores"] for ly in range(PROBE_LAYERS)])
        for m in ("base", "trained")
    }
    n = len(y["base"])
    real = {m: [auc(sc[m][ly], y[m]) for ly in range(PROBE_LAYERS)] for m in sc}
    control = {
        m: [
            [
                auc(
                    recs[(m, f"shuffle{k}", ly)]["scores"],
                    recs[(m, f"shuffle{k}", ly)]["y"],
                )
                for k in range(SHUFFLES)
            ]
            for ly in range(PROBE_LAYERS)
        ]
        for m in sc
    }
    rng = np.random.default_rng(BOOT_SEED)
    boot = {m: np.empty((BOOT, PROBE_LAYERS)) for m in sc}
    for b in range(BOOT):
        idx = rng.integers(0, n, n)
        for m in sc:
            yy = y[m][idx]
            for ly in range(PROBE_LAYERS):
                boot[m][b, ly] = auc(sc[m][ly][idx], yy)
    diff = boot["trained"] - boot["base"]
    per_layer = []
    for ly in range(PROBE_LAYERS):
        d = diff[:, ly]
        per_layer.append(
            {
                "layer": ly,
                "base": real["base"][ly],
                "trained": real["trained"][ly],
                "diff": real["trained"][ly] - real["base"][ly],
                "diff_ci95": [_pct(d, 0.025), _pct(d, 0.975)],
                "base_ci95": [
                    _pct(boot["base"][:, ly], 0.025),
                    _pct(boot["base"][:, ly], 0.975),
                ],
                "trained_ci95": [
                    _pct(boot["trained"][:, ly], 0.025),
                    _pct(boot["trained"][:, ly], 0.975),
                ],
                "control_base": control["base"][ly],
                "control_trained": control["trained"][ly],
            }
        )
    beats = {}
    best = {}
    for m in sc:
        ly = best_position(real[m])
        best[m] = ly
        beats[m] = beats_control(_pct(boot[m][:, ly], 0.025), control_best(control[m]))
    lb, lt = l90(real["base"]), l90(real["trained"])
    shifts = []
    for b in range(BOOT):
        xb, xt = l90(boot["base"][b]), l90(boot["trained"][b])
        shifts.append(None if xb is None or xt is None else xt - xb)
    shift = None if lb is None or lt is None else lt - lb
    lo, hi = _pct(shifts, 0.025), _pct(shifts, 0.975)
    reading = shift_reading(shift, lo, hi)
    return {
        "complete": True,
        "n": n,
        "reading": reading,
        "l90": {"base": lb, "trained": lt},
        "shift": shift,
        "shift_ci95": [lo, hi],
        "shift_dropped": sum(x is None for x in shifts),  # a resample with no L90
        "best_layer": best,
        "beats_control": beats,
        "mean_diff": float(np.nanmean([p["diff"] for p in per_layer])),
        "layers": per_layer,
    }


def part3(
    patch: list[dict], patch_set: dict | None, done: dict | None, evals_correct: dict
) -> dict:
    anchors = {
        r["kind"]: r for r in patch if r["kind"] in ("base", "trained", "all_layers")
    }
    if set(anchors) != {"base", "trained", "all_layers"} or not patch_set:
        return {"reading": "not measured", "complete": False}
    n = patch_set["n"]
    want = None
    if evals_correct.get(0) is not None and evals_correct.get(100) is not None:
        want = newly_solved(evals_correct[0], evals_correct[100])
    if want is None or patch_set.get("indices") != want or n != len(want):
        return {"reading": "not measured", "complete": False, "set": "mismatch"}
    if n == 0 or any(len(r["correct"]) != n for r in patch):
        return {"reading": "not measured", "complete": False}
    b, t = anchors["base"]["solved"], anchors["trained"]["solved"]

    def rec(r):
        return (r["solved"] - b) / (t - b) if t > b else float("nan")

    windows: dict[int, list[dict]] = {}
    for r in patch:
        if r["kind"] == "window":
            windows.setdefault(len(r["layers"]), []).append(r)
    found, best_win = None, None
    for w in WIDTHS:
        if w not in windows:
            break
        top = max(windows[w], key=lambda r: (rec(r), -r["layers"][0]))
        if rec(top) >= HALF:
            found, best_win = w, top
            break
    stopped = (done or {}).get("stopped")
    randoms = [r for r in patch if r["kind"] == "random"]
    out = {
        "complete": True,
        "n": n,
        "base_share": b / n,
        "trained_share": t / n,
        "all_layers_recovery": rec(anchors["all_layers"]),
        "stopped": stopped,
        "width": found,
        "best_window": best_win["layers"] if best_win else None,
        "best_window_start": best_win["layers"][0] if best_win else None,
        "best_window_recovery": rec(best_win) if best_win else None,
        "random_recoveries": [rec(r) for r in randoms],
        "per_width_best": {w: max(rec(r) for r in windows[w]) for w in sorted(windows)},
        "windows_evaluated": sum(len(v) for v in windows.values()),
    }
    if found is None:
        out["reading"] = (
            "no width reached half"
            if stopped == "no width reached half"
            else "not measured"
        )
        out["beats_random"] = False
    else:
        rr = out["random_recoveries"]
        out["beats_random"] = len(rr) == RANDOM_SETS and rec(best_win) > max(rr)
        out["reading"] = (
            "second half" if best_win["layers"][0] >= SECOND_HALF else "first half"
        )
    return out


# ---------------------------------------------------------------- items


def _ran(run: dict) -> tuple[bool, dict]:
    st, te, tr = run.get("setup") or {}, run.get("tests") or {}, run.get("train") or {}
    evals = {e["step"]: e for e in run.get("evals", []) if e.get("set") == "gsm8k"}
    parts = {k: run.get(f"{k}_part") or {} for k in ("weights", "probe", "patch")}
    sha = st.get("sha") or ""
    checks = {
        "pinned commit": bool(re.fullmatch(r"[0-9a-f]{40}", sha))
        and sha == st.get("sha_pinned"),
        "clean tree": st.get("dirty") == "",
        "two T4s": st.get("gpu") == "Tesla T4" and str(st.get("gpus")) == "2",
        "tests": bool(te.get("ok")),
        "dry part rc 0": (run.get("dry_part") or {}).get("rc") == 0,
        "train rc 0": tr.get("rc") == 0,
        "100 steps": len(run.get("steps", [])) == STEPS,
        "evals at 0 and 100": set(evals) >= {0, 100}
        and all(evals[s]["n"] == GSM8K_N for s in (0, 100)),
        "checkpoint saved": (tr.get("ckpt_bytes") or 0) > 0,
        "weights rc 0": parts["weights"].get("rc") == 0,
        "probe rc 0": parts["probe"].get("rc") == 0,
        "patch rc 0": parts["patch"].get("rc") == 0,
        "probe complete": len(run.get("probe", [])) == PROBE_RECORDS,
        "patch finished": (run.get("patch_done") or {}).get("stopped")
        in ("done", "no width reached half"),
    }
    return all(checks.values()), checks


def score(run: dict) -> dict:
    ok, checks = _ran(run)
    evals = {e["step"]: e for e in run.get("evals", []) if e.get("set") == "gsm8k"}
    correct = {s: evals[s].get("correct") for s in evals}
    acc100 = evals[100]["accuracy"] if 100 in evals else None
    p1 = part1(run.get("weights"))
    p2 = part2(run.get("probe", []), correct)
    p3 = part3(
        run.get("patch", []), run.get("patch_set"), run.get("patch_done"), correct
    )
    items = {
        "1": ok,
        "2": _within(acc100, STEP100_BAND),
        "3": _within(p1["share"], SHARE_BAND),
        "4": bool(p2.get("complete")) and all(p2["beats_control"].values()),
        "5": p2["reading"] == "no shift",
        "6": bool(p3.get("complete"))
        and p3["trained_share"] >= TRAINED_ANCHOR_MIN
        and p3["base_share"] <= BASE_ANCHOR_MAX,
        "7": bool(p3.get("complete")) and p3["all_layers_recovery"] >= ALL_LAYERS_MIN,
        "8": _within(p3.get("width"), WIDTH_BAND),
        "9": p3.get("reading") == "second half",
        "10": bool(p3.get("beats_random")),
    }
    if not ok or p2["reading"] == "not measured":
        verdict = "not measured"
    elif p2["reading"] == "earlier":
        verdict = "knows the answer earlier"
    elif p2["reading"] == "later":
        verdict = "mixed"
    elif p3["reading"] == "not measured":
        verdict = "not measured"
    elif p2["reading"] == "no shift" and p3["reading"] == "second half":
        verdict = "writes the answer out better"
    else:
        verdict = "mixed"
    return {
        "verdict": verdict,
        "items": items,
        "items_held": sum(items.values()),
        "ran": checks,
        "gsm8k": {
            "step0": evals[0]["accuracy"] if 0 in evals else None,
            "step100": acc100,
            "step100_ci95": evals[100].get("ci95") if 100 in evals else None,
        },
        "part1": p1,
        "part2": p2,
        "part3": p3,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    s = score(load_dir(a.dir))
    text = json.dumps(s, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
