"""Score RL session 2 (docs/rl_s2_t4.md, "The prediction"): three GRPO runs
of 100 steps at lr 3e-6 on nanoserve, one Kaggle session per seed, each
evaluated greedy on GSM8K test and MATH-500 at steps 0, 25, 50, 75, 100.

    python -m bench.rl_s2_summary <seed0 out> <seed1 out> <seed2 out> --out summary.json

Each directory is one session's OUT (setup.result.json, tests.result.json,
train.result.json, train/steps.jsonl, train/evals.jsonl). Frozen with the
prediction: the bands below are the prediction's, and a change after the
push goes in a dated addendum.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

SEEDS = (0, 1, 2)
STEPS = 100
EVAL_AT = (0, 25, 50, 75, 100)
SETS = ("gsm8k", "math500")
GSM8K_BAND = (0.45, 0.60)  # item 1: mean over seeds at step 100
MATH_BAND = (0.14, 0.30)  # item 3: mean over seeds at step 100
GAP_ABS_BAND = (0.001, 0.05)  # item 4: median per-step mean |d|, nats
GAP_K3_MAX = 0.005  # item 4: median per-step k3 KL
GAP_CLIP_MAX = 0.02  # item 4: median per-step share outside a 0.2 clip
COLLAPSE_LEN = 30  # item 5: session 1's collapse rule, over steps 90-99
TAIL = range(90, 100)
# context, not scored: SimpleRL-Zoo (arXiv 2503.18892v3, Table 1), Qwen2.5-0.5B
SIMPLERL_ZOO = {"gsm8k": (0.367, 0.495), "math500": (0.158, 0.344)}


def _within(x, band) -> bool:
    return x is not None and band[0] <= x <= band[1]


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _json(path: Path) -> dict | None:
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
        "steps": _jsonl(p / "train/steps.jsonl"),
        "evals": _jsonl(p / "train/evals.jsonl"),
    }


def _acc(evals: list[dict], step: int, name: str) -> dict | None:
    for e in evals:
        if e["step"] == step and e["set"] == name:
            return e
    return None


def _best5(rewards: list[float]) -> float:
    return max(
        (sum(rewards[i : i + 5]) / 5 for i in range(len(rewards) - 4)), default=0.0
    )


def seed_report(run: dict) -> dict:
    steps, evals = run["steps"], run["evals"]
    setup, tests, train = run["setup"] or {}, run["tests"] or {}, run["train"] or {}
    acc = {
        name: {str(s): (_acc(evals, s, name) or {}).get("accuracy") for s in EVAL_AT}
        for name in SETS
    }
    e0 = _acc(evals, 0, "gsm8k")
    tail = [s for s in steps if s["step"] in TAIL]
    rewards = [s["reward_mean"] for s in steps]
    tail_len = (
        sum(s["completion_len_mean"] for s in tail) / len(tail)
        if len(tail) == len(TAIL)
        else None
    )
    tail_reward = (
        sum(s["reward_mean"] for s in tail) / len(tail)
        if len(tail) == len(TAIL)
        else None
    )
    collapsed = (
        tail_len is None
        or tail_len < COLLAPSE_LEN
        or tail_reward < 0.5 * _best5(rewards)
    )
    complete = (
        re.fullmatch(r"[0-9a-f]{40}", setup.get("sha") or "") is not None
        and setup.get("sha") == setup.get("sha_pinned")
        and setup.get("dirty") == ""
        and bool(tests.get("ok"))
        and train.get("rc") == 0
        and len(steps) == STEPS
        and all(acc[n][str(s)] is not None for n in SETS for s in EVAL_AT)
    )
    return {
        "seed": train.get("seed", setup.get("seed")),
        "accuracy": acc,
        "gsm8k_step0_ci95": e0["ci95"] if e0 else None,
        "improved": (
            e0 is not None
            and acc["gsm8k"]["100"] is not None
            and acc["gsm8k"]["100"] > e0["ci95"][1]
        ),
        "steps": len(steps),
        "step_s_mean": (
            sum(s["step_s"] for s in steps) / len(steps) if steps else None
        ),
        "tail_len": tail_len,
        "tail_reward": tail_reward,
        "best5_reward": _best5(rewards),
        "collapsed": collapsed,
        "complete": complete,
        "gaps": [
            s["extra"]["sampler_gap"] for s in steps if s["extra"].get("sampler_gap")
        ],
    }


def score(runs: list[dict]) -> dict:
    reps = [seed_report(r) for r in runs]
    seeds = sorted(str(r["seed"]) for r in reps)
    final = [r["accuracy"]["gsm8k"]["100"] for r in reps]
    final_m = [r["accuracy"]["math500"]["100"] for r in reps]
    # every seed exactly once: three runs of one seed are not three seeds
    seeds_ok = seeds == [str(x) for x in SEEDS]
    have_all = seeds_ok and all(x is not None for x in final)
    # one commit for the three sessions, the pinned one
    shas = {(r.get("setup") or {}).get("sha") for r in runs}
    gsm_mean = sum(final) / len(final) if have_all else None
    math_mean = (
        sum(final_m) / len(final_m)
        if have_all and all(x is not None for x in final_m)
        else None
    )
    gaps = [g for r in reps for g in r["gaps"]]

    def med(k):
        return statistics.median(g[k] for g in gaps) if gaps else None

    gap = {
        "steps": len(gaps),
        "abs_mean_median": med("abs_mean"),
        "kl_k3_median": med("kl_k3"),
        "outside_clip_frac_median": med("outside_clip_frac"),
        "max_abs_max": max((g["max_abs"] for g in gaps), default=None),
        "ratio_max_max": max((g["ratio_max"] for g in gaps), default=None),
    }
    items = {
        "1": _within(gsm_mean, GSM8K_BAND),
        "2": have_all and all(r["improved"] for r in reps),
        "3": _within(math_mean, MATH_BAND),
        "4": bool(gaps)
        and _within(gap["abs_mean_median"], GAP_ABS_BAND)
        and gap["kl_k3_median"] <= GAP_K3_MAX
        and gap["outside_clip_frac_median"] <= GAP_CLIP_MAX,
        "5": seeds_ok and not any(r["collapsed"] for r in reps),
        "6": seeds_ok and len(shas) == 1 and all(r["complete"] for r in reps),
    }
    if not have_all:
        verdict = "not measured"
    elif not items["2"]:
        verdict = "no reliable improvement"
    elif items["1"]:
        verdict = "zero-RL improves GSM8K in our loop"
    else:
        verdict = "zero-RL improves GSM8K, outside the predicted band"
    return {
        "verdict": verdict,
        "items": items,
        "items_held": sum(items.values()),
        "gsm8k_step100_mean": gsm_mean,
        "math500_step100_mean": math_mean,
        "gsm8k_step100_spread": (max(final) - min(final)) if have_all else None,
        "gap": gap,
        "seeds": [{k: v for k, v in r.items() if k != "gaps"} for r in reps],
        "context_simplerl_zoo": SIMPLERL_ZOO,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    s = score([load_dir(d) for d in a.dirs])
    text = json.dumps(s, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
