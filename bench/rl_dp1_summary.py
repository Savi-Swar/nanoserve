"""Score D-P-1 (docs/rl_dp1_t4.md, "The prediction"): the SimpleRL-Zoo
replication, three GRPO runs of 100 steps at lr 3e-6 on nanoserve, trained on
MATH levels 1 to 4 under SimpleRL-Zoo's simpler prompt, one Kaggle session per
seed. Each is evaluated on GSM8K test and MATH-500 greedy at steps 0 and 100,
and sampled (temperature 1.0, top-p 0.95, one sample per problem) at step 100.

    python -m bench.rl_dp1_summary <seed0 out> <seed1 out> <seed2 out> --out summary.json

Each directory is one session's OUT (setup.result.json, tests.result.json,
train.result.json, train/config.json, train/steps.jsonl, train/evals.jsonl).
Frozen with the prediction: the bands below are the prediction's, and a change
after the push goes in a dated addendum.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

SEEDS = (0, 1, 2)
STEPS = 100
SETS = ("gsm8k", "math500")
# the evaluations every seed must have: (step, set name)
EVALS = (
    *((0, n) for n in SETS),
    *((100, n) for n in SETS),
    *((100, f"{n}_sampled") for n in SETS),
)
# items 1 to 4: the three-seed mean at step 100
BANDS = {
    "gsm8k": (0.40, 0.54),
    "math500": (0.22, 0.33),
    "gsm8k_sampled": (0.33, 0.50),
    "math500_sampled": (0.18, 0.31),
}
# item 6: the base model, the three-seed mean at step 0 (greedy)
BASE_BANDS = {"gsm8k": (0.30, 0.42), "math500": (0.09, 0.19)}
# SimpleRL-Zoo (arXiv 2503.18892v3, Table 1), Qwen2.5-0.5B: before (greedy)
# and after zero-RL training (temperature 1.0, top-p 0.95)
PAPER = {"gsm8k": (0.367, 0.495), "math500": (0.158, 0.344)}
# each set's full size: every evaluation scores all of it
N = {"gsm8k": 1319, "math500": 500}
# (temperature, top-p) each evaluation must record
GREEDY = (0.0, 1.0)
SAMPLED = (1.0, 0.95)
COLLAPSE_LEN = 30  # item 7: session 1's collapse rule, over steps 90-99
TAIL = range(90, 100)
# the run's settings the prediction is about (train/config.json "args")
CONFIG = {
    "train_set": "math_l14",
    "prompt": "simple",
    "reward": "exact",
    "backend": "nanoserve",
    "steps": STEPS,
    "lr": 3e-06,
    "prompts": 64,
    "group": 8,
    "max_tokens": 512,
    "eval_tokens": 512,
    "eval_limit": 0,
    "layers": 0,
    "sample_temperature": 1.0,
    "sample_top_p": 0.95,
}
VERDICTS = {
    "replicated": "replicated SimpleRL-Zoo's Qwen2.5-0.5B row",
    "short": "short of SimpleRL-Zoo's Qwen2.5-0.5B row",
    "not_measured": "not measured",
}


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
        "config": _json(p / "train/config.json"),
        "steps": _jsonl(p / "train/steps.jsonl"),
        "evals": _jsonl(p / "train/evals.jsonl"),
    }


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0, level=0.95):
    """Percentile interval for the mean, resampling problems (rl.evaluate's
    bootstrap_ci, restated so the scorer stands alone)."""
    rng = random.Random(seed)
    k = len(values)
    stats = sorted(
        sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n)
    )
    return stats[int((1 - level) / 2 * n)], stats[int((1 + level) / 2 * n) - 1]


def _eval(evals: list[dict], step: int, name: str) -> dict | None:
    for e in evals:
        if e["step"] == step and e["set"] == name:
            return e
    return None


def _full(e: dict | None, name: str) -> bool:
    """The evaluation scored the whole set, at the settings its name says."""
    if e is None:
        return False
    base = name.removesuffix("_sampled")
    want = SAMPLED if name.endswith("_sampled") else GREEDY
    return (
        e.get("n") == N[base] == len(e.get("correct") or [])
        and (e.get("temperature"), e.get("top_p")) == want
    )


def _best5(rewards: list[float]) -> float:
    return max(
        (sum(rewards[i : i + 5]) / 5 for i in range(len(rewards) - 4)), default=0.0
    )


def seed_report(run: dict) -> dict:
    steps, evals = run["steps"], run["evals"]
    setup, tests, train = run["setup"] or {}, run["tests"] or {}, run["train"] or {}
    args = (run["config"] or {}).get("args") or {}
    acc = {
        f"{step}/{name}": (_eval(evals, step, name) or {}).get("accuracy")
        for step, name in EVALS
    }
    m0 = _eval(evals, 0, "math500")
    tail = [s for s in steps if s["step"] in TAIL]
    rewards = [s["reward_mean"] for s in steps]
    full_tail = len(tail) == len(TAIL)
    tail_len = (
        sum(s["completion_len_mean"] for s in tail) / len(tail) if full_tail else None
    )
    tail_reward = sum(s["reward_mean"] for s in tail) / len(tail) if full_tail else None
    collapsed = (
        tail_len is None
        or tail_len < COLLAPSE_LEN
        or tail_reward < 0.5 * _best5(rewards)
    )
    config_ok = all(args.get(k) == v for k, v in CONFIG.items())
    complete = (
        re.fullmatch(r"[0-9a-f]{40}", setup.get("sha") or "") is not None
        and setup.get("sha") == setup.get("sha_pinned")
        and setup.get("dirty") == ""
        and bool(tests.get("ok"))
        and train.get("rc") == 0
        and config_ok
        and len(steps) == STEPS
        and all(v is not None for v in acc.values())
        and all(_full(_eval(evals, step, name), name) for step, name in EVALS)
    )
    return {
        "seed": train.get("seed", setup.get("seed")),
        "accuracy": acc,
        "math500_step0_ci95": m0["ci95"] if m0 else None,
        "improved": (
            m0 is not None
            and acc["100/math500"] is not None
            and acc["100/math500"] > m0["ci95"][1]
        ),
        "config_ok": config_ok,
        "steps": len(steps),
        "step_s_mean": sum(s["step_s"] for s in steps) / len(steps) if steps else None,
        "tail_len": tail_len,
        "tail_reward": tail_reward,
        "best5_reward": _best5(rewards),
        "collapsed": collapsed,
        "complete": complete,
    }


def pooled(runs: list[dict], step: int, name: str) -> dict | None:
    """The three-seed mean and its 95% interval: per problem, the mean of the
    three seeds' 0/1 scores, resampled over problems."""
    rows = [(_eval(r["evals"], step, name) or {}).get("correct") for r in runs]
    full = N[name.removesuffix("_sampled")]
    if any(x is None or len(x) != full for x in rows):
        return None
    per = [sum(c) / len(c) for c in zip(*rows)]
    lo, hi = bootstrap_ci(per)
    return {"mean": sum(per) / len(per), "ci95": [lo, hi], "n": len(per)}


def score(runs: list[dict]) -> dict:
    reps = [seed_report(r) for r in runs]
    seeds_ok = sorted(str(r["seed"]) for r in reps) == [str(x) for x in SEEDS]
    shas = {(r.get("setup") or {}).get("sha") for r in runs}
    means = {
        f"{step}/{name}": (pooled(runs, step, name) if seeds_ok else None)
        for step, name in EVALS
    }

    def m(key):
        return (means[key] or {}).get("mean")

    def paper_base_inside(name):
        e = means[f"0/{name}"]
        return e is not None and e["ci95"][0] <= PAPER[name][0] <= e["ci95"][1]

    items = {
        "1": _within(m("100/gsm8k"), BANDS["gsm8k"]),
        "2": _within(m("100/math500"), BANDS["math500"]),
        "3": _within(m("100/gsm8k_sampled"), BANDS["gsm8k_sampled"]),
        "4": _within(m("100/math500_sampled"), BANDS["math500_sampled"]),
        "5": seeds_ok and all(r["improved"] for r in reps),
        "6": all(_within(m(f"0/{n}"), BASE_BANDS[n]) for n in SETS),
        "7": seeds_ok and not any(r["collapsed"] for r in reps),
        "8": seeds_ok and len(shas) == 1 and all(r["complete"] for r in reps),
    }
    sampled = {n: m(f"100/{n}_sampled") for n in SETS}
    if not items["8"] or any(v is None for v in sampled.values()):
        verdict = VERDICTS["not_measured"]
    elif all(sampled[n] >= PAPER[n][1] for n in SETS):
        verdict = VERDICTS["replicated"]
    else:
        verdict = VERDICTS["short"]
    gap = {
        n: (PAPER[n][1] - sampled[n]) if sampled[n] is not None else None for n in SETS
    }
    return {
        "verdict": verdict,
        "items": items,
        "items_held": sum(items.values()),
        "means": means,
        "gap_to_paper": gap,
        # reported, not scored: the paper's baseline inside our step-0 interval
        "paper_base_inside_ci": {n: paper_base_inside(n) for n in SETS},
        "seeds": reps,
        "paper": PAPER,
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
