"""Scorer for RL session 1 (docs/rl_s1_t4.md, "The prediction"; frozen
with it). Reads the session's download directory:

    out/base/evals.jsonl      the base model's held-out evaluations
    out/bench/bench.jsonl     one record per arm per round
    out/inloop/steps.jsonl    one record per GRPO step
    out/calib_<lr>/steps.jsonl
    out/<part>.result.json    each part's rc and the tests' outcome

    python -m bench.rl_s1_summary <dir> [--out summary.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

BASE_GSM8K_BAND = (0.30, 0.42)
BASE_MATH_BAND = (0.05, 0.22)
ROUNDS = 6
ORDER = ("nanoserve", "hf", "hf", "nanoserve")
SPEED_MIN = 1.5
SPEED_BAND = (1.5, 6.0)
LEN_BAND = (0.90, 1.10)
ACC_GAP_MAX = 0.05
INLOOP_STEPS = 24
BLOCK = 3
STEP_BAND = (1.2, 3.0)
ROLLOUT_MIN = 1.5
SYNC_MAX_S = 2.0
SYNC_SHARE_MAX = 0.05
CALIB_LRS = ("1e-6", "3e-6", "1e-5")
CALIB_WINDOW = range(20, 30)
COLLAPSE_LEN = 30
CALIB_TIE = 0.01
CALIB_FALLBACK = "1e-6"


def _within(x, band) -> bool:
    return x is not None and band[0] <= x <= band[1]


def base_items(evals: list[dict]) -> dict:
    by = {e["set"]: e for e in evals if e.get("step") == 0}
    g, m = by.get("gsm8k"), by.get("math500")
    return {
        "gsm8k": g
        and {k: g[k] for k in ("accuracy", "ci95", "n", "mean_len", "boxed_rate")},
        "math500": m
        and {k: m[k] for k in ("accuracy", "ci95", "n", "mean_len", "boxed_rate")},
        "item1": bool(g) and g["n"] == 1319 and _within(g["accuracy"], BASE_GSM8K_BAND),
        "item2": bool(m) and m["n"] == 500 and _within(m["accuracy"], BASE_MATH_BAND),
    }


def bench_items(recs: list[dict]) -> dict:
    rounds = {}
    for r in recs:
        rounds.setdefault(r["round"], {})[r["pos"]] = r
    complete = [
        rounds[k]
        for k in sorted(rounds)
        if set(rounds[k]) == {0, 1, 2, 3}
        and all(rounds[k][p]["arm"] == ORDER[p] for p in range(4))
    ]
    if not complete:
        return {"rounds": 0, "item3": False, "item4": False}
    tps = lambda r: r["tok_per_s"]  # noqa: E731
    ratio = [(tps(r[0]) + tps(r[3])) / (tps(r[1]) + tps(r[2])) for r in complete]
    order1 = [tps(r[0]) / tps(r[1]) for r in complete]
    order2 = [tps(r[3]) / tps(r[2]) for r in complete]
    ns = [tps(r[p]) for r in complete for p in (0, 3)]
    hf = [tps(r[p]) for r in complete for p in (1, 2)]
    med = statistics.median(ratio)
    # addendum 2026-12-24 (1): the band [1.5, 6.0] gates; above 6.0 the item
    # fails and the verdict is "out of band"
    item3 = (
        len(complete) == ROUNDS
        and med >= SPEED_MIN
        and med <= SPEED_BAND[1]
        and min(ns) > max(hf)
        and statistics.median(order1) >= SPEED_MIN
        and statistics.median(order2) >= SPEED_MIN
    )
    rows = lambda arm: [r[p] for r in complete for p in range(4) if r[p]["arm"] == arm]  # noqa: E731
    per_row = {
        a: sum(x["completion_tokens"] for x in rows(a))
        / sum(x["rows"] for x in rows(a))
        for a in ("nanoserve", "hf")
    }
    acc = {
        a: sum(x["accuracy"] * x["rows"] for x in rows(a))
        / sum(x["rows"] for x in rows(a))
        for a in ("nanoserve", "hf")
    }
    len_ratio = per_row["hf"] / per_row["nanoserve"]
    # reported, not scored (addendum note, 2026-12-24): each arm's highest
    # per-batch peak of reserved GPU memory on the rollout device
    peak = {
        a: max((x.get("mem") or {}).get("max_reserved_gb", 0.0) for x in rows(a))
        for a in ("nanoserve", "hf")
    }
    return {
        "max_reserved_gb": peak,
        "rounds": len(complete),
        "ratio_by_round": ratio,
        "ratio_median": med,
        "ratio_in_band": _within(med, SPEED_BAND),
        "order_medians": [statistics.median(order1), statistics.median(order2)],
        "nanoserve_tok_s": [min(ns), max(ns)],
        "hf_tok_s": [min(hf), max(hf)],
        "len_per_row": per_row,
        "len_ratio": len_ratio,
        "accuracy": acc,
        "item3": item3,
        "item4": _within(len_ratio, LEN_BAND)
        and abs(acc["hf"] - acc["nanoserve"]) <= ACC_GAP_MAX,
    }


def _arm_of_step(s: int) -> str:
    return ("main", "hf", "hf", "main")[(s // BLOCK) % 4]


def inloop_items(steps: list[dict]) -> dict:
    if not steps:
        return {"steps": 0, "item5": False, "item6": False}
    for r in steps:
        if r["extra"]["backend"] != _arm_of_step(r["step"]):
            return {
                "steps": len(steps),
                "schedule_ok": False,
                "item5": False,
                "item6": False,
            }
    use = [r for r in steps if r["step"] >= 1]
    ns = [r for r in use if r["extra"]["backend"] == "main"]
    hf = [r for r in use if r["extra"]["backend"] == "hf"]
    if not ns or not hf:  # addendum 2026-12-24 (2): a run cut short
        return {
            "steps": len(steps),
            "schedule_ok": True,
            "item5": False,
            "item6": False,
        }
    mean = lambda rs, f: sum(r[f] for r in rs) / len(rs)  # noqa: E731
    step_ratio = mean(hf, "step_s") / mean(ns, "step_s")
    roll_ratio = mean(hf, "rollout_s") / mean(ns, "rollout_s")
    syncs = [r["sync_s"] for r in steps if r["rows_trained"] > 0]
    sync_med = statistics.median(syncs) if syncs else None
    ns_med = statistics.median(r["step_s"] for r in ns)
    return {
        "steps": len(steps),
        "schedule_ok": True,
        "step_s_mean": {"nanoserve": mean(ns, "step_s"), "hf": mean(hf, "step_s")},
        "rollout_s_mean": {
            "nanoserve": mean(ns, "rollout_s"),
            "hf": mean(hf, "rollout_s"),
        },
        "train_s_mean": {"nanoserve": mean(ns, "train_s"), "hf": mean(hf, "train_s")},
        "gpu_hours_per_step": {
            "nanoserve": 2 * mean(ns, "step_s") / 3600,
            "hf": 2 * mean(hf, "step_s") / 3600,
        },
        "step_ratio": step_ratio,
        "rollout_ratio": roll_ratio,
        "sync_s_median": sync_med,
        "sync_share": sync_med / ns_med if sync_med is not None else None,
        "item5": len(steps) == INLOOP_STEPS
        and _within(step_ratio, STEP_BAND)
        and roll_ratio >= ROLLOUT_MIN,
        "item6": sync_med is not None
        and sync_med <= SYNC_MAX_S
        and sync_med / ns_med <= SYNC_SHARE_MAX,
    }


def calib_pick(runs: dict[str, list[dict]]) -> dict:
    """The frozen rule (docs/rl_s1_t4.md, "Calibration rule")."""
    rows = {}
    for lr in CALIB_LRS:
        steps = {r["step"]: r for r in runs.get(lr, [])}
        win = [steps[s] for s in CALIB_WINDOW if s in steps]
        if len(win) < len(CALIB_WINDOW):
            rows[lr] = {"complete": False, "collapsed": True}
            continue
        rew = sum(r["reward_mean"] for r in win) / len(win)
        length = sum(r["completion_len_mean"] for r in win) / len(win)
        series = [steps[s]["reward_mean"] for s in sorted(steps)]
        best5 = max(sum(series[i : i + 5]) / 5 for i in range(len(series) - 4))
        collapsed = length < COLLAPSE_LEN or rew < best5 / 2
        rows[lr] = {
            "complete": True,
            "reward": rew,
            "len": length,
            "best5": best5,
            "collapsed": collapsed,
        }
    ok = [lr for lr in CALIB_LRS if not rows[lr]["collapsed"]]
    if not ok:
        return {"runs": rows, "pick": CALIB_FALLBACK, "fallback": True}
    # addendum 2026-12-24 (3): a rate within CALIB_TIE of ANY lower rate that
    # did not collapse loses, so near-ties chain down (CALIB_LRS ascend);
    # the pick is the highest reward among the rates that lose to none
    eligible = [
        lr
        for i, lr in enumerate(ok)
        if all(rows[lr]["reward"] > rows[lo]["reward"] + CALIB_TIE for lo in ok[:i])
    ]
    pick = max(eligible, key=lambda lr: rows[lr]["reward"])
    return {"runs": rows, "pick": pick, "fallback": False}


def score(d: dict) -> dict:
    base = base_items(d["base"])
    bench = bench_items(d["bench"])
    inloop = inloop_items(d["inloop"])
    res = d["results"]
    rcs = {k: (res.get(k) or {}).get("rc") for k in ("base", "bench", "inloop")}
    calib_rcs = {
        lr: v.get("rc")
        for lr, v in ((res.get("calib") or {}).get("runs") or {}).items()
    }
    tests_ok = bool((res.get("tests") or {}).get("ok"))
    item7 = (
        tests_ok
        and all(v == 0 for v in rcs.values())
        and len(calib_rcs) == len(CALIB_LRS)
        and all(v == 0 for v in calib_rcs.values())
        and len(d["bench"]) == 4 * ROUNDS
        and len(d["inloop"]) == INLOOP_STEPS
    )
    items = {
        "1": base["item1"],
        "2": base["item2"],
        "3": bench["item3"],
        "4": bench["item4"],
        "5": inloop["item5"],
        "6": inloop["item6"],
        "7": item7,
    }
    # addendum 2026-12-24 (4): an incomplete part is "not measured", never
    # "no speedup"
    if bench["rounds"] < ROUNDS:
        verdict = "not measured"
    elif bench["ratio_median"] > SPEED_BAND[1]:
        verdict = "out of band"
    elif not items["3"]:
        verdict = "no speedup"
    elif len(d["inloop"]) < INLOOP_STEPS or not inloop.get("schedule_ok"):
        verdict = "faster rollouts; the loop not measured"
    elif items["5"]:
        verdict = "nanoserve speeds up the loop"
    else:
        verdict = "faster rollouts, not a faster loop"
    return {
        "verdict": verdict,
        "items": items,
        "items_held": sum(items.values()),
        "base": base,
        "bench": bench,
        "inloop": inloop,
        "calib": calib_pick(d["calib"]),
        "rcs": rcs,
        "calib_rcs": calib_rcs,
        "tests_ok": tests_ok,
    }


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
    if (p / "out").is_dir():
        p = p / "out"
    return {
        "base": _jsonl(p / "base" / "evals.jsonl"),
        "bench": _jsonl(p / "bench" / "bench.jsonl"),
        "inloop": _jsonl(p / "inloop" / "steps.jsonl"),
        "calib": {lr: _jsonl(p / f"calib_{lr}" / "steps.jsonl") for lr in CALIB_LRS},
        "results": {
            k: _json(p / f"{k}.result.json")
            for k in ("setup", "tests", "base", "bench", "inloop", "calib")
        },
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
