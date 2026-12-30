"""Score RL session 5 (docs/rl_s5_t4.md, "The prediction"): session 4's
retrain and three analysis parts, run under session 2's evaluation schedule
(GSM8K and MATH-500 at steps 0, 25, 50, 75 and 100).

    python -m bench.rl_s5_summary <session out> --out summary.json

The directory is the session's OUT, laid out as session 4's. Session 4's
scorer (bench/rl_s4_summary.py) computes every part's figures and its ten
items unchanged; this adds the schedule check, the format item and the
verdict of this session's own question. Frozen with the prediction: a
change after the push goes in a dated addendum.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench import rl_s4_summary as s4

SCHEDULE = (0, 25, 50, 75, 100)  # session 2's evaluation points
SETS = {"gsm8k": s4.GSM8K_N, "math500": 500}
BOXED_MIN = 0.5  # item 3: the step-100 GSM8K boxed rate that counts as "boxed"
# session 4's readings (results/rl_s4_t4/summary.json), frozen here
S4_READINGS = {"part2": "no shift", "part3": "first half"}
S4_BOXED100 = 0.22971948445792267  # session 4's step-100 GSM8K boxed rate

HOLDS = "session 4's answer holds on a boxed model"
CHANGES = "the format changes the answer"
NOT_REPRODUCED = "format not reproduced"
NOT_MEASURED = "not measured"


def load_dir(path: str) -> dict:
    return s4.load_dir(path)


def schedule_ok(evals: list[dict]) -> bool:
    """Every (step, set) of session 2's schedule present exactly once, each
    over its full set."""
    keys = [(e.get("step"), e.get("set")) for e in evals]
    want = {(st, name) for st in SCHEDULE for name in SETS}
    if sorted(keys, key=str) != sorted(want, key=str):
        return False
    return all(e.get("n") == SETS[e["set"]] for e in evals)


def score(run: dict) -> dict:
    base = s4.score(run)
    evals = run.get("evals", [])
    sched = schedule_ok(evals)
    ran = all(base["ran"].values()) and sched
    ev = {(e["step"], e["set"]): e for e in evals}
    boxed = {
        st: ev[(st, "gsm8k")].get("boxed_rate")
        for st in SCHEDULE
        if (st, "gsm8k") in ev
    }
    acc = {
        name: {st: ev[(st, name)]["accuracy"] for st in SCHEDULE if (st, name) in ev}
        for name in SETS
    }
    b100 = boxed.get(100)
    p2, p3 = base["part2"], base["part3"]
    items = {
        "1": ran,
        "2": base["items"]["2"],
        "3": b100 is not None and b100 >= BOXED_MIN,
        "4": p2["reading"] == S4_READINGS["part2"],
        "5": p3.get("reading") == S4_READINGS["part3"],
    }
    if (
        not ran
        or p2["reading"] == NOT_MEASURED
        or p3.get("reading") in (None, NOT_MEASURED)
    ):
        verdict = NOT_MEASURED
    elif not items["3"]:
        verdict = NOT_REPRODUCED
    elif items["4"] and items["5"]:
        verdict = HOLDS
    else:
        verdict = CHANGES
    return {
        "verdict": verdict,
        "items": items,
        "items_held": sum(items.values()),
        "ran": {**base["ran"], "session 2's schedule": sched},
        "boxed": boxed,
        "accuracy": acc,
        "s4_items": base["items"],
        "s4_verdict": base["verdict"],
        "gsm8k": base["gsm8k"],
        "part1": base["part1"],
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
