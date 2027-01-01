"""Score the fair-baseline rerun of the decode kernel (docs/kernel_fair_t4.md,
"The prediction"; frozen with that text).

    python -m bench.kernel_fair_summary OUT_DIR --pinned SHA [--out summary.json]

OUT_DIR holds setup.json, cuda.json, forward.json and reverse.json as
scripts/kaggle_kernel_fair.py leaves them. A speedup is the baseline's time
over the kernel's: above 1 the kernel is faster. Each pass is judged alone
and a cell has a winner only when both passes name the same one.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

from bench.kernel_fair import ARMS, ATOL, BATCHES, SHAPE

ROUNDS, WARM, ITERS = 12, 10, 50
# tests in tests/test_kernel_equivalence.py that compare a kernel with SDPA on
# the GPU, as scripts/kaggle_kernel_fair.py selects them
KERNEL_TESTS = 18
PASSES = ("forward", "reverse")
# paths a PyTorch user can run that copy nothing
NO_COPY = ("sdpa_grouped", "sdpa_gqa")

OLD_BAND = {1: (3.0, 6.5), 32: (5.5, 10.0)}  # item 3: repeat_sdpa over kernel
REPEATED_BAND = (1.8, 5.0)  # item 4: sdpa_repeated over kernel, batch 32
FAIR_MAX = 1.3  # item 5: the best no-copy arm over kernel, every batch


def down(x: float) -> float:
    return math.floor(x * 100) / 100


def up(x: float) -> float:
    return math.ceil(x * 100) / 100


def pass_complete(d: dict | None, order: str) -> bool:
    if not d or not d.get("complete") or d.get("order") != order:
        return False
    if (d.get("rounds"), d.get("warm"), d.get("iters")) != (ROUNDS, WARM, ITERS):
        return False
    if d.get("shape") != SHAPE or "T4" not in d.get("environment", {}).get("gpu", ""):
        return False
    if [c["batch"] for c in d["cells"]] != list(BATCHES):
        return False
    return all(
        set(c["ms"]) == set(ARMS)
        and all(len(x) == ROUNDS and min(x) > 0 for x in c["ms"].values())
        for c in d["cells"]
    )


def bound(d: dict, pinned: str) -> bool:
    """Both passes ran the pinned commit from a clean tree, in the session
    setup.json describes, on the same card and versions."""
    setup, a, b = d.get("setup") or {}, *(d.get(p) or {} for p in PASSES)
    return (
        bool(setup.get("session"))
        and all(x.get("session") == setup["session"] for x in (a, b))
        and all(x.get("sha") == pinned and x.get("dirty") == "" for x in (a, b))
        and bool(a.get("environment"))
        and a["environment"] == b.get("environment")
    )


def tests_ran(cuda: dict | None) -> bool:
    """Each test file by its own exit code and count: the kernel's GPU tests
    all ran, and the bench's own."""
    k, f = (cuda or {}).get("kernel") or {}, (cuda or {}).get("fair") or {}
    return (
        (k.get("rc"), k.get("passed"), k.get("skipped")) == (0, KERNEL_TESTS, 0)
        and (f.get("rc"), f.get("skipped")) == (0, 0)
        and f.get("passed", 0) > 0
    )


def correct(d: dict) -> bool:
    """NaN compares false, so a NaN output fails."""
    return all(
        set(c["max_abs_diff"]) == set(ARMS) - {"repeat_sdpa", "copies"}
        and all(x <= ATOL for x in c["max_abs_diff"].values())
        for c in d["cells"]
    )


def versus(c: dict, base: str) -> dict:
    """base against the kernel in one pass: the ratio of medians, the range of
    the per-round ratios, and who is faster when the two arms' times do not
    overlap."""
    b, k = c["ms"][base], c["ms"]["kernel"]
    if min(b) > max(k):
        winner = "kernel"
    elif min(k) > max(b):
        winner = "pytorch"
    else:
        winner = "level"
    r = [x / y for x, y in zip(b, k)]
    return {
        "speedup": statistics.median(b) / statistics.median(k),
        "round_min": min(r),
        "round_max": max(r),
        "winner": winner,
    }


def best_no_copy(cells: list[dict]) -> str:
    """The faster no-copy arm over both passes (the earlier name on a tie): the
    sum of its two medians."""
    return min(NO_COPY, key=lambda n: sum(statistics.median(c["ms"][n]) for c in cells))


def compare(cells: list[dict], base: str) -> dict:
    v = [versus(c, base) for c in cells]
    wins = {x["winner"] for x in v}
    return {
        "baseline": base,
        "passes": dict(zip(PASSES, v)),
        # rounded against the kernel: what may be written as its speedup
        "speedup_at_least": down(min(x["speedup"] for x in v)),
        "speedup_at_most": up(max(x["speedup"] for x in v)),
        "verdict": wins.pop() if len(wins) == 1 else "level",
    }


def table(d: dict) -> list[dict]:
    out = []
    for i, B in enumerate(BATCHES):
        cells = [d[p]["cells"][i] for p in PASSES]
        out.append(
            {
                "batch": B,
                "median_ms": {
                    n: [statistics.median(c["ms"][n]) for c in cells] for n in ARMS
                },
                "fair": compare(cells, best_no_copy(cells)),
                "repeat_sdpa": compare(cells, "repeat_sdpa"),
                "sdpa_repeated": compare(cells, "sdpa_repeated"),
                # the share of the old baseline that is the copies
                "copies_share": [
                    statistics.median(c["ms"]["copies"])
                    / statistics.median(c["ms"]["repeat_sdpa"])
                    for c in cells
                ],
            }
        )
    return out


def claim(rows: list[dict]) -> dict:
    """What the README row becomes, fixed before the run."""
    v = {r["batch"]: r["fair"]["verdict"] for r in rows}
    faster = [b for b, x in v.items() if x == "kernel"]
    slower = [b for b, x in v.items() if x == "pytorch"]
    kind = (
        "faster_everywhere"
        if len(faster) == len(v)
        else "not_faster"
        if not faster
        else "mixed"
    )
    # over the batches where the kernel is faster, and only those
    gains = [r["fair"]["speedup_at_least"] for r in rows if r["batch"] in faster]
    return {
        "kind": kind,
        "faster_at": faster,
        "slower_at": slower,
        "level_at": [b for b, x in v.items() if x == "level"],
        "faster_lowest": min(gains, default=None),
        "faster_highest": max(gains, default=None),
    }


def _in(x: float, band) -> bool:
    return band[0] <= x <= band[1]


def score(d: dict, pinned: str) -> dict:
    setup = d.get("setup") or {}
    clean = (
        bool(re.fullmatch(r"[0-9a-f]{40}", pinned or ""))
        and setup.get("sha") == pinned
        and setup.get("dirty") == ""
        and setup.get("rc_sync") == 0
    )
    tests = tests_ran(d.get("cuda"))
    have = all(pass_complete(d.get(p), p) for p in PASSES)
    one_session = bound(d, pinned)
    valid = clean and tests and have and one_session
    if not have:
        return {"verdict": "void", "valid": False, "clean": clean, "tests": tests}
    rows = table(d)
    by = {r["batch"]: r for r in rows}

    def both(r, name, band):
        return all(_in(x["speedup"], band) for x in r[name]["passes"].values())

    ok = all(correct(d[p]) for p in PASSES)
    items = {
        "1_complete": valid,
        "2_correct": ok,
        "3_old_baseline_reproduces": all(
            both(by[b], "repeat_sdpa", band) for b, band in OLD_BAND.items()
        ),
        "4_repeated_outside_the_clock_b32": both(
            by[32], "sdpa_repeated", REPEATED_BAND
        ),
        "5_no_copy_under_1_3x_everywhere": all(
            x["speedup"] < FAIR_MAX for r in rows for x in r["fair"]["passes"].values()
        ),
        "6_pytorch_faster_at_b32": by[32]["fair"]["verdict"] == "pytorch",
    }
    return {
        "verdict": "scored" if valid and ok else "void",
        "valid": valid,
        "clean": clean,
        "tests": tests,
        "one_session": one_session,
        "items": items,
        "items_held": sum(items.values()),
        "claim": claim(rows) if valid and ok else None,
        "rows": rows,
        "environment": d["forward"]["environment"],
        "sha": setup.get("sha"),
    }


def load(path: str) -> dict:
    out = {}
    for n in ("setup", "cuda", *PASSES):
        f = Path(path) / f"{n}.json"
        out[n] = json.loads(f.read_text()) if f.exists() else None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--pinned", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    s = score(load(a.dir), a.pinned)
    text = json.dumps(s, indent=1) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="")
    return 0 if s["verdict"] == "scored" else 1


if __name__ == "__main__":
    raise SystemExit(main())
