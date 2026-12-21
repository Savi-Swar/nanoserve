"""Score the T4 A/B of the compiled-layer recompile fix
(scripts/kaggle_recompiles.py) against its prediction
(docs/compile_recompiles_t4.md).

Reads one session directory: the four parts' results (main1, fix1, fix2,
main2: PR 91's compiled speculative setting on main before the fix and on
the fix, in that order), each with its recompile-limit count.

    python -m bench.compile_recompiles_summary \\
        results/compile_recompiles_t4/session \\
        --out results/compile_recompiles_t4/summary.json

The rule is stated once here; the doc quotes it and
tests/test_compile_recompiles.py holds the two together.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

PARTS = ("main1", "fix1", "fix2", "main2")
# (main-first, fix-first) pairs and the two same-code pairs
ORDERS = {"main_first": ("main1", "fix1"), "fix_first": ("main2", "fix2")}
SAME = {"main": ("main1", "main2"), "fix": ("fix1", "fix2")}
GROUP = "code"


def figures(part: dict) -> dict:
    """The four speed figures of one part, every one a cost or a speedup as
    the doc names it: verify7_ms, draft_step_ms, the graphed plain step on
    code in ms (1000 / its tok/s), and code's mean paired speedup."""
    return {
        "verify7_ms": part["verify7_ms"],
        "draft_step_ms": part["draft_step_ms"],
        "plain_step_ms": 1000 / part["graphed_plain_tok_s"][GROUP],
        "paired_speedup": statistics.mean(part["paired"][GROUP]),
    }


def score(parts: dict) -> dict:
    """Item 1 (mechanism) and, per figure, the two order ratios (fix over
    main), the noise floor (the larger same-code spread) and whether the
    figure changed: both ratios on one side of 1, each further from 1 than
    the floor."""
    hits = {p: parts[p]["recompile_limit_hits"] for p in PARTS}
    mechanism = all(hits[p] >= 1 for p in ("main1", "main2")) and all(
        hits[p] == 0 for p in ("fix1", "fix2")
    )
    rcs = {p: parts[p]["rc"] for p in PARTS}
    fig = {p: figures(parts[p]) for p in PARTS}
    out = {}
    for name in fig["main1"]:
        ratios = {o: fig[f][name] / fig[m][name] for o, (m, f) in ORDERS.items()}
        floor = max(abs(fig[b][name] / fig[a][name] - 1) for a, b in SAME.values())
        same_side = all(r > 1 for r in ratios.values()) or all(
            r < 1 for r in ratios.values()
        )
        changed = same_side and all(abs(r - 1) > floor for r in ratios.values())
        out[name] = {
            "values": {p: fig[p][name] for p in PARTS},
            "ratios": ratios,
            "noise_floor": floor,
            "changed": changed,
        }
    changed = [n for n, v in out.items() if v["changed"]]
    return {
        "rc": rcs,
        "valid": all(r == 0 for r in rcs.values()),
        "recompile_limit_hits": hits,
        "mechanism": mechanism,
        "figures": out,
        "changed": changed,
        "speed_neutral": not changed,
        "sm_mhz_mean": {p: parts[p]["gpu_samples"]["sm_mhz_mean"] for p in PARTS},
    }


def load(session: str) -> dict:
    parts = {}
    for p in PARTS:
        with open(os.path.join(session, f"{p}.result.json")) as f:
            parts[p] = json.load(f)
    return parts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("session")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = score(load(a.session))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"mechanism {res['mechanism']}, hits {res['recompile_limit_hits']}")
    for n, v in res["figures"].items():
        r = ", ".join(f"{o} {x:.4f}" for o, x in v["ratios"].items())
        print(f"{n}: {r}; floor {v['noise_floor']:.4f}; changed {v['changed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
