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


def raw_plain_step(session: str) -> dict:
    """Reported, not scored: the graphed plain step on code from each part's
    profile (plain_graph.step_s, in ms). The scored figure is 1000 / the
    part result's tok/s, which part_result rounds to 0.1 tok/s."""
    out = {}
    for p in PARTS:
        with open(os.path.join(session, p, "spec_draft_profile.json")) as f:
            d = json.load(f)
        out[p] = 1000 * d["groups"][GROUP]["plain_graph"]["step_s"]
    return out


def exactness(session: str) -> dict:
    """Reported, not scored: rows whose greedy tokens equal the eager plain
    decode's, per part and group, for the graphed plain decode, each served
    speculative run and the fixed length."""
    out = {}
    for p in PARTS:
        with open(os.path.join(session, p, "spec_draft_profile.json")) as f:
            d = json.load(f)
        out[p] = {
            g: {
                "plain_graph": v["plain_graph"]["rows_exact"],
                "served": [r["rows_exact"] for r in v["served"]["runs"]],
                "fixed": {k: x["rows_exact"] for k, x in v["fixed"].items()},
            }
            for g, v in d["groups"].items()
        }
    return out


def ratios_and_floor(values: dict) -> tuple[dict, float]:
    ratios = {o: values[f] / values[m] for o, (m, f) in ORDERS.items()}
    floor = max(abs(values[b] / values[a] - 1) for a, b in SAME.values())
    return ratios, floor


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
        ratios, floor = ratios_and_floor({p: fig[p][name] for p in PARTS})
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


def summarize(session: str) -> dict:
    """The scored figures, then two reported fields: the unrounded plain
    step with its ratios and floor, and token exactness."""
    res = score(load(session))
    raw = raw_plain_step(session)
    ratios, floor = ratios_and_floor(raw)
    res["plain_step_ms_raw"] = {"values": raw, "ratios": ratios, "noise_floor": floor}
    res["exactness"] = exactness(session)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("session")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = summarize(a.session)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"mechanism {res['mechanism']}, hits {res['recompile_limit_hits']}")
    for n, v in res["figures"].items():
        r = ", ".join(f"{o} {x:.4f}" for o, x in v["ratios"].items())
        print(f"{n}: {r}; floor {v['noise_floor']:.4f}; changed {v['changed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
