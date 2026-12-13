"""Score the Mac demo A/B against its frozen prediction (docs/mac_demo_defaults.md).

Each order is scored on its own (3 runs per arm), then pooled (6 runs per arm). A range is
a min-max over runs; ranges are apart when they do not overlap. A saving is the difference
of the arms' medians; a ratio is `nanoserve_default`'s median over `nanoserve`'s. An item
holds only if it holds in each order and pooled.

    python results/mac_demo_defaults/score.py OFF_FIRST.json ON_FIRST.json [--drop SERVER:C:RUN@ORDER]

Stdlib only, so it runs on any record without the repo's environment.
"""

from __future__ import annotations

import argparse
import json
import statistics
from typing import Any

ON = "nanoserve/paged+prefill_first+skip_idle"  # nanoserve_default
OFF = "nanoserve/paged"  # nanoserve, every flag off
ORDERS = ("off_first", "on_first")

Session = dict[tuple[str, int], list[dict[str, Any]]]


def load(path: str, drop: list[tuple[str, int, int]] = ()) -> Session:
    with open(path) as f:
        d = json.load(f)
    out: Session = {}
    for c in d["cells"]:
        key = (c["server"], c["concurrency"])
        out[key] = [r for r in c["runs"] if (key[0], key[1], r["run"]) not in drop]
    return out


def _vals(sessions: list[Session], server: str, conc: int, k: str) -> list[float]:
    return [r[k] for s in sessions for r in s[(server, conc)]]


def _apart(a: list[float], b: list[float]) -> bool:
    return max(a) < min(b) or max(b) < min(a)


def _rng(v: list[float]) -> list[float]:
    return [round(min(v), 1), round(max(v), 1)]


def items(sessions: list[Session]) -> dict[str, Any]:
    """Items 1-4 and the decision rule's 'worse with ranges apart' checks."""

    def g(server: str, conc: int, k: str) -> list[float]:
        return _vals(sessions, server, conc, k)

    med = statistics.median
    t1_on, t1_off = g(ON, 1, "ttft_p50_ms"), g(OFF, 1, "ttft_p50_ms")
    tps1 = med(g(ON, 1, "tokens_per_s")) / med(g(OFF, 1, "tokens_per_s"))
    t4_on, t4_off = g(ON, 4, "ttft_p50_ms"), g(OFF, 4, "ttft_p50_ms")
    saving = med(t4_off) - med(t4_on)
    sooner_apart = max(t4_on) < min(t4_off)
    tpot = med(g(ON, 4, "tpot_p50_ms")) / med(g(OFF, 4, "tpot_p50_ms"))
    a4, b4 = g(ON, 4, "tokens_per_s"), g(OFF, 4, "tokens_per_s")
    tps4 = med(a4) / med(b4)
    worse = {}
    for c in (1, 4):
        a, b = g(ON, c, "tokens_per_s"), g(OFF, c, "tokens_per_s")
        worse[f"tokens_per_s_c{c}"] = max(a) < min(b)
        a, b = g(ON, c, "ttft_p50_ms"), g(OFF, c, "ttft_p50_ms")
        worse[f"ttft_p50_c{c}"] = min(a) > max(b)
    a, b = g(ON, 4, "tpot_p50_ms"), g(OFF, 4, "tpot_p50_ms")
    worse["tpot_p50_c4"] = min(a) > max(b)
    return {
        "1": {
            "holds": not _apart(t1_on, t1_off) and 0.97 <= tps1 <= 1.03,
            "ttft_ranges_overlap": not _apart(t1_on, t1_off),
            "ttft_range_on": _rng(t1_on),
            "ttft_range_off": _rng(t1_off),
            "tokens_per_s_ratio": round(tps1, 4),
        },
        "2": {
            "holds": sooner_apart and 25 <= saving <= 90,
            "sooner_with_ranges_apart": sooner_apart,
            "saving_ms": round(saving, 1),
            "median_on": round(med(t4_on), 1),
            "median_off": round(med(t4_off), 1),
            "range_on": _rng(t4_on),
            "range_off": _rng(t4_off),
        },
        "3": {"holds": 0.97 <= tpot <= 1.03, "tpot_ratio": round(tpot, 4)},
        "4": {
            "holds": 0.99 <= tps4 <= 1.04 and not max(a4) < min(b4),
            "tokens_per_s_ratio": round(tps4, 4),
            "below_with_ranges_apart": max(a4) < min(b4),
        },
        "worse_with_ranges_apart": worse,
    }


def score(off: Session, on: Session) -> dict[str, Any]:
    per = {
        "off_first": items([off]),
        "on_first": items([on]),
        "pooled": items([off, on]),
    }
    a = statistics.median(r["tokens_per_s"] for r in off[(OFF, 1)])
    b = statistics.median(r["tokens_per_s"] for r in on[(OFF, 1)])
    diff = 100 * abs(a - b) / min(a, b)
    item5 = {
        "holds": diff <= 5,
        "nanoserve_c1_median_tokens_per_s": {
            "off_first": round(a, 2),
            "on_first": round(b, 2),
        },
        "diff_pct": round(diff, 2),
    }
    verdict = {i: all(per[k][i]["holds"] for k in per) for i in ("1", "2", "3", "4")}
    verdict["5"] = item5["holds"]
    return {
        **per,
        "5": item5,
        "verdict": verdict,
        # decision rule: the claim needs item 2's direction with ranges apart, each order and pooled
        "claim_first_token_sooner": all(
            per[k]["2"]["sooner_with_ranges_apart"] for k in per
        ),
        # decision rule: the flag goes off if nanoserve_default is worse, ranges apart, in either order
        "prefill_first_off": any(
            v for k in ORDERS for v in per[k]["worse_with_ranges_apart"].values()
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("off_first")
    p.add_argument("on_first")
    p.add_argument(
        "--drop", action="append", default=[], help="SERVER:C:RUN@ORDER to leave out"
    )
    args = p.parse_args()
    drops: dict[str, list[tuple[str, int, int]]] = {o: [] for o in ORDERS}
    for d in args.drop:
        cell, order = d.rsplit("@", 1)
        server, c, run = cell.rsplit(":", 2)
        drops[order].append((server, int(c), int(run)))
    off = load(args.off_first, drops["off_first"])
    on = load(args.on_first, drops["on_first"])
    print(json.dumps(score(off, on), indent=1))


if __name__ == "__main__":
    main()
