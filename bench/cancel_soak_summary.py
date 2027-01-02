"""Score the cancellation soak (docs/cancel_soak_t4.md, "The rules").

Reads what the session wrote: the soak (bench/cancel_soak.py), the near-tie
check of its mismatches (bench/cancel_soak_explain.py) and the server's
/info. The constants restate the document's, which were fixed before the run.

    python -m bench.cancel_soak_summary --dir results/cancel_soak_t4 --write

Prints each item as hit or miss. Both mismatch counts are always reported:
the strict one, and the one beyond near ties. A session that is not the one
the document describes is void, and has no verdict.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ENGINE = "paged_fused_graph"
# the snapshot both the server and the near-tie check loaded
MODEL = (
    "models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/"
    "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
)
BLOCKS, OWN_BLOCKS = 1024, 1  # the pool, and the graphs' scratch block
# what the document fixes: any other value is another experiment
CONFIG = {
    "seed": 0,
    "requests": 1_000_000,
    "round": 20_000,
    "concurrency": 32,
    "prompts": 64,
    "full_tokens": 12,
    "cancel_frac": 0.12,
    "cancel_tokens": 64,
    "cancel_read": 4,
    "oversize_frac": 0.005,
    "oversize_repeat": 1000,
}
ULPS = 8
MIN_CANCELLED = 100_000
# share of completed requests that may differ from their reference as near
# ties: near_tie_bound() of the rehearsal's counts, None until it has run
MAX_NEAR_TIE_RATE: float | None = None
WARM = 5  # rounds before the memory baseline: graphs and caches are built
# resident memory may end this far above round WARM's: 75 bytes for each of
# the 900,000 requests in between. One small object leaked per request can
# pass that; the tables of requests are counted for it (item 3)
MAX_RSS_GROWTH_MIB = 64.0


def poisson_upper(k: int, conf: float = 0.99) -> float:
    """The one-sided upper confidence limit of a Poisson mean after k events:
    the mean at which k or fewer has probability 1 - conf."""
    lo, hi = float(k), k + 10 * math.sqrt(k + 1) + 10
    for _ in range(100):
        mid = (lo + hi) / 2
        term = total = math.exp(-mid)
        for i in range(1, k + 1):
            term *= mid / i
            total += term
        lo, hi = (mid, hi) if total > 1 - conf else (lo, mid)
    return hi


def near_tie_bound(near: int, full: int) -> float:
    """The most near ties a scored run may have, as a share of its completed
    requests: twice the 99% upper limit of the rehearsal's rate. Twice,
    because near ties come in runs of the same prompt in the same batch
    shapes, so they vary more than independent events do."""
    return 2 * poisson_upper(near) / full


def void(soak: dict, explain: dict, info: dict) -> list[str]:
    """Why these files are not the session the document describes."""
    why = []
    for k, v in CONFIG.items():
        if soak["config"].get(k) != v:
            why.append(f"{k} is {soak['config'].get(k)}, not {v}")
    if info.get("engine") != ENGINE:
        why.append(f"engine is {info.get('engine')}, not {ENGINE}")
    for name, m in (("server", info.get("model")), ("explain", explain["model"])):
        if not str(m).endswith(MODEL):
            why.append(f"{name} model is {m}, not {MODEL}")
    if not str(info.get("device", "")).startswith("cuda"):
        why.append(f"device is {info.get('device')}")
    b = soak["baseline"]
    if (b["kv_blocks_total"], b["kv_blocks_free"]) != (BLOCKS, BLOCKS - OWN_BLOCKS):
        why.append(
            f"pool {b['kv_blocks_total']}, {b['kv_blocks_free']} free before the soak"
        )
    if explain["threshold_ulps"] != ULPS or explain["dtype"] != "float16":
        why.append(f"explained at {explain['threshold_ulps']} ulps {explain['dtype']}")
    if MAX_NEAR_TIE_RATE is None:
        why.append("the near-tie bound from the rehearsal is not set")
    # the near-tie check must have read this soak's mismatches, all of them
    seen = {(r["prompt"], r["got"]): r["count"] for r in explain["mismatches"]}
    want = {(m["prompt"], m["got"]): m["count"] for m in soak["mismatches"]}
    strict = soak["totals"]["mismatched_requests"]
    if seen != want or sum(want.values()) != strict:
        why.append("the near-tie check is not of this soak's mismatches")
    if len(explain["references"]) != len(soak["reference"]):
        why.append("the near-tie check is not of this soak's references")
    return why


def memory(rounds: list[dict]) -> dict:
    """Last round against the one the server had settled by."""
    if len(rounds) <= WARM:
        return {"measured": False}
    a, b = rounds[WARM - 1], rounds[-1]
    keys = ("cuda_allocated", "threads", "fds", "rss_kib")
    if any(x[k] is None for x in (a, b) for k in keys):
        return {"measured": False}
    return {
        "measured": True,
        "cuda_bytes": int(b["cuda_allocated"] - a["cuda_allocated"]),
        "threads": b["threads"] - a["threads"],
        "fds": b["fds"] - a["fds"],
        "rss_mib": round((b["rss_kib"] - a["rss_kib"]) / 1024, 1),
        "rss_bytes_per_request": round(
            (b["rss_kib"] - a["rss_kib"])
            * 1024
            / sum(r["requests"] for r in rounds[WARM:]),
            2,
        ),
    }


def score(soak: dict, explain: dict, info: dict) -> dict:
    why = void(soak, explain, info)
    if why:
        return {"verdict": "void", "void": why}
    t, e = soak["totals"], explain["summary"]
    full, strict = t["client"]["full_ok"], t["mismatched_requests"]
    beyond, near = e["unexplained_requests"], e["near_tie_requests"]
    mem = memory(soak["rounds"])
    bad_refs = e["references_unexplained"]
    c = t["client"]
    items = {
        "1_size": bool(
            soak["complete"]
            and t["requests"] == CONFIG["requests"]
            and t["server"]["cancelled"] >= MIN_CANCELLED
        ),
        "2_blocks": bool(t["pool_metric_seen"] and t["rounds_with_leak"] == 0),
        "3_slots": bool(
            t["slot_metrics_seen"]
            and t["rounds_with_slots_held"] == 0
            and t["rounds_not_quiet"] == 0
        ),
        "4_tokens": beyond == 0 and not bad_refs and beyond + near == strict,
        "5_near_ties": near <= MAX_NEAR_TIE_RATE * full,
        "6_memory": bool(
            mem["measured"]
            and mem["cuda_bytes"] <= 0
            and mem["threads"] <= 0
            and mem["fds"] <= 0
            and mem["rss_mib"] <= MAX_RSS_GROWTH_MIB
        ),
        "7_answers": bool(
            t["anomalies"] == 0
            and t["canary_failures"] == 0
            and c["full_refused"] == c["cancel_refused"] == 0
            and c["oversize"] == c["oversize_refused"] > 0
        ),
    }
    primary = all(items[k] for k in ("1_size", "2_blocks", "3_slots", "4_tokens"))
    return {
        "verdict": "clean" if primary else "not clean",
        "items": items,
        "hit": sum(items.values()),
        "of": len(items),
        "requests": t["requests"],
        "cancelled_by_server": t["server"]["cancelled"],
        "completed_checked": full,
        "mismatches_strict": strict,
        "mismatches_near_tie": near,
        "mismatches_beyond_near_ties": beyond,
        "near_tie_rate": near / full if full else None,
        "near_ties": [
            {k: r[k] for k in ("prompt", "count", "first_difference", "ties")}
            for r in explain["mismatches"]
            if r["explained"]
        ],
        "references_unexplained": bad_refs,
        "references_off_greedy": e["references_off_greedy"],
        "max_leaked_blocks": t["max_leaked_blocks"],
        "memory": mem,
        "seconds": t["seconds"],
        "requests_per_s": round(t["requests"] / t["seconds"], 1),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dir", default="results/cancel_soak_t4")
    p.add_argument("--write", action="store_true")
    a = p.parse_args(argv)
    d = Path(a.dir)
    doc = score(
        *(
            json.loads((d / f"{n}.json").read_text())
            for n in ("soak", "explain", "info")
        )
    )
    text = json.dumps(doc, indent=1) + "\n"
    if a.write:
        (d / "summary.json").write_text(text)
    print(text)
    return 0 if doc["verdict"] == "clean" else 1


if __name__ == "__main__":
    sys.exit(main())
