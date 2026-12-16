"""Score the two-L4 tensor-parallel session (scripts/l4_tp.py) against its
prediction (docs/tp_l4.md).

Reads one l4_tp output directory: the setup and per-step results, the GPUs'
topology log, the TP check (tp_check.json), the two same-engine sessions
(tp_one_first.json, tp_tp_first.json: nanoserve on one GPU against
nanoserve_tp on two, both paged_fused with the fused launch off) and the
compiled engine on one GPU (tp_best_one.json).

    python -m bench.tp_l4_summary results/tp_l4/session \\
        --ref <the wrapper's REF> --out results/tp_l4/summary.json

The bands are stated once here; the doc quotes them and tests/test_tp_l4.py
holds the two together.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

from bench.repro_summary import gpu_during

ORDERS = ("one_first", "tp_first")
CONCURRENCY = (8, 32)
RUNS = 3
# requests per run, bench.compare's default for the short workload: 32, or
# twice the concurrency when that is more (64 at 32). The first scorer read
# 32 at both (the addendum "the scorer's request count")
REQUESTS = {8: 32, 32: 64}
MAX_TOKENS = 128
STEPS = (
    "tp_topo",
    "tp_stepprof",
    "tp_check",
    "tp_one_first",
    "tp_tp_first",
    "tp_best_one",
)
SETUP_RCS = ("rc_checkout", "rc_sync", "rc_vllm")

# the prediction (docs/tp_l4.md)
PRED_CHECK_SPEEDUP = (1.00, 1.45)  # direct engine, batch 16, two GPUs over one
PRED_TP_OVER_ONE = {8: (0.95, 1.40), 32: (1.00, 1.45)}  # serving, same engine
PRED_TP_OVER_BEST_C32 = (0.85, 1.30)  # serving, against the compiled engine
TARGET = 1.70  # the roadmap's two-GPU throughput over one GPU
CHECK_ROWS = 16  # bench.tp_check --batch 16
# The addendum of 2026-12-16 (docs/tp_l4.md), before the results: the
# compiled one-GPU arm runs the plain `nanoserve` server, with the engine's
# prefill-first and skip-idle defaults off, so the session's best single-GPU
# figure may be below the engine's. Two GPUs under 1.70x of it are under
# 1.70x of any higher figure too ("missed" stands); at or over it the row is
# not called from this session.
NOT_CALLED = (
    "the one-GPU arms ran without the engine's prefill-first and skip-idle defaults"
)


def _load(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _in(v, band) -> bool:
    return v is not None and band[0] <= v <= band[1]


def arm(server: str) -> str | None:
    """Which arm a compare cell's server is."""
    if server == "nanoserve/paged_fused":
        return "one"
    if server == "nanoserve/paged_fused+tp2":
        return "tp"
    if server == "nanoserve/paged_fused_graph_compiled":
        return "best"
    return None


def cells(d: dict | None) -> dict:
    """{concurrency: {arm: stats}} from one bench.compare file."""
    out: dict = {}
    for c in (d or {}).get("cells", []):
        a = arm(c.get("server", ""))
        if a is None or c.get("concurrency") not in CONCURRENCY:
            continue
        runs = c.get("runs") or []
        tps = [r["tokens_per_s"] for r in runs]
        # GPU 0 only: the sampler reads one GPU (rank 0 for the two-GPU arm)
        gpu = gpu_during(runs) or {}
        out.setdefault(str(c["concurrency"]), {})[a] = {
            "runs": len(runs),
            "mean": statistics.fmean(tps) if tps else None,
            "min": min(tps) if tps else None,
            "max": max(tps) if tps else None,
            "ttft_p50_ms": statistics.median(r["ttft_p50_ms"] for r in runs)
            if runs
            else None,
            "tpot_p50_ms": statistics.median(r["tpot_p50_ms"] for r in runs)
            if runs
            else None,
            "errors": sum(r.get("errors", 0) for r in runs),
            "tokens_ok": all(
                r.get("requests") == REQUESTS[c["concurrency"]]
                and r.get("completion_tokens")
                == REQUESTS[c["concurrency"]] * MAX_TOKENS
                for r in runs
            ),
            "gpu0_mhz_loaded": gpu.get("sm_mhz_mean_loaded"),
            "gpu0_temp_c_max": gpu.get("temp_c_max"),
        }
    return out


def _ratio(x, y):
    return x / y if x and y else None


def session(directory: str) -> dict:
    j = lambda n: _load(os.path.join(directory, n))  # noqa: E731
    setup = j("setup.result.json") or {}
    steps = {n: (j(f"{n}.result.json") or {}).get("rc") for n in STEPS}
    try:
        with open(os.path.join(directory, "tp_topo.log")) as f:
            topo = f.read()
    except OSError:
        topo = ""
    gpus = [
        line for line in topo.splitlines() if line.startswith("GPU ") and "UUID" in line
    ]
    same = {o: cells(j(f"tp_{o}.json")) for o in ORDERS}
    best = cells(j("tp_best_one.json"))
    out = {}
    for c in map(str, CONCURRENCY):
        out[c] = {}
        for o in ORDERS:
            x = same[o].get(c, {})
            one, tp = x.get("one") or {}, x.get("tp") or {}
            b = best.get(c, {}).get("best") or {}
            out[c][o] = {
                "one": one,
                "tp": tp,
                "tp_over_one": _ratio(tp.get("mean"), one.get("mean")),
                "tp_over_best": _ratio(tp.get("mean"), b.get("mean")),
                # the range of two-GPU runs against the one-GPU runs
                "apart": bool(one and tp)
                and (tp["min"] > one["max"] or tp["max"] < one["min"]),
            }
        out[c]["best"] = best.get(c, {}).get("best") or {}
    chk = j("tp_check.json") or {}
    return {
        "setup": {k: setup.get(k) for k in ("sha", "dirty", *SETUP_RCS, "nanoserve")},
        "steps": steps,
        "gpus": gpus,
        "topology": topo,
        "check": {
            k: chk.get(k)
            for k in (
                "rows",
                "rows_token_exact",
                "first_divergence",
                "control_mismatches",
                "speedup",
                "ranges_overlap",
                "exitcodes",
                "dtype",
                "cpu_count",
            )
        }
        | {
            "single_tok_s": (chk.get("single_tok_s") or {}).get("mean"),
            "tp_tok_s": (chk.get("tp_tok_s") or {}).get("mean"),
        },  # fmt: skip
        "cells": out,
        "stepprof": [
            {
                k: r.get(k)
                for k in ("B", "ctx_tokens", "step_ms_mean", "cpu_ms_per_step", "tok_s")
            }
            for r in (j("tp_stepprof.json") or {}).get("results", [])
        ],
    }


def valid(s: dict, ref: str) -> bool:
    """The run as written: the pinned commit, a clean tree, every rc 0, two
    L4s, every cell present with 3 runs, no errors and every token."""
    st = s["setup"]
    if not (st.get("sha") or "").startswith(ref) or st.get("dirty"):
        return False
    if any(st.get(k) != 0 for k in SETUP_RCS) or any(
        v != 0 for v in s["steps"].values()
    ):
        return False
    if len(s["gpus"]) != 2 or not all("NVIDIA L4" in g for g in s["gpus"]):
        return False
    stats = [
        x
        for c in map(str, CONCURRENCY)
        for x in [
            *(s["cells"][c][o][a] for o in ORDERS for a in ("one", "tp")),
            s["cells"][c]["best"],
        ]
    ]
    return all(
        x.get("runs") == RUNS and x.get("errors") == 0 and x.get("tokens_ok")
        for x in stats
    )


def check_ok(s: dict) -> bool:
    """The TP check ran clean: both ranks exited 0, the control channel saw
    no mismatch, and no row diverges at its first token (a sharding bug
    would)."""
    c = s["check"]
    return (
        c.get("rows") == CHECK_ROWS
        and c.get("exitcodes") == [0, 0]
        and c.get("control_mismatches") == 0
        and c.get("dtype") == "torch.float16"
        and (c.get("first_divergence") is None or c["first_divergence"] > 0)
    )


def best_one(s: dict, c: str, o: str):
    """The best single-GPU tokens/s for an order: the same-engine one-GPU
    arm of that order or the compiled engine, whichever is higher."""
    v = [s["cells"][c][o]["one"].get("mean"), s["cells"][c]["best"].get("mean")]
    v = [x for x in v if x]
    return max(v) if v else None


def row(s: dict, ref: str) -> dict:
    """The roadmap's row: two GPUs at 1.7x one GPU's throughput."""
    if not valid(s, ref) or not check_ok(s):
        return {"row": "void", "why": "the run or the TP check"}
    got = [s["cells"]["32"][o]["tp"]["mean"] / best_one(s, "32", o) for o in ORDERS]
    if all(r >= TARGET for r in got):
        return {"row": "not called", "why": NOT_CALLED, "tp_over_best_one_c32": got}
    return {"row": "missed", "tp_over_best_one_c32": got}


def predict(s: dict, ref: str) -> dict:
    c = s["cells"]
    sp = s["check"].get("speedup")
    r8 = [c["8"][o]["tp_over_one"] for o in ORDERS]
    r32 = [c["32"][o]["tp_over_one"] for o in ORDERS]
    b32 = [c["32"][o]["tp_over_best"] for o in ORDERS]
    rw = row(s, ref)
    return {
        "1": {"hit": valid(s, ref)},
        "2": {"hit": check_ok(s), "got": {k: s["check"].get(k) for k in ("rows_token_exact", "first_divergence", "control_mismatches")}},
        "3": {"hit": _in(sp, PRED_CHECK_SPEEDUP), "got": sp},
        "4": {"hit": all(_in(v, PRED_TP_OVER_ONE[8]) for v in r8), "got": r8},
        "5": {"hit": all(_in(v, PRED_TP_OVER_ONE[32]) for v in r32), "got": r32},
        "6": {"hit": all(_in(v, PRED_TP_OVER_BEST_C32) for v in b32), "got": b32},
        "7": {"hit": rw["row"] == "missed", "got": rw["row"]},
    }  # fmt: skip


def summarize(directory: str, ref: str) -> dict:
    s = session(directory)
    return {"session": s, "items": predict(s, ref), "row": row(s, ref)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("directory")
    p.add_argument("--ref", required=True)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    res = summarize(a.directory, a.ref)
    text = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(
        json.dumps(
            {"items": {k: v["hit"] for k, v in res["items"].items()}, "row": res["row"]}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
