"""Score the two-L4 session of tensor parallel with CUDA graphs
(scripts/l4_tp_graph.py) against its prediction (docs/tp_graph.md).

Reads one l4_tp_graph output directory: the setup and per-step results, the
GPUs' list (tpg_topo.log), the two sessions (tpg_one_first.json,
tpg_tp_first.json: nanoserve_default on one GPU against nanoserve_default_tp
on two, both the compiled engine with the tensor-core kernel) and their
server logs.

    python -m bench.tp_graph_summary results/tp_graph_l4/session \\
        --ref <the wrapper's REF> --out results/tp_graph_l4/summary.json

The bands are stated once here; the doc quotes them and
tests/test_tp_graph_l4.py holds the two together.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

from bench.repro_summary import gpu_during

ORDERS = ("one_first", "tp_first")
CONCURRENCY = 32
RUNS = 3
# bench.compare's default for the short workload at concurrency 32: twice
# the concurrency
REQUESTS = 64
MAX_TOKENS = 128
STEPS = ("tpg_topo", "tpg_one_first", "tpg_tp_first")
SETUP_RCS = ("rc_checkout", "rc_sync", "rc_vllm")
ONE = "nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle"
TP = ONE + "+tp2"

# the prediction (docs/tp_graph.md)
PRED_TP_OVER_ONE = (1.30, 1.70)  # serving at concurrency 32, in each order
TARGET = 1.70  # the roadmap's two-GPU throughput over one GPU
# what close_process prints when a rank's teardown watchdog fires
WATCHDOG = "most recent call first"
# bench.compare's server logs, one per server per concurrency, in each order
LOGS = ("nanoserve_default_c32.log", "nanoserve_default_tp_c32.log")
# nvidia-smi -L's name for an L4, up to the UUID ("NVIDIA L40S" is another GPU)
L4_NAME = "NVIDIA L4 ("


def _load(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _in(v, band) -> bool:
    return v is not None and band[0] <= v <= band[1]


def arm(server: str) -> str | None:
    return {ONE: "one", TP: "tp"}.get(server)


def cells(d: dict | None) -> dict:
    """{arm: stats} at concurrency 32 from one bench.compare file."""
    out: dict = {}
    for c in (d or {}).get("cells", []):
        a = arm(c.get("server", ""))
        if a is None or c.get("concurrency") != CONCURRENCY:
            continue
        runs = c.get("runs") or []
        tps = [r["tokens_per_s"] for r in runs]
        # GPU 0 only: the sampler reads one GPU (rank 0 for the two-GPU arm)
        gpu = gpu_during(runs) or {}
        med = lambda k: statistics.median(r[k] for r in runs) if runs else None  # noqa: E731
        out[a] = {
            "runs": len(runs),
            "mean": statistics.fmean(tps) if tps else None,
            "min": min(tps) if tps else None,
            "max": max(tps) if tps else None,
            "ttft_p50_ms": med("ttft_p50_ms"),
            "tpot_p50_ms": med("tpot_p50_ms"),
            "errors": sum(r.get("errors", 0) for r in runs),
            "tokens_ok": bool(runs)
            and all(
                r.get("requests") == REQUESTS
                and r.get("completion_tokens") == REQUESTS * MAX_TOKENS
                for r in runs
            ),
            "gpu0_mhz_loaded": gpu.get("sm_mhz_mean_loaded"),
            "gpu0_temp_c_max": gpu.get("temp_c_max"),
        }
    return out


def _ratio(x, y):
    return x / y if x and y else None


def watchdog_logs(directory: str) -> list[str]:
    """Server logs of the two sessions in which a rank's teardown watchdog
    printed its stacks."""
    hit = []
    for o in ORDERS:
        d = os.path.join(directory, "logs", f"tpg_{o}")
        for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            with open(os.path.join(d, name), errors="replace") as f:
                if WATCHDOG in f.read():
                    hit.append(f"tpg_{o}/{name}")
    return hit


def missing_logs(directory: str) -> list[str]:
    """The server logs item 2 reads that are not there."""
    return [
        f"tpg_{o}/{n}"
        for o in ORDERS
        for n in LOGS
        if not os.path.isfile(os.path.join(directory, "logs", f"tpg_{o}", n))
    ]


def session(directory: str) -> dict:
    j = lambda n: _load(os.path.join(directory, n))  # noqa: E731
    setup = j("setup.result.json") or {}
    steps = {n: (j(f"{n}.result.json") or {}).get("rc") for n in STEPS}
    try:
        with open(os.path.join(directory, "tpg_topo.log")) as f:
            topo = f.read()
    except OSError:
        topo = ""
    gpus = [
        line for line in topo.splitlines() if line.startswith("GPU ") and "UUID" in line
    ]
    orders = {}
    for o in ORDERS:
        x = cells(j(f"tpg_{o}.json"))
        one, tp = x.get("one") or {}, x.get("tp") or {}
        orders[o] = {
            "one": one,
            "tp": tp,
            "tp_over_one": _ratio(tp.get("mean"), one.get("mean")),
            # the range of two-GPU runs against the one-GPU runs
            "apart": bool(one and tp)
            and (tp["min"] > one["max"] or tp["max"] < one["min"]),
        }
    return {
        "setup": {k: setup.get(k) for k in ("sha", "dirty", *SETUP_RCS, "nanoserve")},
        "steps": steps,
        "gpus": gpus,
        "topology": topo,
        "orders": orders,
        "watchdog_logs": watchdog_logs(directory),
        "missing_logs": missing_logs(directory),
    }


def valid(s: dict, ref: str) -> bool:
    """The run as written: the pinned commit, a clean tree, every rc 0, two
    L4s, both arms of both orders with 3 runs, no errors and every token."""
    st = s["setup"]
    if not (st.get("sha") or "").startswith(ref) or st.get("dirty"):
        return False
    if any(st.get(k) != 0 for k in SETUP_RCS) or any(
        v != 0 for v in s["steps"].values()
    ):
        return False
    if len(s["gpus"]) != 2 or not all(L4_NAME in g for g in s["gpus"]):
        return False
    stats = [s["orders"][o][a] for o in ORDERS for a in ("one", "tp")]
    return all(
        x.get("runs") == RUNS and x.get("errors") == 0 and x.get("tokens_ok")
        for x in stats
    )


def row(s: dict, ref: str) -> dict:
    """The roadmap's row: two GPUs at 1.7x one GPU's throughput, here the
    engine's defaults on one L4 (its best single-GPU configuration) against
    the same on two, in each order."""
    if not valid(s, ref):
        return {"row": "void", "why": "the run as written"}
    got = [s["orders"][o]["tp_over_one"] for o in ORDERS]
    return {"row": "met" if all(r >= TARGET for r in got) else "missed", "got": got}


def predict(s: dict, ref: str) -> dict:
    r = [s["orders"][o]["tp_over_one"] for o in ORDERS]
    rw = row(s, ref)
    return {
        "1": {"hit": valid(s, ref)},
        # every server's log there, and none with the watchdog's stacks
        "2": {
            "hit": s["watchdog_logs"] == [] and s["missing_logs"] == [],
            "got": {"watchdog": s["watchdog_logs"], "missing": s["missing_logs"]},
        },
        "3": {"hit": all(_in(v, PRED_TP_OVER_ONE) for v in r), "got": r},
        "4": {"hit": rw["row"] == "missed", "got": rw["row"]},
    }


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
