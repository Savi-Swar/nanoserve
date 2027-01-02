"""Score the long shared-prefix session (docs/long_prefix_t4.md, "The
prediction"): nanoserve against vLLM 0.34.0 on one T4 with about 300, 800 and
1,500 shared tokens, 32 requests at once.

    python -m bench.long_prefix_summary OUT --sha PIN [--out summary.json]

Reads scripts/repro_t4.py's long_prefix part: long_{300,800,1500}_{order}.json,
each with three servers. Every cell's opponent is the faster of the two vLLM
launches by mean tokens a second, and "ahead" means that nanoserve's slowest
run beats the fastest run of both.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

from .compare import VLLM_TUNED, WORKLOADS

ORDERS = ("vllm_first", "nanoserve_first")
LENGTHS = {
    "300": "shared-prefix",
    "800": "shared-prefix-800",
    "1500": "shared-prefix-1500",
}
# tokens of a whole prompt (the preamble and its question), as each server
# counted them in its usage
PROMPT_RANGE = {"300": (330, 338), "800": (808, 816), "1500": (1508, 1516)}
OURS = "nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle"
PLAIN, TUNED = "vllm/cuda", "vllm/cuda+tuned"
SERVERS = (PLAIN, TUNED, OURS)
VLLM_VERSION = "0.34.0"
RUNS, REQUESTS, TOKENS = 3, 64, 128
# what the engine reports of itself when nothing overrides its defaults
INFO = {
    "engine": "paged_fused_graph_compiled",
    "device": "cuda",
    "dtype": "torch.float16",
    "quant": None,
    "fused_attn": "1",
    "prefill_first": True,
    "skip_idle_step": True,
    "packed_prefill": False,
}

PRIMARY = "1500"
TARGET = 1.20
BANDS = {"300": (1.05, 1.16), "800": (1.12, 1.35)}
GROWTH = 1.5
# prompts of the 32 for which nanoserve and plain vLLM must share a text in
# every cell. Greedy fp16 texts differ at near ties, so not all will; the
# committed 300-token sessions share 31 and 32 (results/repro_t4_fused)
TEXT_FLOOR = 16


def load(out: str, name: str) -> dict:
    try:
        with open(os.path.join(out, f"{name}.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def cell_of(doc: dict, server: str) -> dict:
    got = [
        c
        for c in doc.get("cells", [])
        if c.get("server") == server and c.get("concurrency") == 32
    ]
    return got[0] if len(got) == 1 else {}


def launch_faults(server: str, cell: dict) -> list[str]:
    """What is wrong with how a server was launched, from its command and, for
    nanoserve, from what it said of itself."""
    cmd = cell.get("cmd") or []
    bad = []
    if server == OURS:
        info = cell.get("server_info") or {}
        bad += [f"{k}={info.get(k)!r}" for k, v in INFO.items() if info.get(k) != v]
        if not info.get("graph_prefill"):
            bad.append("no captured prefill")
        if "--prefix-cache" not in cmd:
            bad.append("no --prefix-cache")
        return bad
    if "--no-enable-prefix-caching" in cmd:
        bad.append("vLLM's prefix cache is off")
    if all(x in cmd for x in VLLM_TUNED) != (server == TUNED):
        bad.append("vLLM's tuning flags do not match its name")
    if cell.get("request_extra") != {"repetition_penalty": 1.0}:
        bad.append("vLLM is not decoding plain greedy")
    return bad


def run_faults(length: str, run: dict) -> list[str]:
    bad = []
    s = run.get("samples") or []
    if len(s) != REQUESTS or run.get("errors"):
        bad.append(f"{len(s)} requests, {run.get('errors')} errors")
    if any(x.get("completion_tokens") != TOKENS or x.get("error") for x in s):
        bad.append(f"an answer without {TOKENS} tokens")
    lo, hi = PROMPT_RANGE[length]
    if not all(lo <= (x.get("prompt_tokens") or 0) <= hi for x in s):
        bad.append(f"a prompt outside {lo} to {hi} tokens")
    return bad


def faults(files: dict, sha: str) -> list[str]:
    """Why the session cannot be scored; empty when it can."""
    bad = []
    setup, cuda = files["setup.result"], files["cuda.result"]
    if setup.get("sha") != sha or setup.get("dirty") != "":
        bad.append(f"commit {setup.get('sha')}, dirty {setup.get('dirty')!r}")
    if any(setup.get(k) != 0 for k in ("rc_checkout", "rc_sync", "rc_vllm")):
        bad.append("setup failed")
    if "Tesla T4" not in str(setup.get("nvidia_smi")):
        bad.append(f"GPU {setup.get('nvidia_smi')}")
    if not str(setup.get("vllm")).startswith(VLLM_VERSION + " "):
        bad.append(f"vLLM {setup.get('vllm')}")
    if cuda.get("rc") != 0:
        bad.append("the GPU tests did not pass")
    for n, workload in LENGTHS.items():
        for o in ORDERS:
            name = f"long_{n}_{o}"
            doc = files[name]
            if files[f"{name}.result"].get("rc") != 0 or not doc.get("complete"):
                bad.append(f"{name} did not finish")
                continue
            if (doc.get("args") or {}).get("workload") != workload:
                bad.append(f"{name} served another workload")
            for server in SERVERS:
                cell = cell_of(doc, server)
                runs = cell.get("runs") or []
                if len(runs) != RUNS:
                    bad.append(f"{name} {server}: {len(runs)} runs")
                for why in launch_faults(server, cell):
                    bad.append(f"{name} {server}: {why}")
                for r in runs:
                    bad += [f"{name} {server}: {w}" for w in run_faults(n, r)]
            ours, theirs = (cell_of(doc, x).get("runs") or [] for x in (OURS, PLAIN))
            same = same_first_text(ours, theirs)
            if same < TEXT_FLOOR:
                bad.append(f"{name}: {same} prompts share a text with vLLM")
    return bad


def side(runs: list[dict]) -> dict:
    tps = [r["tokens_per_s"] for r in runs]
    clocks = [g["sm_mhz_mean"] for r in runs if (g := r.get("gpu_during"))]
    return {
        "tok_s": statistics.fmean(tps),
        "min": min(tps),
        "max": max(tps),
        "tpot_ms": statistics.fmean(r["tpot_p50_ms"] for r in runs),
        "ttft_ms": statistics.fmean(r["ttft_p50_ms"] for r in runs),
        "sm_mhz": statistics.fmean(clocks) if clocks else None,
    }


def same_first_text(a: list[dict], b: list[dict]) -> int:
    """Prompts for which some run of a and some run of b gave one same text. A
    sample without a text hash matches nothing."""
    got = []
    for runs in (a, b):
        m: dict = {}
        for r in runs:
            for x in r.get("samples") or []:
                if x.get("text_sha"):
                    m.setdefault(x["prompt_id"], set()).add(x["text_sha"])
        got.append(m)
    return sum(bool(got[0][k] & got[1].get(k, set())) for k in got[0])


def score_cell(doc: dict) -> dict:
    runs = {s: cell_of(doc, s)["runs"] for s in SERVERS}
    s = {k: side(v) for k, v in runs.items()}
    best = max((PLAIN, TUNED), key=lambda k: s[k]["tok_s"])
    return {
        "nanoserve": s[OURS],
        "vllm": s[PLAIN],
        "vllm_tuned": s[TUNED],
        "opponent": "vllm_tuned" if best == TUNED else "vllm",
        "ratio": s[OURS]["tok_s"] / s[best]["tok_s"],
        "ahead": s[OURS]["min"] > max(s[PLAIN]["max"], s[TUNED]["max"]),
        "tpot_best_vllm_ms": min(s[PLAIN]["tpot_ms"], s[TUNED]["tpot_ms"]),
        "same_text_with_vllm": same_first_text(runs[OURS], runs[PLAIN]),
        "same_text_vllm_tuned": same_first_text(runs[TUNED], runs[PLAIN]),
        "prompts": len(WORKLOADS["shared-prefix"]),
    }


def growth(cells: dict, order: str) -> dict:
    """Median time a token at the longest prefix less that at the shortest."""
    a, b = cells["300"][order], cells["1500"][order]
    return {
        "nanoserve_ms": b["nanoserve"]["tpot_ms"] - a["nanoserve"]["tpot_ms"],
        "vllm_ms": b["tpot_best_vllm_ms"] - a["tpot_best_vllm_ms"],
    }


def score(files: dict, sha: str) -> dict:
    bad = faults(files, sha)
    if bad:
        return {"verdict": "void", "items": {"1_complete": False}, "faults": bad}
    cells = {
        n: {o: score_cell(files[f"long_{n}_{o}"]) for o in ORDERS} for n in LENGTHS
    }
    ratios = {n: [cells[n][o]["ratio"] for o in ORDERS] for n in LENGTHS}
    grow = {o: growth(cells, o) for o in ORDERS}
    items = {
        "1_complete": True,
        "2_primary": all(
            cells[PRIMARY][o]["ratio"] >= TARGET and cells[PRIMARY][o]["ahead"]
            for o in ORDERS
        ),
        "3_at_800": all(BANDS["800"][0] <= r <= BANDS["800"][1] for r in ratios["800"]),
        "4_at_300": all(BANDS["300"][0] <= r <= BANDS["300"][1] for r in ratios["300"]),
        "5_longer_is_wider": all(
            cells["300"][o]["ratio"]
            < cells["800"][o]["ratio"]
            < cells["1500"][o]["ratio"]
            for o in ORDERS
        ),
        "6_growth": all(
            g["nanoserve_ms"] > 0 and g["vllm_ms"] >= GROWTH * g["nanoserve_ms"]
            for g in grow.values()
        ),
    }
    return {
        "verdict": "met" if items["2_primary"] else "missed",
        "target": TARGET,
        "primary": PRIMARY,
        "items": items,
        "items_held": sum(items.values()),
        "faults": [],
        "growth": grow,
        "cells": cells,
    }


def names() -> list[str]:
    cells = [f"long_{n}_{o}" for n in LENGTHS for o in ORDERS]
    return ["setup.result", "cuda.result", *cells, *(f"{c}.result" for c in cells)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out_dir")
    p.add_argument("--sha", required=True, help="the pinned commit, 40 hex")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    res = score({n: load(a.out_dir, n) for n in names()}, a.sha) | {"sha": a.sha}
    text = json.dumps(res, indent=1)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
