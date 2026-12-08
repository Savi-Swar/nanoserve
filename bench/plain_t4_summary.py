"""The vLLM rerun with plain greedy, summarised from its committed results.

Until 2026-12-08 bench.compare started vLLM without ``--generation-config
vllm``, so on Qwen2.5-1.5B-Instruct vLLM decoded with the model's repetition
penalty of 1.1 while nanoserve decoded plain greedy. One Modal T4 session at
6ce6717 (vLLM 0.34.0) measured the comparisons again with the flag, and the
old launch (``vllm_genconfig``) beside it, in both server orders:

- results/plain_t4_short_{vllm,nanoserve}_first.json: short prompts, c 1/8/32,
  3 runs: vllm, vllm_genconfig, nanoserve. The vLLM-first part hit its time
  cap before nanoserve's concurrency-32 cell.
- results/plain_t4_shared_{vllm,nanoserve}_first.json: shared-prefix, c 8/32,
  3 runs: vllm, nanoserve, nanoserve with its prefix cache.
- results/plain_t4_parity_{vllm,nanoserve}_first.json: grounded-edit, c 1/4,
  6 runs: vLLM with n-gram speculation, spec_graph with earliest2-6.

Text checks use results/served_text_probe.json, whose short-workload rows
hold the hash of each prompt's plain and penalised greedy text from a CPU
fp32 loop.

    python -m bench.plain_t4_summary
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKLOADS = ("short", "shared", "parity")
ORDERS = ("vllm_first", "nanoserve_first")
NAMES = {
    "vllm/cuda": "vllm",
    "vllm/cuda+genconfig": "vllm_genconfig",
    "vllm/cuda+ngram": "vllm_ngram",
    "nanoserve/paged_fused_graph_compiled": "nanoserve",
    "nanoserve/paged_fused_graph_compiled+prefix": "nanoserve_prefix",
    "nanoserve/spec_graph+earliest2-6": "nanoserve_spec",
}
# the server each workload's ratios are taken against, and the servers
# compared with it
REFERENCE = {"short": "vllm", "shared": "vllm", "parity": "vllm_ngram"}
OTHERS = {
    "short": ("nanoserve", "vllm_genconfig"),
    "shared": ("nanoserve_prefix", "nanoserve"),
    "parity": ("nanoserve_spec",),
}


def _load(path: str) -> dict:
    with open(os.path.join(ROOT, path)) as f:
        return json.load(f)


def path(workload: str, order: str) -> str:
    return f"results/plain_t4_{workload}_{order}.json"


def name(server: str) -> str:
    return NAMES.get(server, server)


def cells(d: dict) -> dict[tuple[str, int], dict]:
    """(short server name, concurrency) -> cell, for cells with runs."""
    return {
        (name(c["server"]), c["concurrency"]): c for c in d["cells"] if c.get("runs")
    }


def stats(cell: dict) -> dict:
    runs = cell["runs"]
    tps = [r["tokens_per_s"] for r in runs]
    mean = statistics.fmean(tps)
    temps = [(r.get("gpu") or {}).get("temp_c") for r in runs]
    return {
        "runs": len(runs),
        "mean": mean,
        "min": min(tps),
        "max": max(tps),
        "spread_pct": 100 * (max(tps) - min(tps)) / mean,
        "first_run": tps[0],
        "last_run": tps[-1],
        "later_mean": statistics.fmean(tps[1:]) if len(tps) > 1 else None,
        "ttft_p50_ms": statistics.fmean(r["ttft_p50_ms"] for r in runs),
        "tpot_p50_ms": statistics.fmean(r["tpot_p50_ms"] for r in runs),
        "ttft_p50_ms_first_run": runs[0]["ttft_p50_ms"],
        "ttft_p50_ms_later": statistics.fmean(r["ttft_p50_ms"] for r in runs[1:])
        if len(runs) > 1
        else None,
        "errors": sum(r["errors"] for r in runs),
        # the harness reads the GPU before each run, at idle: the clock
        # there says nothing about throttling during the run
        "sm_mhz": sorted({(r.get("gpu") or {}).get("sm_mhz") for r in runs}),
        "temp_c_first": temps[0],
        "temp_c_max": max((t for t in temps if t is not None), default=None),
    }


def apart(a: dict, b: dict) -> bool:
    """Min-max ranges that do not overlap, bench.compare's noise rule."""
    return a["min"] > b["max"] or b["min"] > a["max"]


def missing(d: dict) -> list[list]:
    """Cells the session asked for that hold no runs. bench.compare's
    server names are the short names above."""
    have = cells(d)
    return [
        [s, c]
        for s in d["args"]["servers"]
        for c in d["args"]["concurrency"]
        if (s, c) not in have
    ]


def texts(cell: dict) -> dict[int, set]:
    by: dict[int, set] = {}
    for r in cell["runs"]:
        for s in r["samples"]:
            if not s.get("error"):
                by.setdefault(s["prompt_id"], set()).add(s["text_sha"])
    return by


def same_text(a: dict, b: dict) -> dict:
    """Prompts where each server returned one text in every run, and of
    those, how many are the same text."""
    ta, tb = texts(a), texts(b)
    both = [p for p in ta if p in tb and len(ta[p]) == 1 and len(tb[p]) == 1]
    return {"stable_both": len(both), "equal": sum(ta[p] == tb[p] for p in both)}


def probe_match(cell: dict, rows: list[dict]) -> dict:
    """Against the CPU fp32 loop's plain and penalised texts: on how many
    prompts every run of this cell returned exactly that text."""
    plain = {r["prompt_id"]: r["plain_sha"] for r in rows}
    pen = {r["prompt_id"]: r["penalty_sha"] for r in rows}
    t = texts(cell)
    is_plain = sorted(p for p in t if t[p] == {plain.get(p)})
    is_pen = sorted(p for p in t if t[p] == {pen.get(p)})
    return {
        "prompts": len(t),
        "plain": len(is_plain),
        "penalty": len(is_pen),
        "neither": sorted(set(t) - set(is_plain) - set(is_pen)),
    }


def build() -> dict:
    data = {(w, o): _load(path(w, o)) for w in WORKLOADS for o in ORDERS}
    env = data[("parity", "vllm_first")]["environment"]
    out: dict = {
        "files": {f"{w}_{o}": path(w, o) for w, o in data},
        "session": {
            "git": env["git"],
            "vllm": env["vllm"],
            "torch": env["torch"],
            "gpu": env["gpu"],
            "platform": env["platform"],
            "dates": {
                f"{w}_{o}": d["environment"]["date"] for (w, o), d in data.items()
            },
        },
        "missing": {f"{w}_{o}": missing(d) for (w, o), d in data.items()},
        "cells": {},
        "vs_reference": {},
        "same_text": {},
        "stable_prompts": {},
    }
    for (w, o), d in data.items():
        cs = cells(d)
        out["cells"].setdefault(w, {})[o] = {
            s: {str(c): stats(cell) for (s2, c), cell in sorted(cs.items()) if s2 == s}
            for s in sorted({s for s, _ in cs})
        }
        out["stable_prompts"].setdefault(w, {})[o] = {
            s: {
                str(c): sum(len(v) == 1 for v in texts(cell).values())
                for (s2, c), cell in sorted(cs.items())
                if s2 == s
            }
            for s in sorted({s for s, _ in cs})
        }
        ref = REFERENCE[w]
        for s in OTHERS[w]:
            for (s2, c), cell in sorted(cs.items()):
                if s2 != s or (ref, c) not in cs:
                    continue
                a, b = stats(cell), stats(cs[(ref, c)])
                out["vs_reference"].setdefault(w, {}).setdefault(s, {}).setdefault(
                    str(c), {}
                )[o] = {"ratio": a["mean"] / b["mean"], "apart": apart(a, b)}
                out["same_text"].setdefault(w, {}).setdefault(s, {}).setdefault(
                    str(c), {}
                )[o] = same_text(cell, cs[(ref, c)])
    # both orders pooled: every run of both files, where both have the cell
    for w, by_s in out["vs_reference"].items():
        for s, by_c in by_s.items():
            for c, by_o in by_c.items():
                if len(by_o) < len(ORDERS):
                    continue
                runs = {
                    k: [
                        r["tokens_per_s"]
                        for o in ORDERS
                        for r in cells(data[(w, o)])[(k, int(c))]["runs"]
                    ]
                    for k in (s, REFERENCE[w])
                }
                by_o["pooled"] = {
                    "ratio": statistics.fmean(runs[s])
                    / statistics.fmean(runs[REFERENCE[w]])
                }
    # what the repetition penalty cost vLLM: vllm_genconfig against vllm
    pen = out["vs_reference"]["short"]["vllm_genconfig"]
    out["penalty_cost_pct"] = {
        c: {o: 100 * (1 - v["ratio"]) for o, v in by_o.items() if o in ORDERS}
        for c, by_o in pen.items()
    }
    # in each parity order, which server's concurrency-1 mean is higher
    out["parity_c1_ahead"] = {
        o: max(
            ("vllm_ngram", "nanoserve_spec"),
            key=lambda s: out["cells"]["parity"][o][s]["1"]["mean"],
        )
        for o in ORDERS
    }
    probe = _load("results/served_text_probe.json")
    rows = next(c["rows"] for c in probe["cases"] if c["workload"] == "short")
    out["probe_c1"] = {
        o: {
            s: probe_match(cell, rows)
            for (s, c), cell in sorted(cells(data[("short", o)]).items())
            if c == 1
        }
        for o in ORDERS
    }
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/plain_t4_summary.json")
    args = ap.parse_args(argv)
    out = build()
    with open(os.path.join(ROOT, args.out), "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    for w in WORKLOADS:
        for s, by_c in out["vs_reference"].get(w, {}).items():
            for c, by_o in by_c.items():
                line = ", ".join(
                    f"{o} {v['ratio']:.3f}{'' if v.get('apart', True) else ' (overlap)'}"
                    for o, v in by_o.items()
                )
                print(f"{w} {s} c{c} vs {REFERENCE[w]}: {line}")
    print("missing:", {k: v for k, v in out["missing"].items() if v})
    print("wrote", args.out)


if __name__ == "__main__":
    main()
