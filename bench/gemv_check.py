"""Served output and tok/s with the decode GEMM changes off and on.

For each batch size, the same chat-templated prompts (greedy, EOS ignored)
go through the real engine (default paged_fused_graph) built with each
variant of server/decode_gemm.py: off, merged q/k/v + gate/up, and merged
plus the skinny-GEMM table. A fresh engine per run (merging changes the
weights a captured graph points at, so variants never share a model at
once); runs interleaved off, merge, merge_gemv, off, ... so clock drift
hits every variant. Reports, per variant against off: rows whose tokens are
identical, the first position any row diverges, and end-to-end tok/s
(mean, min-max). --compiled-batch also checks the compiled graph engine's
tokens per variant at one batch (one run each; it compiles per bucket).

    python -m bench.gemv_check --batch 8 32 --gemv-table results/gemv_dispatch_t4.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import threading
import time

import torch

from bench.spec_draft_study import PROMPTS, environment, render
from bench.stepprof import VARIANTS


def _prompts(tok, n):
    flat = [p for g in PROMPTS.values() for p in g]
    return [render(tok, flat[i % len(flat)]) for i in range(n)]


def serve(runner, engine: str, prompts, max_tokens: int, merge, table) -> dict:
    """Build the engine with one variant, serve every prompt at once,
    return tokens per row, tok/s and the build time."""
    from server.engine import ENGINES
    from server.request import Request, SamplingParams

    done: list = []
    all_done = threading.Event()

    def fin(r):
        done.append(r)
        if len(done) == len(prompts):
            all_done.set()

    import gc

    gc.collect()  # the previous variant's engine and graphs
    torch.cuda.empty_cache()
    per = (max(map(len, prompts)) + max_tokens) // 16 + 2
    t0 = time.perf_counter()
    eng = ENGINES[engine](
        runner,
        on_finish=fin,
        max_batch=len(prompts),
        num_blocks=per * len(prompts) + 16,
        merge_proj=merge,
        gemv=table if table else False,
    )
    build = time.perf_counter() - t0
    report = eng.decode_gemm.report()
    eng.start()
    try:
        reqs = [
            Request(
                i,
                "",
                SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True),
                prompt_ids=list(p),
            )
            for i, p in enumerate(prompts)
        ]
        runner.sync()
        t0 = time.perf_counter()
        for r in reqs:
            eng.submit(r)
        if not all_done.wait(timeout=600):
            raise RuntimeError(f"{engine}: {len(done)}/{len(prompts)} finished")
        runner.sync()
        wall = time.perf_counter() - t0
    finally:
        eng.stop()  # also undoes the variant
    toks = [r.output_tokens for r in reqs]
    return {
        "tokens": toks,
        "tok_s": sum(map(len, toks)) / wall,
        "build_s": build,
        "decode_gemm": report,
    }


def _first_divergence(a, b):
    first = None
    for x, y in zip(a, b):
        for i, (u, v) in enumerate(zip(x, y)):
            if u != v:
                first = i if first is None else min(first, i)
                break
    return first


def _agree(base, other) -> dict:
    return {
        "rows": len(base),
        "rows_token_exact": sum(x == y for x, y in zip(base, other)),
        "first_divergence": _first_divergence(base, other),
        "tokens_equal_frac": sum(
            u == v for x, y in zip(base, other) for u, v in zip(x, y)
        )
        / max(1, sum(len(x) for x in base)),
    }


def _spread(v):
    return {"mean": statistics.fmean(v), "min": min(v), "max": max(v), "runs": v}


def check(runner, engine, B, a, table, variants, runs) -> dict:
    prompts = _prompts(runner.tokenizer, B)
    toks, tps, builds, reports = {}, {v: [] for v in variants}, {}, {}
    for v in variants:  # warm-up: JIT and allocator, not timed
        merge, gemv = VARIANTS[v]
        serve(runner, engine, prompts, 8, merge, table if gemv else None)
    for _ in range(runs):
        for v in variants:
            merge, gemv = VARIANTS[v]
            out = serve(
                runner, engine, prompts, a.max_tokens, merge, table if gemv else None
            )
            toks.setdefault(v, out["tokens"])
            if out["tokens"] != toks[v]:
                print(f"  [{engine} B={B} {v}] run-to-run token change", flush=True)
            tps[v].append(out["tok_s"])
            builds[v] = out["build_s"]
            reports[v] = out["decode_gemm"]
    row = {"engine": engine, "batch": B, "runs": runs, "variants": {}}
    for v in variants:
        row["variants"][v] = {
            "tok_s": _spread(tps[v]),
            "build_s": builds[v],
            "decode_gemm": reports[v],
            "vs_off": _agree(toks["off"], toks[v]) if "off" in toks else None,
        }
        if v != "off" and "off" in tps:
            row["variants"][v]["speedup_mean"] = statistics.fmean(
                tps[v]
            ) / statistics.fmean(tps["off"])
            row["variants"][v]["ranges_overlap"] = min(tps[v]) <= max(
                tps["off"]
            ) and min(tps["off"]) <= max(tps[v])
    return row


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--engine", default="paged_fused_graph")
    p.add_argument("--batch", type=int, nargs="+", default=[8, 32])
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument(
        "--variants",
        nargs="+",
        default=["off", "merge", "merge_gemv"],
        choices=list(VARIANTS),
    )
    p.add_argument("--gemv-table", default=None)
    p.add_argument("--compiled-batch", type=int, default=0)
    p.add_argument("--label", default=None)
    a = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA only")
    from server.kernels.skinny_gemm import load_table
    from server.model import ModelRunner

    runner = ModelRunner(a.model, device="cuda", dtype=torch.float16)
    runner.warmup()
    table = None
    if a.gemv_table:
        table = load_table(a.gemv_table, torch.cuda.get_device_name(0))
        print(f"gemv table: {len(table)} kernel cells", flush=True)
    variants = [v for v in a.variants if table or not VARIANTS[v][1]]
    rows = []
    for B in a.batch:
        row = check(runner, a.engine, B, a, table, variants, a.runs)
        rows.append(row)
        for v, d in row["variants"].items():
            agree = d["vs_off"]
            print(
                f"{a.engine} B={B} {v}: {d['tok_s']['mean']:.1f} "
                f"({d['tok_s']['min']:.1f}-{d['tok_s']['max']:.1f}) tok/s"
                + (
                    f", {agree['rows_token_exact']}/{agree['rows']} rows exact vs off "
                    f"(first divergence {agree['first_divergence']})"
                    if agree and v != "off"
                    else ""
                ),
                flush=True,
            )
    if a.compiled_batch:
        row = check(
            runner,
            "paged_fused_graph_compiled",
            a.compiled_batch,
            a,
            table,
            variants,
            1,
        )
        rows.append(row)
        for v, d in row["variants"].items():
            agree = d["vs_off"]
            print(
                f"compiled B={a.compiled_batch} {v}: {agree['rows_token_exact']}/"
                f"{agree['rows']} rows exact vs off (first divergence "
                f"{agree['first_divergence']}), build {d['build_s']:.0f}s",
                flush=True,
            )
    out = f"results/gemv_check{'_' + a.label if a.label else ''}.json"
    os.makedirs("results", exist_ok=True)
    with open(out, "w") as f:
        json.dump(
            {
                "env": environment(a),
                "args": vars(a),
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(0),
                "results": rows,
            },
            f,
            indent=2,
        )
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
