"""The compiled graph engine against the plain graph engine on one GPU:
greedy agreement, decode tok/s and capture time.

Builds two fused paged states over the same model and prompts: CUDA graphs
captured over eager layers (paged_fused_graph) and over inductor-compiled
layers (paged_fused_graph_compiled; kernels/graph_step.compiled_layers).
Runs the same chat-templated prompts, greedy, EOS ignored, through each:
one warm-up, then --runs timed runs per path, interleaved (A B A B ...) so
clock drift hits both. Reports rows whose tokens are identical, the first
position any row diverges, tok/s mean and min-max per path, and how long
each state took to build (the compiled one compiles per batch bucket).
Writes results/graph_compile_check[_label].json.

    python -m bench.graph_compile_check --batch 8 32 --label t4
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

from bench.spec_draft_study import PROMPTS, environment, render


def _prompts(tok, n):
    flat = [p for g in PROMPTS.values() for p in g]
    return [render(tok, flat[i % len(flat)]) for i in range(n)]


def _state(runner, prompts, max_tokens, compiled):
    from server.engine import graph_buckets_for
    from server.paged_exec import PagedBatchState

    per = (max(map(len, prompts)) + max_tokens) // 16 + 2
    t0 = time.perf_counter()
    st = PagedBatchState(
        runner,
        num_blocks=per * len(prompts) + 8,
        fused=True,
        graphs=True,
        graph_buckets=graph_buckets_for(len(prompts)),
        graph_compile=compiled,
    )
    return st, time.perf_counter() - t0


def _run(runner, st, prompts, max_tokens):
    from server.request import Request, SamplingParams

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
    st.add(reqs)
    while st.size:
        done = sorted(st.step())
        if done:
            st.evict(done)
    runner.sync()
    wall = time.perf_counter() - t0
    return [r.output_tokens for r in reqs], sum(
        len(r.output_tokens) for r in reqs
    ) / wall


def _spread(v):
    return {"mean": statistics.fmean(v), "min": min(v), "max": max(v), "runs": v}


def _first_divergence(a, b):
    first = None
    for x, y in zip(a, b):
        for i, (u, v) in enumerate(zip(x, y)):
            if u != v:
                first = i if first is None else min(first, i)
                break
    return first


def check(runner, B, a) -> dict:
    prompts = _prompts(runner.tokenizer, B)
    graph, t_graph = _state(runner, prompts, a.max_tokens, compiled=False)
    comp, t_comp = _state(runner, prompts, a.max_tokens, compiled=True)
    for st in (graph, comp):
        _run(runner, st, prompts, 8)
    outs, tps = {"graph": None, "compiled": None}, {"graph": [], "compiled": []}
    for _ in range(a.runs):
        for name, st in (("graph", graph), ("compiled", comp)):
            toks, t = _run(runner, st, prompts, a.max_tokens)
            outs[name] = outs[name] or toks
            tps[name].append(t)
    g, c = outs["graph"], outs["compiled"]
    return {
        "batch": B,
        "rows": len(g),
        "rows_token_exact": sum(x == y for x, y in zip(g, c)),
        "first_divergence": _first_divergence(g, c),
        "build_s": {"graph": t_graph, "compiled": t_comp},
        "graph_tok_s": _spread(tps["graph"]),
        "compiled_tok_s": _spread(tps["compiled"]),
        "speedup": statistics.fmean(tps["compiled"]) / statistics.fmean(tps["graph"]),
        "ranges_overlap": min(tps["compiled"]) <= max(tps["graph"])
        and min(tps["graph"]) <= max(tps["compiled"]),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--batch", type=int, nargs="+", default=[8, 32])
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--runs", type=int, default=5, help="timed runs per path")
    p.add_argument("--label", default=None)
    a = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA only: graphs are captured on a CUDA device")

    from server.kernels import paged_attention_triton as pat
    from server.model import ModelRunner

    r = ModelRunner(a.model, device="cuda", dtype=torch.float16)
    pat.use_triton_attention(r.model)
    pat.warm_decode_kernels(r.model, block_size=16)
    rows = []
    for B in a.batch:
        row = check(r, B, a)
        rows.append(row)
        print(
            f"B={B}: {row['rows_token_exact']}/{row['rows']} rows exact "
            f"(first divergence {row['first_divergence']}), "
            f"graph {row['graph_tok_s']['mean']:.1f} -> compiled "
            f"{row['compiled_tok_s']['mean']:.1f} tok/s ({row['speedup']:.3f}x), "
            f"build {row['build_s']['graph']:.0f}s / {row['build_s']['compiled']:.0f}s",
            flush=True,
        )
    out = f"results/graph_compile_check{'_' + a.label if a.label else ''}.json"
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
