"""The Metal paged decode kernel on Apple Silicon: exactness and speed.

Three decode-attention paths over the same paged KV pool, same model, same
prompts, greedy, EOS ignored:

    paged         gather every sequence's KV into a padded batch, then SDPA
                  (the README's nanoserve/paged engine)
    fused_gather  the fused engine's handle path with the Metal kernel off
                  (NANOSERVE_METAL=0): per-layer slot gather + SDPA
    fused_metal   the fused engine with server/kernels/paged_attention_metal

Per batch size B, each run admits B chat-templated prompts as one batch and
decodes --max-tokens per row; the path order rotates between runs. Reported:
output tokens/s mean and min-max per path, and greedy agreement of each path
with `paged` (fraction of rows whose tokens are identical, plus the first
position where any row diverges). MPS fp16 reorders the softmax sums between
paths, so agreement below 1.0 is a finding to report, not a crash.

    uv run python -m bench.metal_study --device mps --batches 1 8 32 --runs 5
    uv run python -m bench.metal_study --model Qwen/Qwen2.5-0.5B-Instruct \\
        --batches 1 4 --runs 1 --max-tokens 16 --label smoke
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

from bench.spec_draft_study import PROMPTS, environment, render

PATHS = ("paged", "fused_gather", "fused_metal")


def run_path(runner, path: str, prompts: list[list[int]], max_tokens: int):
    from server.kernels import paged_attention_metal as pm
    from server.kernels import paged_attention_triton as pat
    from server.paged_exec import PagedBatchState
    from server.request import Request, SamplingParams

    fused = path != "paged"
    prev = None
    if fused:
        prev = pat.use_triton_attention(runner.model)
        pat.METAL_PAGED = path == "fused_metal"
    try:
        per_seq = (max(map(len, prompts)) + max_tokens) // 16 + 2
        state = PagedBatchState(
            runner, num_blocks=per_seq * len(prompts) + 8, block_size=16, fused=fused
        )
        reqs = [
            Request(
                i,
                "",
                SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True),
                prompt_ids=list(p),
            )
            for i, p in enumerate(prompts)
        ]
        calls0 = pm.CALLS
        runner.sync()
        t0 = time.perf_counter()
        state.add(reqs)
        while state.size:
            done = sorted(state.step())
            if done:
                state.evict(done)
        runner.sync()
        wall = time.perf_counter() - t0
        if path == "fused_metal" and runner.model.device.type == "mps":
            # every decode step must have gone through the kernel, every layer
            assert pm.CALLS > calls0, "fused_metal never reached the Metal kernel"
    finally:
        if fused:
            pat.restore_attention(runner.model, prev)
            pat.METAL_PAGED = os.environ.get("NANOSERVE_METAL", "1") != "0"
    outs = [r.output_tokens for r in reqs]
    return outs, sum(map(len, outs)) / wall


def agreement(ref: list[list[int]], got: list[list[int]]) -> tuple[float, int | None]:
    same = sum(a == b for a, b in zip(ref, got))
    first = None
    for a, b in zip(ref, got):
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                first = i if first is None else min(first, i)
                break
    return same / len(ref), first


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32])
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--label", default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    from server.model import ModelRunner

    runner = ModelRunner(a.model, device=a.device)
    if not str(runner.device).startswith("mps"):
        print("note: not on MPS, fused_metal falls back to the gather path")
    tok = runner.tokenizer
    flat = [p for g in PROMPTS.values() for p in g]
    env = environment(a)
    env.update(model=a.model, device=str(runner.device), torch=torch.__version__)
    env["dtype"] = str(runner.dtype)

    # warm every path once (shader compile, MPS graph caches)
    warm = [render(tok, flat[0])]
    for path in PATHS:
        run_path(runner, path, warm, 4)

    cells = []
    from bench.quiet import gate

    gates = env.setdefault("row_gates", [])
    for B in a.batches:
        prompts = [render(tok, flat[i % len(flat)]) for i in range(B)]
        tps = {p: [] for p in PATHS}
        agree = {p: [] for p in PATHS}
        first_div = {p: None for p in PATHS}
        for run in range(a.runs):
            order = PATHS[run % 3 :] + PATHS[: run % 3]
            outs = {}
            for path in order:
                gates.append(
                    {"B": B, "run": run, "path": path, **gate(f"B={B} {path}")}
                )
                outs[path], t = run_path(runner, path, prompts, a.max_tokens)
                tps[path].append(t)
            for path in PATHS:
                frac, first = agreement(outs["paged"], outs[path])
                agree[path].append(frac)
                if first is not None:
                    prev = first_div[path]
                    first_div[path] = first if prev is None else min(prev, first)
            line = "  ".join(f"{p} {tps[p][-1]:7.1f}" for p in PATHS)
            print(
                f"B={B:>3} run {run}: {line} tok/s  agree {agree['fused_metal'][-1]:.2f}"
            )
        cell = {"batch": B, "paths": {}}
        for p in PATHS:
            cell["paths"][p] = {
                "tok_s": tps[p],
                "mean": statistics.mean(tps[p]),
                "min": min(tps[p]),
                "max": max(tps[p]),
                "agree_with_paged": min(agree[p]),
                "first_divergence": first_div[p],
            }
        cells.append(cell)

    from bench.compare import foreign_processes

    env["load_avg_end"] = os.getloadavg()
    env["foreign_cpu_end"], env["foreign_mem_end"] = foreign_processes()
    out = {"env": env, "args": vars(a), "cells": cells}
    name = "metal_study" + (f"_{a.label}" if a.label else "")
    path = os.path.join(os.path.dirname(__file__), "..", "results", f"{name}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print()
    print("| B | path | tok/s mean (min–max) | vs paged | rows token-exact vs paged |")
    print("|---|---|---|---|---|")
    for c in cells:
        base = c["paths"]["paged"]
        for p in PATHS:
            s = c["paths"][p]
            overlap = not (s["min"] > base["max"] or s["max"] < base["min"])
            rel = "baseline" if p == "paged" else f"{s['mean'] / base['mean']:.2f}x"
            if p != "paged" and overlap:
                rel += " (within noise)"
            print(
                f"| {c['batch']} | {p} | {s['mean']:.1f} ({s['min']:.1f}–{s['max']:.1f}) "
                f"| {rel} | {s['agree_with_paged']:.2f} |"
            )
    print(f"\nwrote {os.path.normpath(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
