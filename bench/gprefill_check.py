"""The captured prefill (NANOSERVE_GRAPH_PREFILL, server/kernels/graph_prefill.py)
on a GPU: token agreement with the eager prefill and the prefill time.

For each batch size it builds two paged_fused_graph_compiled states on the
same model, one with the captured prefill and one without, and for each
workload (bench.compare's prompts, encoded as the server encodes them):

- times the admission of the batch (state.add: the prefill forward, the
  first token and the pool write, synced), `--repeats` times after one
  warm admission, evicting in between;
- then decodes `--max-tokens` greedy tokens on both and reports how many
  rows equal the eager state's tokens and, for rows that differ, the first
  differing index. The bucket pads to a longer length than the eager path,
  so fp16 rounding can differ. For each differing row it records the two
  tokens and their fp16 logit gap from a plain one-row forward over the
  prompt and the shared tokens (bench.spec_check.logit_margin): a flip
  on a near tie reads as a gap of a few hundredths, a bug does not.

Also records the capture time and how many admissions replayed a graph
(an admission with no bucket runs the eager path and is not the path being
measured).

With --prefix, for each batch size it also checks the prefix cache's
batched hits (server/paged_exec.PagedBatchState._add_prefix) on the
shared-prefix prompts, as served (prefix cache and captured prefill on)
against a state with neither: one request seeds the preamble, then the
batch is admitted at once, every row a hit on the preamble, and decodes
`--max-tokens` greedy tokens (rows equal, cached tokens per row, logit
gaps for divergences); then the admission is timed with the whole prompts
cached, as when bench.compare repeats its prompts. --skip-graph leaves out
the captured-prefill cells.

    python -m bench.gprefill_check --device cuda --batch 1 8 32
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch

from server.request import Request, SamplingParams


def _reqs(ids, max_tokens):
    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True)
    return [Request(i, "", sp, prompt_ids=list(x)) for i, x in enumerate(ids)]


def _admit_ms(state, ids, sync, repeats: int) -> list[float]:
    """Admission time of the whole batch (ms), warm, `repeats` times."""
    out = []
    for i in range(repeats + 1):
        reqs = _reqs(ids, 1)
        sync()
        t = time.perf_counter()
        state.add(reqs)
        sync()
        if i:  # the first admission is a warmup
            out.append(1e3 * (time.perf_counter() - t))
        state.evict(list(range(state.size)))
    return out


def _decode(state, ids, max_tokens: int) -> list[list[int]]:
    reqs = _reqs(ids, max_tokens)
    state.add(reqs)
    while state.any_active:
        state.step()
    toks = [r.output_tokens for r in reqs]
    state.evict(list(range(state.size)))
    return toks


def _prefix_cell(runner, B: int, args, logit_margin) -> dict:
    from bench.compare import SHARED_PREFIX, WORKLOADS
    from server.engine import graph_buckets_for
    from server.paged_exec import PagedBatchState

    prompts = WORKLOADS["shared-prefix"]
    ids = [runner.encode(prompts[i % len(prompts)]) for i in range(B)]
    seed = runner.encode(SHARED_PREFIX + "Hello.")
    longest = max(len(x) for x in ids + [seed])
    n_blocks = 2 * B * ((longest + args.max_tokens) // 16 + 3) + 64
    st = {}
    for tag, flag, pc in (("ref", "0", False), ("served", "1", True)):
        os.environ["NANOSERVE_GRAPH_PREFILL"] = flag
        st[tag] = PagedBatchState(
            runner,
            num_blocks=n_blocks,
            block_size=16,
            fused=True,
            graphs=True,
            graph_buckets=graph_buckets_for(B),
            graph_compile=True,
            prefix_cache=pc,
        )
    os.environ.pop("NANOSERVE_GRAPH_PREFILL", None)
    s = st["served"]
    s.add(_reqs([seed], 1))
    while s.any_active:
        s.step()
    s.evict(list(range(s.size)))
    reqs = _reqs(ids, args.max_tokens)
    s.add(reqs)
    while s.any_active:
        s.step()
    got = [r.output_tokens for r in reqs]
    cached = [r.cached_tokens for r in reqs]
    s.evict(list(range(s.size)))
    want = _decode(st["ref"], ids, args.max_tokens)
    cell = {
        "batch": B,
        "workload": "shared-prefix",
        "check": "prefix",
        "prompt_tokens": [len(x) for x in ids],
        "cached_tokens": cached,
        "rows_equal": sum(a == b for a, b in zip(got, want)),
        "first_diffs": [],
        "divergences": [],
    }
    for row, (a, b) in enumerate(zip(got, want)):
        d = first_diff(a, b)
        if d is None:
            continue
        cell["first_diffs"].append(d)
        if d < min(len(a), len(b)):
            with torch.no_grad():
                mg = logit_margin(
                    runner.model, list(ids[row]) + list(b[:d]), [a[d], b[d]]
                )
            cell["divergences"].append(
                {"row": row, "at": d, "served": a[d], "ref": b[d], **mg}
            )
    for tag in ("ref", "served"):
        ms = _admit_ms(st[tag], ids, runner.sync, args.repeats)
        cell[f"{tag}_admit_ms"] = ms
        cell[f"{tag}_admit_ms_median"] = statistics.median(ms)
    print(
        f"B={B} prefix: cached {min(cached)}-{max(cached)} tokens, rows equal "
        f"{cell['rows_equal']}/{B}, admit ref {cell['ref_admit_ms_median']:.1f} ms, "
        f"served {cell['served_admit_ms_median']:.1f} ms"
        + (f", first diffs {cell['first_diffs']}" if cell["first_diffs"] else ""),
        flush=True,
    )
    del st
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cell


def first_diff(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--workloads", nargs="+", default=["short", "shared-prefix"])
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--label", default=None)
    p.add_argument("--prefix", action="store_true")
    p.add_argument("--skip-graph", action="store_true")
    args = p.parse_args(argv)

    from bench.compare import WORKLOADS
    from bench.spec_check import logit_margin
    from bench.stepprof import environment
    from server.engine import graph_buckets_for
    from server.kernels.paged_attention_triton import (
        restore_attention,
        use_triton_attention,
        warm_decode_kernels,
    )
    from server.model import ModelRunner
    from server.paged_exec import PagedBatchState

    runner = ModelRunner(args.model, device=args.device)
    runner.warmup()
    env = environment(argparse.Namespace(model=args.model), runner)
    prev = use_triton_attention(runner.model)
    cells = []
    try:
        warm_decode_kernels(runner.model, block_size=16)
        for B in [] if args.skip_graph else args.batch:
            enc = {
                wl: [
                    runner.encode(WORKLOADS[wl][i % len(WORKLOADS[wl])])
                    for i in range(B)
                ]
                for wl in args.workloads
            }
            longest = max(len(x) for v in enc.values() for x in v)
            n_blocks = B * ((longest + args.max_tokens) // 16 + 3) + 64
            states = {}
            for tag, flag in (("eager", "0"), ("graph", "1")):
                os.environ["NANOSERVE_GRAPH_PREFILL"] = flag
                runner.sync()
                t = time.perf_counter()
                states[tag] = PagedBatchState(
                    runner,
                    num_blocks=n_blocks,
                    block_size=16,
                    fused=True,
                    graphs=True,
                    graph_buckets=graph_buckets_for(B),
                    graph_compile=True,
                )
                runner.sync()
                states[tag + "_build_s"] = time.perf_counter() - t
            os.environ.pop("NANOSERVE_GRAPH_PREFILL", None)
            gp = states["graph"]._graph_prefill
            for wl, ids in enc.items():
                cell = {
                    "batch": B,
                    "workload": wl,
                    "prompt_tokens": [len(x) for x in ids],
                    "bucket": list(gp.bucket_for(B, max(len(x) for x in ids)) or [])
                    if gp is not None
                    else None,
                }
                r0 = gp.replays if gp is not None else 0
                for tag in ("eager", "graph"):
                    ms = _admit_ms(states[tag], ids, runner.sync, args.repeats)
                    cell[f"{tag}_admit_ms"] = ms
                    cell[f"{tag}_admit_ms_median"] = statistics.median(ms)
                cell["graph_replays"] = (gp.replays - r0) if gp is not None else 0
                want = _decode(states["eager"], ids, args.max_tokens)
                got = _decode(states["graph"], ids, args.max_tokens)
                cell["rows_equal"] = sum(a == b for a, b in zip(got, want))
                cell["first_diffs"] = []
                cell["divergences"] = []
                for row, (a, b) in enumerate(zip(got, want)):
                    d = first_diff(a, b)
                    if d is None:
                        continue
                    cell["first_diffs"].append(d)
                    if d < min(len(a), len(b)):
                        prefix = list(ids[row]) + list(b[:d])
                        with torch.no_grad():
                            mg = logit_margin(runner.model, prefix, [a[d], b[d]])
                        cell["divergences"].append(
                            {"row": row, "at": d, "graph": a[d], "eager": b[d], **mg}
                        )
                print(
                    f"B={B} {wl}: bucket {cell['bucket']}, admit eager "
                    f"{cell['eager_admit_ms_median']:.1f} ms, graph "
                    f"{cell['graph_admit_ms_median']:.1f} ms, replays "
                    f"{cell['graph_replays']}, rows equal {cell['rows_equal']}/{B}"
                    + (
                        f", first diffs {cell['first_diffs']}"
                        if cell["first_diffs"]
                        else ""
                    ),
                    flush=True,
                )
                cells.append(cell)
            cells[-1]["build_s"] = {
                "eager": states["eager_build_s"],
                "graph": states["graph_build_s"],
            }
            del states
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if args.prefix:
            for B in args.batch:
                cells.append(_prefix_cell(runner, B, args, logit_margin))
    finally:
        restore_attention(runner.model, prev)

    out = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        f"gprefill_check{'_' + args.label if args.label else ''}.json",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"env": env, "args": vars(args), "cells": cells}, f, indent=1)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
