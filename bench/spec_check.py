"""Token-exactness of the speculative engines on a GPU, on grounded-edit.

Runs the grounded-edit prompts (bench/grounded_edit.py) through three batch
states at once (greedy, fixed max_tokens):

- paged_fused_graph_compiled: the plain graphed decode, the reference;
- spec_cont: prompt-lookup speculation on the eager verify step;
- spec_graph: the same drafts verified as extra rows of the graphed step.

and reports, per state, whether every row's tokens equal the reference's,
plus wall time, verify steps, tokens per step and how many spec_graph steps
replayed a captured graph (a step that fell back to the eager path still
gives the right tokens, but is not the path being measured).

For every row that leaves the reference it also records where, the two
tokens, and their logit gap in fp16 (the serving dtype) and in fp32, from
plain one-row forwards over the shared prefix: a near tie that batch-shape
dependent rounding flips reads as a tiny gap, a bug does not.

    python -m bench.spec_check --device cuda --batch 4 --max-tokens 128
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from server.request import Request, SamplingParams


def _reqs(prompt_ids, n, max_tokens):
    sp = SamplingParams(max_tokens=max_tokens, temperature=0.0, ignore_eos=True)
    return [Request(i, "", sp, prompt_ids=list(prompt_ids[i])) for i in range(n)]


def _run(state, reqs, sync) -> dict:
    sync()
    t = time.perf_counter()
    state.add(reqs)
    steps = 0
    while state.any_active:
        state.step()
        steps += 1
    sync()
    wall = time.perf_counter() - t
    out = {"wall_s": wall, "steps": steps, "tokens": [r.output_tokens for r in reqs]}
    for k in ("forwards", "committed_tokens", "draft_proposed", "draft_accepted"):
        if hasattr(state, k):
            out[k] = getattr(state, k)
    if hasattr(state, "graph_steps"):
        out["graph_steps"] = state.graph_steps
    return out


def first_diff(a: list[int], b: list[int]) -> int | None:
    """Index of the first token where a and b differ (None if equal)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


@torch.no_grad()
def logit_margin(model, prefix: list[int], toks: list[int]) -> dict:
    """Next-token logits after `prefix` from a plain full forward of `model`
    (no cache, one row): the logit of each token in `toks`, the top-2 and
    their gap. Used to tell a near tie flipped by rounding from a bug."""
    dev = next(model.parameters()).device
    logits = model(torch.tensor([prefix], device=dev)).logits[0, -1].float()
    top = torch.topk(logits, 2)
    return {
        "dtype": str(next(model.parameters()).dtype),
        "logits": {int(t): float(logits[t]) for t in toks},
        "top2": [int(i) for i in top.indices],
        "top2_gap": float(top.values[0] - top.values[1]),
    }


def diagnose(runner, ids, cells, model_name: str) -> list[dict]:
    """For every row that left the reference: where, which two tokens, and
    their logit gap in the serving dtype and in fp32 (a second copy of the
    model, on a second GPU when there is one)."""
    rows = []
    for c in cells:
        want = c["paged_fused_graph_compiled"]["tokens"]
        for name in ("spec_cont", "spec_graph"):
            for i, (got, ref) in enumerate(zip(c[name]["tokens"], want)):
                k = first_diff(got, ref)
                if k is None or k >= min(len(got), len(ref)):
                    continue
                rows.append(
                    {
                        "batch": c["batch"],
                        "engine": name,
                        "row": i,
                        "at": k,
                        "ref_token": ref[k],
                        "got_token": got[k],
                        "prefix": list(ids[i]) + ref[:k],
                    }
                )
    if not rows:
        return rows
    from transformers import AutoModelForCausalLM

    for r in rows:
        r["serving"] = logit_margin(
            runner.model, r["prefix"], [r["ref_token"], r["got_token"]]
        )
    dev = "cuda:1" if torch.cuda.device_count() > 1 else "cpu"
    ref32 = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float32
    ).to(dev)
    ref32.eval()
    for r in rows:
        r["fp32"] = logit_margin(ref32, r["prefix"], [r["ref_token"], r["got_token"]])
        r["fp32"]["device"] = dev
        r["prefix_len"] = len(r.pop("prefix"))
        s, f = r["serving"], r["fp32"]
        print(
            f"B={r['batch']} {r['engine']} row {r['row']} leaves the reference at "
            f"token {r['at']}: ref {r['ref_token']} got {r['got_token']}; "
            f"{s['dtype']} logits {s['logits']} (top-2 gap {s['top2_gap']:.4f}), "
            f"fp32 logits {f['logits']} (top-2 {f['top2']}, gap {f['top2_gap']:.4f})",
            flush=True,
        )
    del ref32
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--batch", type=int, nargs="+", default=[1, 4])
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--label", default=None)
    args = p.parse_args(argv)

    from bench.grounded_edit import prompts
    from bench.stepprof import environment
    from server.engine import graph_buckets_for
    from server.kernels.paged_attention_triton import (
        restore_attention,
        use_triton_attention,
        warm_decode_kernels,
    )
    from server.model import ModelRunner
    from server.paged_exec import PagedBatchState
    from server.spec_batched import SpecPagedState
    from server.spec_graph import SpecGraphState

    runner = ModelRunner(args.model, device=args.device)
    runner.warmup()
    ids = [runner.encode(x) for x in prompts()]
    env = environment(argparse.Namespace(model=args.model), runner)
    cells = []
    for B in args.batch:
        n_blocks = B * ((max(len(x) for x in ids[:B]) + args.max_tokens) // 16 + 3) + 64
        cell = {"batch": B, "max_tokens": args.max_tokens}
        # spec_cont first: it runs on the model's own attention
        cell["spec_cont"] = _run(
            SpecPagedState(runner, num_blocks=n_blocks, block_size=16),
            _reqs(ids, B, args.max_tokens),
            runner.sync,
        )
        prev = use_triton_attention(runner.model)
        try:
            warm_decode_kernels(runner.model, block_size=16)
            ref_state = PagedBatchState(
                runner,
                num_blocks=n_blocks,
                block_size=16,
                fused=True,
                graphs=True,
                graph_buckets=graph_buckets_for(B),
                graph_compile=True,
            )
            cell["paged_fused_graph_compiled"] = _run(
                ref_state, _reqs(ids, B, args.max_tokens), runner.sync
            )
            del ref_state
            cell["spec_graph"] = _run(
                SpecGraphState(runner, num_blocks=n_blocks, block_size=16, max_batch=B),
                _reqs(ids, B, args.max_tokens),
                runner.sync,
            )
        finally:
            restore_attention(runner.model, prev)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        want = cell["paged_fused_graph_compiled"]["tokens"]
        for name in ("spec_cont", "spec_graph"):
            got = cell[name]["tokens"]
            cell[name]["rows_equal"] = sum(a == b for a, b in zip(got, want))
            cell[name]["exact"] = got == want
        for name in ("paged_fused_graph_compiled", "spec_cont", "spec_graph"):
            c = cell[name]
            toks = sum(len(t) for t in c["tokens"])
            c["tok_s"] = toks / c["wall_s"]
            print(
                f"B={B} {name}: {c['wall_s']:.2f} s, {c['tok_s']:.1f} tok/s, "
                f"{c['steps']} steps"
                + (
                    f", exact={c['exact']} ({c['rows_equal']}/{B} rows)"
                    if "exact" in c
                    else ""
                )
                + (
                    f", {c['committed_tokens'] / c['forwards']:.2f} tok/step"
                    if c.get("forwards")
                    else ""
                )
                + (f", graph steps {c['graph_steps']}" if "graph_steps" in c else ""),
                flush=True,
            )
        cells.append(cell)

    divergences = diagnose(runner, ids, cells, args.model)

    out = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        f"spec_check{'_' + args.label if args.label else ''}.json",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(
            {
                "environment": env,
                "args": vars(args),
                "cells": cells,
                "divergences": divergences,
            },
            f,
            indent=1,
        )
    print(f"wrote {out}")
    ok = all(c[n]["exact"] for c in cells for n in ("spec_cont", "spec_graph"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
