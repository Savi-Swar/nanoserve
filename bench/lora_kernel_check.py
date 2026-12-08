"""Greedy tokens with the LoRA delta kernel against the two-matmul path.

The kernel (server/kernels/lora_delta.py) keeps a projection's delta in fp32
until one rounding; the path it replaces (bmm, baddbmm) rounds twice in the
model's dtype. In fp16 the two can pick different tokens where two logits
are a rounding apart. This check decodes a batch in which every row is on a
different adapter, once on each path, on the same PagedBatchState settings
bench.lora_study uses, and compares the tokens row by row.

For a row that differs it records where, the two tokens, and their logits
from a plain one-row forward on that row's adapter (no cache; the forward
takes the two-matmul path), so a near tie can be told from a bug. The rule,
the one the prefix-cache check uses: a row passes when it is token-equal, or
when it first differs between that forward's best two tokens and their gap
is at most two fp16 steps at their size.

    python -m bench.lora_kernel_check --device cuda --batch 8 32 --label t4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch


def first_diff(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def fp16_step(v: float) -> float:
    """Distance between neighbouring fp16 values of v's size."""
    return 2.0 ** (math.floor(math.log2(abs(v))) - 10) if v else 2.0**-24


def is_tie(margin: dict, a: int, b: int) -> bool:
    """Do tokens a and b pass the rule: the forward's best two, at most two
    fp16 steps apart?"""
    top = max(margin["logits"].values(), key=abs)
    return {a, b} == set(margin["top2"]) and margin["top2_gap"] <= 2 * fp16_step(top)


def decode(runner, bank, ids, names, n: int, kernel: bool) -> list[list[int]]:
    from server.paged_exec import PagedBatchState
    from server.request import Request, SamplingParams

    bank.kernel = kernel
    reqs = []
    for i, p in enumerate(ids):
        sp = SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True)
        r = Request(i, "", sp, prompt_ids=list(p))
        r.adapter = names[i]
        reqs.append(r)
    per_seq = (max(map(len, ids)) + n) // 16 + 2
    state = PagedBatchState(runner, num_blocks=per_seq * len(ids) + 8)
    state.add(reqs)
    while state.size:
        done = sorted(state.step())
        if done:
            state.evict(done)
    return [list(r.output_tokens) for r in reqs]


def cell(runner, bank, ids, names, n: int) -> dict:
    """One batch on both paths; a margin for every row that differs."""
    from bench.spec_check import logit_margin
    from server.kernels import lora_delta

    want = decode(runner, bank, ids, names, n, kernel=False)
    before = (lora_delta.KERNEL_CALLS, lora_delta.REFERENCE_CALLS)
    got = decode(runner, bank, ids, names, n, kernel=True)
    bank.kernel = False
    diffs = []
    for i, (g, w) in enumerate(zip(got, want)):
        k = first_diff(g, w)
        if k is None:
            continue
        bank.set_rows([bank.slots[names[i]]])
        with torch.no_grad():
            m = logit_margin(runner.model, list(ids[i]) + w[:k], [g[k], w[k]])
        diffs.append(
            {
                "row": i,
                "adapter": names[i],
                "at": k,
                "kernel": g[k],
                "matmul": w[k],
                "margin": m,
                "tie": is_tie(m, g[k], w[k]),
            }
        )
    kl = lora_delta.KERNEL_CALLS - before[0]
    rl = lora_delta.REFERENCE_CALLS - before[1]
    return {
        "batch": len(ids),
        "tokens": n,
        "rows_equal": len(ids) - len(diffs),
        "diffs": diffs,
        "passes": all(d["tie"] for d in diffs),
        "kernel_launches": kl,
        "reference_launches": rl,
        # token equality is only about the kernel if every delta went through it
        "kernel_ran": kl > 0 and rl == 0,
    }


def gate(cells: list[dict]) -> bool:
    """The check for turning the flag on: every batch passes the tie rule
    and took the Triton kernel for every delta (a refused shape falls back
    to the torch reference, which would pass without testing the kernel)."""
    return bool(cells) and all(c["passes"] and c["kernel_ran"] for c in cells)


def verdict(cells: list[dict]) -> dict:
    """The result file's cells and its overall pass (the gate)."""
    return {"cells": cells, "passes": gate(cells)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--batch", type=int, nargs="+", default=[8, 32])
    p.add_argument("--adapters", type=int, default=50)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--label", default=None)
    a = p.parse_args(argv)

    from bench.spec_draft_study import PROMPTS, render
    from bench.stepprof import environment
    from server.lora import LoRABank, random_adapter
    from server.model import ModelRunner

    t0 = time.time()
    runner = ModelRunner(a.model, device=a.device)
    bank = LoRABank(
        runner.model, max_adapters=a.adapters, max_rank=a.rank, kernel=False
    )
    for k in range(a.adapters):
        bank.load(
            f"a{k}",
            random_adapter(
                runner.model, r=a.rank, alpha=2.0 * a.rank, seed=k, std=0.02
            ),
        )
    bank.apply_pending()
    runner.lora = bank
    flat = [q for g in PROMPTS.values() for q in g]
    cells = []
    for B in a.batch:
        ids = [render(runner.tokenizer, flat[i % len(flat)]) for i in range(B)]
        names = [f"a{i % a.adapters}" for i in range(B)]
        cells.append(cell(runner, bank, ids, names, a.max_tokens))
        c = cells[-1]
        print(
            f"batch {B}: {c['rows_equal']}/{B} rows equal, passes {c['passes']}, "
            f"{c['kernel_launches']} kernel launches, "
            f"{c['reference_launches']} reference"
            + ("" if c["kernel_ran"] else " (the kernel did not take every delta)"),
            flush=True,
        )
    res = {
        "env": environment(argparse.Namespace(model=a.model), runner),
        "args": vars(a),
        "dtype": str(runner.dtype),
        "lora_kernel_cfg": bank.cfg,
        **verdict(cells),
        "wall_s": time.time() - t0,
    }
    out = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        f"lora_kernel_check{'_' + a.label if a.label else ''}.json",
    )
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {out}")
    return 0 if res["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
