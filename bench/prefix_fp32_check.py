"""The prefix cache's batched hits against a no-cache state, on CPU in fp32.

bench.gprefill_check --prefix runs this cell on a GPU in fp16: one request
seeds the shared preamble, then a batch of prompts is admitted at once, every
row a hit on the preamble, and the greedy tokens are compared with a state
that has no cache. In fp16 a row can leave the no-cache state where two
tokens' logits round to the same value. This is the same cell in fp32, on
the same prompts (bench.compare's shared-prefix workload) and the fused paged
state without CUDA graphs, so a difference here is the cache and not
rounding.

For a divergence seen on the GPU, --row, --at and --tokens also record the
fp32 logits of the two tokens at that position, from a plain one-row forward
over the prompt and the no-cache tokens before it (bench.spec_check
.logit_margin).

    python -m bench.prefix_fp32_check --batch 8 --row 1 --at 33 --tokens 2598 1602
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from bench.gprefill_check import _decode, _reqs, first_diff


def cell(runner, ids: list[list[int]], seed: list[int], n: int) -> dict:
    """Seed the cache with `seed`, admit `ids` in one batch and decode `n`
    greedy tokens; the same prompts on a state without the cache."""
    from server.kernels.paged_attention_triton import (
        restore_attention,
        use_triton_attention,
    )
    from server.paged_exec import PagedBatchState

    longest = max(len(x) for x in [*ids, seed])
    blocks = 2 * len(ids) * ((longest + n) // 16 + 3) + 64
    prev = use_triton_attention(runner.model)
    try:
        st = {
            tag: PagedBatchState(
                runner, num_blocks=blocks, block_size=16, fused=True, prefix_cache=pc
            )
            for tag, pc in (("ref", False), ("served", True))
        }
        s = st["served"]
        s.add(_reqs([seed], 1))
        while s.any_active:
            s.step()
        s.evict(list(range(s.size)))
        reqs = _reqs(ids, n)
        s.add(reqs)
        while s.any_active:
            s.step()
        got = [list(r.output_tokens) for r in reqs]
        cached = [r.cached_tokens for r in reqs]
        want = [list(t) for t in _decode(st["ref"], ids, n)]
    finally:
        restore_attention(runner.model, prev)
    return {
        "batch": len(ids),
        "prompt_tokens": [len(x) for x in ids],
        "cached_tokens": cached,
        "rows_equal": sum(a == b for a, b in zip(got, want)),
        "first_diffs": [first_diff(a, b) for a, b in zip(got, want)],
        "ref_tokens": want,
        "served_tokens": got,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--row", type=int, default=None)
    p.add_argument("--at", type=int, default=None)
    p.add_argument("--tokens", type=int, nargs=2, default=None)
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    if len({args.row is None, args.at is None, args.tokens is None}) != 1:
        p.error("--row, --at and --tokens go together")

    from bench.compare import SHARED_PREFIX, WORKLOADS
    from bench.spec_check import logit_margin
    from bench.stepprof import environment
    from server.model import ModelRunner

    t0 = time.time()
    runner = ModelRunner(args.model, device=args.device)
    env = environment(argparse.Namespace(model=args.model), runner)
    prompts = WORKLOADS["shared-prefix"]
    ids = [runner.encode(prompts[i % len(prompts)]) for i in range(args.batch)]
    res = {
        "env": env,
        "args": vars(args),
        "dtype": str(runner.dtype),
        **cell(runner, ids, runner.encode(SHARED_PREFIX + "Hello."), args.max_tokens),
    }
    if args.row is not None:
        ref = res["ref_tokens"][args.row]
        with torch.no_grad():
            res["margin"] = {
                "row": args.row,
                "at": args.at,
                "token_at": ref[args.at],
                **logit_margin(
                    runner.model, list(ids[args.row]) + ref[: args.at], args.tokens
                ),
            }
    res["wall_s"] = time.time() - t0
    out = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        f"prefix_fp32_check{'_' + args.label if args.label else ''}.json",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(
        f"wrote {out}: rows equal {res['rows_equal']}/{res['batch']}, cached "
        f"{min(res['cached_tokens'])}-{max(res['cached_tokens'])} tokens"
        + (f", margin {res['margin']}" if "margin" in res else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
