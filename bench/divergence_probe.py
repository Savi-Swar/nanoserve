"""Where nanoserve's greedy tokens leave a plain transformers loop, per prompt.

Since the short-workload sessions began recording text hashes
(results/fusedpc_t4_short_*.json onward), nanoserve's 128-token greedy text
has matched vLLM's on none of the 8 prompts at concurrency 1 on the T4. This
probe asks the CPU side of that question: on the same prompts (bench.compare's
short workload, encoded as /v1/completions encodes them: the raw prompt, no
chat template), does the engine's greedy decode equal a reference loop over
the same weights in fp32, and does the served text equal a plain decode of
the tokens?

- reference: the transformers model called directly, one token at a time with
  a DynamicCache, argmax, EOS ignored (as bench.compare sends ignore_eos);
- engine: PagedBatchState on the fused paged path the served engines use
  (attention switched to nanoserve's, as the service does), each prompt alone
  (concurrency 1) and all prompts in one batch;
- for each engine row: the first index where it leaves the reference, both
  tokens, and the fp32 logit gap at that position from a plain no-cache
  forward over the prompt and the shared tokens (a near tie reads as a gap
  of a few hundredths, a bug does not);
- text: the served incremental detokenizer's text (server.service.detok_step)
  against tokenizer.decode(tokens, skip_special_tokens=True), and where the
  first EOS token falls.

Written to run unchanged at older commits, so a change in the CPU tokens can
be bisected.

    python -m bench.divergence_probe --label head
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from server.request import Request, SamplingParams


def first_diff(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


@torch.no_grad()
def reference(model, ids: list[int], n: int) -> list[int]:
    from transformers import DynamicCache

    dev = next(model.parameters()).device
    cache = DynamicCache()
    out = model(
        input_ids=torch.tensor([ids], device=dev), past_key_values=cache, use_cache=True
    )
    toks = [int(out.logits[0, -1].argmax())]
    while len(toks) < n:
        out = model(
            input_ids=torch.tensor([[toks[-1]]], device=dev),
            past_key_values=out.past_key_values,
            use_cache=True,
        )
        toks.append(int(out.logits[0, -1].argmax()))
    return toks


@torch.no_grad()
def gap(model, prefix: list[int], a: int, b: int) -> dict:
    dev = next(model.parameters()).device
    logits = model(torch.tensor([prefix], device=dev)).logits[0, -1].float()
    top = torch.topk(logits, 2)
    return {
        "logit_engine": float(logits[a]),
        "logit_ref": float(logits[b]),
        "top2": [int(i) for i in top.indices],
        "top2_gap": float(top.values[0] - top.values[1]),
    }


def engine_tokens(
    runner, enc: list[list[int]], n: int, together: bool, graphs: bool = False
) -> list[list[int]]:
    from server.paged_exec import PagedBatchState

    sp = SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True)
    longest = max(len(x) for x in enc)
    blocks = len(enc) * ((longest + n) // 16 + 3) + 16
    kw = {}
    if graphs:  # the served paged_fused_graph_compiled state (CUDA only)
        from server.engine import graph_buckets_for

        kw = {
            "graphs": True,
            "graph_buckets": graph_buckets_for(len(enc)),
            "graph_compile": True,
        }
    st = PagedBatchState(runner, num_blocks=blocks, block_size=16, fused=True, **kw)
    groups = [list(range(len(enc)))] if together else [[i] for i in range(len(enc))]
    out: list[list[int]] = [[] for _ in enc]
    for g in groups:
        reqs = [Request(i, "", sp, prompt_ids=list(enc[i])) for i in g]
        st.add(reqs)
        while st.any_active:
            st.step()
        for i, r in zip(g, reqs):
            out[i] = list(r.output_tokens)
        st.evict(list(range(st.size)))
    return out


def served_text(runner, toks: list[int]) -> str | None:
    """The text the service streams for these tokens: its incremental
    detokenizer, then the flush at finish; None where this commit has
    none."""
    try:
        from server.service import _Track, detok_step
    except ImportError:
        return None
    tr = _Track()
    for t in toks:
        tr.ids.append(t)
        detok_step(runner, tr)
    # at finish the service pushes the held-back bytes of an incomplete
    # last character (InferenceService._on_finish)
    return tr.text + runner.decode_text(tr.ids)[len(tr.text) :]


def run(runner, prompts: list[str], n: int, graphs: bool = False) -> list[dict]:
    """One row per prompt: reference tokens, the engine alone and batched
    against them, and the served text against a plain decode."""
    from server.kernels.paged_attention_triton import (
        restore_attention,
        use_triton_attention,
    )

    enc = [runner.encode(x) for x in prompts]
    ref = [reference(runner.model, ids, n) for ids in enc]
    prev = use_triton_attention(runner.model)
    try:
        if str(runner.device).startswith("cuda"):
            from server.kernels.paged_attention_triton import warm_decode_kernels

            warm_decode_kernels(runner.model, block_size=16)
        alone = engine_tokens(runner, enc, n, together=False, graphs=graphs)
        batch = engine_tokens(runner, enc, n, together=True, graphs=graphs)
    finally:
        restore_attention(runner.model, prev)
    eos = {runner.eos_id} | set(getattr(runner.tokenizer, "all_special_ids", []) or [])
    rows = []
    for i, ids in enumerate(enc):
        row = {
            "prompt_id": i,
            "prompt": prompts[i],
            "prompt_tokens": len(ids),
            "ref_tokens": ref[i],
            "first_special_at": next(
                (k for k, t in enumerate(ref[i]) if t in eos), None
            ),
        }
        for tag, toks in (("alone", alone[i]), ("batch", batch[i])):
            d = first_diff(toks, ref[i])
            cell = {"equal": d is None, "first_diff": d}
            if d is not None:
                cell["tokens"] = toks
                if d < min(len(toks), len(ref[i])):
                    cell.update(
                        {"engine": toks[d], "ref": ref[i][d]},
                        **gap(runner.model, list(ids) + ref[i][:d], toks[d], ref[i][d]),
                    )
            row[tag] = cell
        plain = runner.decode_text(alone[i])
        st = served_text(runner, alone[i])
        row["served_text_equals_decode"] = None if st is None else st == plain
        rows.append(row)
        print(
            f"prompt {i}: alone {'=' if row['alone']['equal'] else row['alone']['first_diff']}"
            f", batch {'=' if row['batch']['equal'] else row['batch']['first_diff']}"
            f", first special at {row['first_special_at']}"
            f", served text == decode: {row['served_text_equals_decode']}",
            flush=True,
        )
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default="cpu")
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)
    p.add_argument(
        "--graphs",
        action="store_true",
        help="decode on the compiled graphed state, as served (CUDA only)",
    )
    args = p.parse_args(argv)

    from bench.compare import WORKLOADS
    from bench.stepprof import environment
    from server.model import ModelRunner

    t0 = time.time()
    runner = ModelRunner(args.model, device=args.device)
    env = environment(argparse.Namespace(model=args.model), runner)
    prompts = [WORKLOADS["short"][i] for i in range(args.prompts)]
    rows = run(runner, prompts, args.max_tokens, graphs=args.graphs)
    res = {
        "env": env,
        "args": vars(args),
        "dtype": str(runner.dtype),
        "wall_s": time.time() - t0,
        "rows": rows,
        "summary": {
            "alone_equal": sum(r["alone"]["equal"] for r in rows),
            "batch_equal": sum(r["batch"]["equal"] for r in rows),
            "prompts": len(rows),
        },
    }
    out = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results",
        f"divergence_probe{'_' + args.label if args.label else ''}.json",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {out}: {res['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
