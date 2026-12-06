"""Prompt-lookup drafting policies, replayed exactly against greedy outputs.

With greedy decoding and exact acceptance (a draft token is kept only when
it equals the model's argmax), the committed tokens do not depend on the
drafter: they are the plain greedy output. What the drafter changes is how
many verify steps it takes to commit them. So a drafting policy can be
scored offline, without the model: walk the reference output, ask the
policy for a draft from the committed context, keep the prefix that equals
the reference's next tokens plus one more token (the model's own at the
first mismatch), count the step, repeat. The step count is exactly what the
engine would take with that policy, on the same outputs.

Two parts:

- ``--generate`` (GPU): the grounded-edit prompts through the compiled
  graphed engine, greedy, saving prompt and output token ids to
  results/grounded_edit_ref[_label].json.
- the replay (CPU, any machine): every policy in POLICIES over those ids,
  steps, drafted and accepted tokens per policy, written to
  results/draft_sim[_label].json. The policy "recent3" is the lookup
  spec_cont and spec_graph serve with; its step count is checked against
  the served counters (--expect-steps).

    python -m bench.draft_sim --generate --device cuda --label t4
    python -m bench.draft_sim --label t4
"""

from __future__ import annotations

import argparse
import json
import os

from server.spec_draft import match_lookup, parse_lookup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# n-gram ranges tried longest first; "recent3" is what spec_cont and
# spec_graph serve with by default
RANGES = ("2", "3", "4", "2-4", "2-5", "3-5", "2-6")
PICKS = ("recent", "earliest", "longest")


def policies(k: int = 8) -> dict:
    """name -> propose(context): every pick over every range, named as
    serve.py --spec-lookup takes them."""
    out = {}
    for r in RANGES:
        for pick in PICKS:
            name = f"{pick}{r}"
            pk, hi, lo = parse_lookup(name)
            out[name] = lambda ctx, pk=pk, hi=hi, lo=lo: match_lookup(
                ctx, hi, lo, k, pk
            )
    return out


def replay(prompt: list[int], out: list[int], propose) -> dict:
    """Steps to commit `out` (its first token comes from prefill, as in the
    engines) when every verify step drafts with `propose`. Drafts are cut
    to the tokens the request may still emit minus one, as in
    SpecPagedState/SpecGraphState."""
    ctx = list(prompt) + out[:1]
    pos, steps, drafted, accepted = 1, 0, 0, 0
    while pos < len(out):
        d = propose(ctx)[: max(0, len(out) - pos - 1)]
        drafted += len(d)
        a = 0
        while a < len(d) and d[a] == out[pos + a]:
            a += 1
        accepted += a
        take = a + 1
        ctx.extend(out[pos : pos + take])
        pos += take
        steps += 1
    return {"steps": steps, "drafted": drafted, "accepted": accepted}


def score(refs: dict, k: int = 8) -> dict:
    res = {}
    for name, fn in policies(k).items():
        tot = {"steps": 0, "drafted": 0, "accepted": 0}
        for p, o in zip(refs["prompt_ids"], refs["output_ids"]):
            r = replay(p, o, fn)
            for key in tot:
                tot[key] += r[key]
        toks = sum(len(o) for o in refs["output_ids"]) - len(refs["output_ids"])
        tot["committed"] = toks
        tot["tokens_per_step"] = toks / tot["steps"]
        res[name] = tot
    return res


def generate(args) -> dict:
    import torch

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
    from server.request import Request, SamplingParams

    runner = ModelRunner(args.model, device=args.device)
    runner.warmup()
    ids = [runner.encode(x) for x in prompts()]
    sp = SamplingParams(max_tokens=args.max_tokens, temperature=0.0, ignore_eos=True)
    reqs = [Request(i, "", sp, prompt_ids=list(p)) for i, p in enumerate(ids)]
    n = len(reqs)
    blocks = n * ((max(map(len, ids)) + args.max_tokens) // 16 + 3) + 64
    cuda = str(runner.device).startswith("cuda")
    # On CUDA this is the served engine (compiled graphed decode, Triton
    # attention), so recent3's replay can be checked against the served step
    # count. Off CUDA it is the same paged engine without graphs or Triton, in
    # the runner's CPU dtype (fp32): the same prompts and the same greedy rule,
    # but not token-identical to a T4 run, so there is no step count to match.
    prev = use_triton_attention(runner.model) if cuda else None
    try:
        if cuda:
            warm_decode_kernels(runner.model, block_size=16)
        st = PagedBatchState(
            runner,
            num_blocks=blocks,
            block_size=16,
            fused=cuda,
            graphs=cuda,
            graph_buckets=graph_buckets_for(n),
            graph_compile=cuda,
        )
        st.add(reqs)
        while st.any_active:
            st.step()
        if cuda:
            torch.cuda.synchronize()
    finally:
        if cuda:
            restore_attention(runner.model, prev)
    env = environment(argparse.Namespace(model=args.model), runner)
    return {
        "environment": env,
        "engine": "paged_fused_graph_compiled" if cuda else "paged",
        "dtype": str(runner.dtype).removeprefix("torch."),
        "batch": n,
        "max_tokens": args.max_tokens,
        "prompt_ids": ids,
        "output_ids": [r.output_tokens for r in reqs],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--generate", action="store_true")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--draft", type=int, default=8)
    p.add_argument("--label", default=None)
    p.add_argument(
        "--expect-steps",
        type=int,
        default=None,
        help="served verify steps per run for recent3 (the serving policy)",
    )
    args = p.parse_args(argv)
    sfx = f"_{args.label}" if args.label else ""
    ref_path = os.path.join(ROOT, "results", f"grounded_edit_ref{sfx}.json")
    if args.generate:
        refs = generate(args)
        with open(ref_path, "w") as f:
            json.dump(refs, f)
        print(f"wrote {ref_path}")
    with open(ref_path) as f:
        refs = json.load(f)
    res = score(refs, args.draft)
    base = res["recent3"]["steps"]
    for name, r in sorted(res.items(), key=lambda kv: kv[1]["steps"]):
        print(
            f"{name:16s} steps {r['steps']:5d} ({r['steps'] / base:.3f} of recent3)  "
            f"{r['tokens_per_step']:.2f} tok/step  drafted {r['drafted']}  "
            f"accepted {r['accepted']}"
        )
    out = os.path.join(ROOT, "results", f"draft_sim{sfx}.json")
    with open(out, "w") as f:
        json.dump(
            {
                "refs": os.path.relpath(ref_path, ROOT),
                "draft": args.draft,
                "policies": res,
            },
            f,
            indent=1,
        )
    print(f"wrote {out}")
    if args.expect_steps is not None and base != args.expect_steps:
        print(f"recent3 replays {base} steps, served {args.expect_steps}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
