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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def match_lookup(
    context: list[int],
    n_max: int,
    n_min: int,
    k: int,
    pick: str = "recent",
) -> list[int]:
    """The k tokens after an earlier occurrence of the longest suffix of
    `context` of length n_max down to n_min that occurs earlier. `pick`
    chooses among that suffix's occurrences: "recent" (the last one),
    "earliest" (the first one) or "longest" (the one with the most tokens
    after it, up to k; ties go to the most recent)."""
    L = len(context)
    for n in range(n_max, n_min - 1, -1):
        if L <= n:
            continue
        pat = context[-n:]
        first = pat[0]
        hits = [
            i
            for i in range(L - n - 1, -1, -1)
            if context[i] == first and context[i : i + n] == pat
        ]
        if not hits:
            continue
        if pick == "recent":
            i = hits[0]
        elif pick == "earliest":
            i = hits[-1]
        elif pick == "longest":
            i = max(hits, key=lambda h: (min(k, L - (h + n)), h))
        else:
            raise ValueError(pick)
        return context[i + n : i + n + k]
    return []


def policies(k: int = 8) -> dict:
    out = {}
    for n in (2, 3, 4):
        out[f"recent{n}"] = (n, n, "recent")
    for lo, hi in ((2, 4), (2, 5), (3, 5), (2, 6)):
        for pick in ("recent", "earliest", "longest"):
            out[f"{pick}{lo}-{hi}"] = (hi, lo, pick)
    return {
        name: (lambda ctx, a=a: match_lookup(ctx, a[0], a[1], k, a[2]))
        for name, a in out.items()
    }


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
    prev = use_triton_attention(runner.model)
    try:
        warm_decode_kernels(runner.model, block_size=16)
        st = PagedBatchState(
            runner,
            num_blocks=blocks,
            block_size=16,
            fused=True,
            graphs=True,
            graph_buckets=graph_buckets_for(n),
            graph_compile=True,
        )
        st.add(reqs)
        while st.any_active:
            st.step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    finally:
        restore_attention(runner.model, prev)
    env = environment(argparse.Namespace(model=args.model), runner)
    return {
        "environment": env,
        "engine": "paged_fused_graph_compiled",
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
