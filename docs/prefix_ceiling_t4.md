# How much of the T4 shared-prefix step is attention over the prefix

The roadmap's 1.15x-vLLM target is not met: the best result is 1.11x on
shared-prefix serving at concurrency 32 on a T4. This is a profile, not
an attempt. It measures the most a cascade (shared-prefix) attention kernel
could take off the decode step, and so whether building one is worth a
scored session.

## Why this, and why now

- **What 1.15x needs.** The 1.11x session (results/repro_t4_fused) served
  1217.9 and 1221.4 tok/s against vLLM's 1098.4 and 1100.7. Each run is
  8,192 tokens: 64 requests in two waves of 32, with 127 decode steps a
  request after the first token. Reaching 1.15 times vLLM's rate means the
  step falls by about 0.94 ms (0.93 and 0.95 by order), if nothing else
  moves.
- **Where a step's time may be.** The served step was 24.3 to 24.4 ms on
  shared-prefix prompts (about 396 tokens of context) and 21.7 to 21.8 ms
  on short prompts (about 80) in a later session
  (results/fused_default/session). Those are different sessions and
  commits, so the difference is a hint, not a measurement.
- **The kernel alone, on a T4.** The per-head kernel took 1.07 ms a step at
  batch 8 and 128 tokens, 2.51 ms at batch 8 and 512, and 2.43 ms at batch
  32 and 128 (results/fused_attn_micro_t4_short.json, _longctx.json). It has
  not been timed at batch 32 and 396 tokens, with or without a shared
  prefix.
- **What a cascade kernel would do.** All 32 rows attend to the same 320
  prefix tokens in the same blocks. A cascade kernel computes that part
  once per layer for every row together and merges it with each row's own
  tokens. vLLM 0.34.0 has no such kernel: its cascade attention was removed
  (`disable_cascade_attn` is deprecated with no effect).
- **Ruled out first.** The grouped tensor-core kernel (flag 3) compiles no
  tensor-core dots on a T4, so it was dropped before any GPU time (the
  README's note of 2026-12-24).

## The session

One Kaggle T4, `scripts/kaggle_prefix_ceiling_t4.py`, running
`scripts/repro_t4.py` at the pinned commit with parts
`setup,cuda,attn_sweep,stepprof`:

- **cuda:** tests/test_fused_rope_attention.py on the GPU.
- **attn_sweep:** `bench.fused_attn_bench micro` at the 1.5B attention shape
  (12 query heads, 2 KV heads, 128 wide), 28 layers a step, contexts 80 and
  396, batch 8 and 32, rows unshared and sharing a 320-token prefix.
- **stepprof:** `bench.stepprof` on the compiled engine with the default
  per-head kernel, batch 8 and 32, contexts 80 and 396, rows unshared.

No server is compared, so there are no run orders here. Every scored
figure is at batch 32, for the served kernel (`fused_s1`).

## The prediction

Scored by `bench/prefix_ceiling_summary.py`, frozen with this text.

1. **Complete.** The pinned commit, a clean tree, a T4, and every part
   ended rc 0 with the cells below present.
2. **Sharing.** At 396 tokens, sharing the prefix takes 0% to 45% off the
   kernel's unshared time. (An L4 at the 7B shape saw 23.9%,
   docs/l4_7b_gap.md.)
3. **The kernel ceiling.** The kernel at 396 tokens sharing the prefix,
   minus the kernel at 80 tokens, is 1.2 to 4.6 ms a step, ranges apart.
   This is the time spent on the prefix that a cascade kernel could share.
4. **The step.** The decode step at 396 tokens minus the step at 80 is 2.5
   to 6.5 ms, ranges apart. Its rows share nothing, so it bounds the kernel
   ceiling from above.

## The go rule

Not a prediction: the decision this profile exists for.

- **Go** if the kernel ceiling (item 3's figure) and the step difference
  (item 4's) are each at least 1.20 ms with ranges apart. That is the 0.94
  ms the target needs, plus 0.26 ms for what a cascade kernel still spends
  on the prefix: two products of every query against 320 keys per layer,
  and a merge.
- **No-go** otherwise. The 1.15x target is then recorded as not reachable
  by attention on this card, with these figures as the reason.
- **Void** if item 1 fails.

Predicted: go. A go starts the cascade kernel and its own prediction,
against vLLM with its prefix cache on, in both orders. It is not a result.

## Budget

About 0.5 h of one T4 (setup 10 min, the sweep and the profile under 20).
The session stops itself at 1.5 h. Logged in the Kaggle ledger before the
push.

## Limits

- The micro bench replays the kernel alone, 28 launches a step. In the
  engine the kernel runs between other launches, and its caches start
  colder.
- The ceiling is an upper bound. A cascade kernel can fall short of it.
- One card, one model shape, one prefix length.
