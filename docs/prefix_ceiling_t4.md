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

## Addendum (2026-12-24, before the pin)

Added after the scorer pass and before any GPU time. The text above, the
bands and the go line are unchanged.

- **The 0.26 ms in the go rule is an assumption, not a measurement.** The
  prefix products a cascade kernel still runs are 32 rows x 12 heads x 320
  keys x 128 wide x 2 products x 28 layers: 880.8 million multiply-adds a
  step. A T4 at its full rate without tensor cores (2,560 cores at 1,590
  MHz) does that in 0.216 ms. So 0.26 ms assumes a kernel at about 83% of
  the card's peak. The present kernel runs the same kind of product at
  about 5% of it: at batch 8 it takes 1.44 ms more for 384 more tokens.
- **How a go will be read.** A go with either difference under 2.0 ms is a
  narrow go. That line is the 0.94 ms the target needs plus the prefix
  products at a fifth of the card's peak (1.08 ms). A narrow go does not
  start a served session. The cascade kernel is first timed alone, in the
  micro benchmark at batch 32 and 396 tokens with 320 shared, and must take
  at least 0.94 ms a step off the per-head kernel there with ranges apart.
  A go with both differences at 2.0 ms or more starts the kernel and its
  prediction as written above.
- **How a no-go from overlapping ranges will be read.** If both differences
  are at least 1.20 ms and the verdict is no-go only because a pair of
  ranges overlaps, the outcome says so and names the cell. The target is
  then not recorded as out of reach on this profile alone.
- **The sweep times more than the scorer reads.** `attn_sweep` also times
  ten tile and warp variants, five of them on the tensor-core path, which a
  T4 compiles to plain dots. If one fails, or the part passes its 20-minute
  cap, the session is void and is run again.
- **The wrapper** now removes vLLM's venv from Kaggle's output folder when
  the session ends or is stopped.

## Addendum 2 (2026-12-24, after session 1, before the second pin)

Session 1 ran on 2026-12-24 at commit 262265ed and is void: 0 of 4 items
by the scorer. Its files are in results/prefix_ceiling_t4/s1. The text
above, the scorer, the bands and the go rule are unchanged.

- **What failed.** `attn_sweep` exited 1 within half a minute. Triton
  refused one of the ten extra variants: it needs 73,728 bytes of shared
  memory and a T4 allows 65,536. The log does not name the variant. The
  part wrote no sweep file, so items 2 and 3 had nothing to read. The first
  addendum named this risk.
- **What ran.** Setup, the GPU tests (43 passed, none skipped) and the step
  profile each ended rc 0. The session took 5.8 minutes, about 0.10 GPU
  hours.
- **What session 1 showed, seen before session 2.** Its step profile at
  batch 32 read 22.42 ms at 80 tokens (22.25 to 22.59) and 27.05 ms at 396
  (26.80 to 27.37): 4.63 ms more, ranges apart. That is inside item 4's
  band and above the 2.0 ms narrow-go line. It scores nothing, because the
  session is void, and session 2 measures it again. The kernel ceiling,
  the other half of the go rule, is still unmeasured.
- **Session 2.** The same scorer, bands and go rule. One change: a new
  part, `attn_served`, runs in `attn_sweep`'s place. It is the same command
  without the ten variants and writes the same files, so the sweep times
  the served kernels alone (`unfused`, `fused`, `fused_gqa`, `attn_only`).
  The scorer reads `fused_s1` and nothing else from the sweep, so no scored
  cell changes. A T4 has compiled and timed those four in this benchmark
  before (results/fused_attn_micro_t4_short.json). `attn_sweep` itself is
  unchanged in repro_t4.
- **Still new on a T4:** rows sharing a 320-token prefix in this benchmark.
  They run the same kernels over another block table. If they fail,
  session 2 is void too.
- **The stop.** The walk over the process table now skips a pid it has
  already listed, and a test kills a real two-level tree.
- **What I had seen when I wrote this addendum (added 2026-12-25).** From
  session 1: the four step times in its step profile (batch 8: 16.30 ms at
  80 tokens and 17.91 at 396; batch 32: the two above), its setup record,
  its GPU test record and the sweep's traceback. Session 1 wrote no kernel
  time. The only T4 kernel times I have seen from this benchmark are the
  committed ones at 128 and 512 tokens that the first addendum quotes. The
  bands, the go rule's 1.20 ms and the 2.0 ms narrow-go line were all pushed
  before session 1, and none of them is changed by these figures.

## Outcome (2026-12-25)

**Go.** Session 2 is valid, all four items held, and both differences are
above the 2.0 ms line, so this is not a narrow go. A go is not a result:
the 1.15x target is still unmet.

One Kaggle T4 at the second pin (ef9b553b, tag `prefix-ceiling-pin-2`),
kernel version 2. The parts took 6.3 minutes and the kernel 0.11 h by its
log. The session's files are in `results/prefix_ceiling_t4/s2/session`,
scored by the frozen scorer into `results/prefix_ceiling_t4/s2/summary.json`.

| Item | Predicted | Measured | Held |
| --- | --- | --- | --- |
| 1. Complete | | every part rc 0, 43 GPU tests passed, none skipped | yes |
| 2. Sharing takes off the 396-token kernel | 0% to 45% | 14.8% | yes |
| 3. Kernel ceiling | 1.2 to 4.6 ms | 3.35 ms, ranges apart | yes |
| 4. Step difference | 2.5 to 6.5 ms | 5.38 ms, ranges apart | yes |

Every figure is at batch 32, for the served kernel, as mean (min to max):

- **The kernel alone.** 2.02 ms a step at 80 tokens (1.95 to 2.16). At 396
  tokens, 6.31 ms with nothing shared (6.20 to 6.41) and 5.37 ms with the
  320-token prefix shared (5.27 to 5.47). The ceiling is 5.37 minus 2.02.
  Taking the worst ends of both ranges it is still 3.11 ms.
- **The step.** 23.45 ms at 80 tokens (23.31 to 23.62) and 28.84 ms at 396
  (28.37 to 29.21). Session 1 read 4.63 ms for the same difference, on
  steps 1.03 ms faster at 80 tokens and 1.78 ms faster at 396.
- **Against the rule.** The rule asks for 1.20 ms from each. The kernel
  ceiling is 2.8 times that and the step difference 4.5 times.

**What the go means.** The served kernel spends 3.35 ms a step on the
prefix at batch 32, and the target needs 0.94 ms of it back. A cascade
kernel that shares the prefix's work across the 32 rows can spend up to
2.41 ms a step on that prefix and still give 0.94 ms back. The next step
is the one the go rule names: the cascade kernel and its own prediction,
pushed before a served session against vLLM with its prefix cache on, in
both orders.

**What it does not say.**

- The ceiling is an upper bound from the kernel replayed alone. The limits
  above stand.
- The kernel ceiling is 62% of the step difference. The other 2.03 ms a
  step that the longer context costs is outside the attention kernel, and
  a cascade kernel does not touch it.
- Sharing the prefix already takes 0.94 ms off the kernel here, through
  the smaller table of blocks alone. That is the served state, and the
  ceiling is measured from it.

**Budget.** Predicted about 0.5 h. Session 2 ran 0.11 h and the void
session 1 ran 0.10 h.
