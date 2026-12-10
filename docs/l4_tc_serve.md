# The tensor-core attention kernel served at 7B on an L4

Status: PREDICTION, written and committed before the run. The Prediction
section is not changed after the run; the result goes in its own section
underneath, and any miss is reported as a miss.

## Why

The L4 profile ([l4_7b_gap.md](l4_7b_gap.md#result)) found that the whole
7B decode gap to vLLM came from one kernel, the per-head attention kernel.
The sweep ([l4_attn_sweep.md](l4_attn_sweep.md#result)) then measured a
grouped kernel on tensor cores, `tc_L32_w4` at split count 1. In the
attention-only bench it took 0.207 to 0.434 of the per-head kernel's time,
depending on the cell. This run serves it and measures what that does to
the decode step and to the comparison against vLLM.

The last full comparison on this card
([one_gpu_7b.md](one_gpu_7b.md#result), per-head kernel) had nanoserve at
0.921 and 0.922 of vLLM's tokens/s on shared prefix at concurrency 32, and
0.970 and 0.967 on short prompts. The time per output token was 69.5 ms
against vLLM's 64.4 on shared prefix and 64.7 against 63.1 on short
prompts.

## The change

`NANOSERVE_FUSED_ATTN=3` serves the tensor-core grouped kernel with
32-token tiles and 4 warps for grouped-query models (Qwen2.5-7B has 28
query heads over 4 kv heads), through `served_kernel_args`. Both the
decode step and the kernel warmup launch with it. Models without grouping
keep the per-head kernel. Graph capture already forces split count 1. The
flag stays off by default; flag 1 (per-head) is unchanged.

## The run

`scripts/l4_tc_serve.py` clones a pinned commit and runs
`scripts/repro_t4.py` on one L4 (Modal L4C4), fp16, with the parts
`cuda,stepprof,short_tc,headline_tc,summary`:

- **`cuda`**: `tests/test_fused_rope_attention.py` on the card. That
  includes the warmup with flag 3 compiling both dots on fp16 operands. A
  skipped test fails the part.
- **`stepprof`**: `bench.stepprof` on the compiled engine, batch 8 and 32,
  contexts 80 and 396, rows unshared, once with flag 1 and once with
  flag 3. It records the step wall, GPU busy time, GEMM time and the top
  kernels.
- **`short_tc`, `headline_tc`**: `bench.compare` with vLLM and nanoserve
  (prefix cache, captured prefill, flag 3), on short prompts and on shared
  prefix, at concurrency 8 and 32 with 3 runs each, in both server orders.
  This is the same harness and workloads as `one_gpu_7b.md`.

## Prediction

"Attention" is the fused kernel's GPU time per decode step in the step
profile, summed over the 28 layers. "Ratio" is nanoserve's mean tokens/s
over vLLM's in the same session.

The serving numbers come from a written model, so a miss can be traced to
the link that broke:

- **Attention in the step.** Flag 3's attention is flag 1's, from the last
  step profile, times the sweep's tensor-core over per-head time for the
  same cell. For shared prefix, flag 1's attention is first scaled by the
  sweep's shared over unshared time for the per-head kernel, since the
  step profile's rows are unshared.
- **Time per output token.** It drops by the attention saved; nothing else
  in the step changes.
- **Time to first token** is unchanged.
- **Tokens/s ratio.** It is vLLM's (TTFT + 127 TPOT) over nanoserve's,
  using the medians of the last comparison. With the per-head kernel's own
  figures, this reproduces that run's ratios within 0.007 (0.914 to 0.982
  against the measured 0.921 to 0.981).

The model's attention saved, in ms per step: 5.93 for shared prefix and
2.60 for short prompts at concurrency 32; 1.13 and 0.63 at concurrency 8.

1. **Correct on the card.** The `cuda` part passes with no test skipped.
2. **The control reproduces.** With flag 1, the step at batch 32 is within
   3% of the last profile's 66.55 ms (context 80) and 72.01 ms (context
   396).
3. **Attention shrinks.** With flag 3, attention at batch 32, context 396
   takes 3.6 ms (80% interval 2.5 to 5.0), against 9.60 with flag 1 in the
   last profile. At batch 32, context 80 it takes 1.2 ms (0.8 to 1.8),
   against 3.75.
4. **The step follows.** The flag-3 step at batch 32, context 396 is 4 to
   8 ms shorter than the flag-1 step of the same run. The GEMM time per
   step changes by under 2%.
5. **Shared prefix, concurrency 32.** The ratio is 0.995 and 0.998 by the
   model (vLLM first, nanoserve first; interval 0.96 to 1.03 in both),
   against 0.921 and 0.922. With rows sharing 320 tokens, the new kernel
   takes 0.207 of the old one's time.
6. **Short prompts, concurrency 32.** The ratio is 1.006 and 1.004 by the
   model (interval 0.98 to 1.04 in both), against 0.970 and 0.967.
7. **Concurrency 8.** The ratio is 0.985 and 0.985 on shared prefix
   (interval 0.96 to 1.00), against 0.965 and 0.966, and 0.993 and 0.991
   on short prompts (interval 0.97 to 1.01), against 0.981 and 0.980.
   Attention is a small part of a batch-8 step.
8. **Text.** At concurrency 32, nanoserve and vLLM share a text for at
   least 28 of 32 prompts in each session ("a text in common"); with the
   per-head kernel it was 29 to 32 at concurrency 32. The tensor-core
   kernel is not bit-exact against the per-head kernel, so the same-text
   counts may move by a few.
9. **Time.** 75 timed minutes (interval 60 to 95), plus an untimed weight
   fetch: setup 6, `cuda` 2, `stepprof` 8, four compare sessions about 15
   each. The run is asked for with a 120-minute cap.

What follows from the result:

- **Flag 3 becomes the 7B configuration.** If 5 and 6 hit or beat their
  intervals, the README's 7B row moves to flag 3, with these numbers.
- **Otherwise.** The step profile shows where the gain stopped. The next
  change is predicted first.

## Limits

- One card and one session per order.
- The step profile uses unshared rows, while the shared-prefix workload
  shares blocks.
- vLLM's step is not profiled again here. The comparison sessions measure
  it from the outside.

## Result

Run files: [results/l4_tc_serve/](../results/l4_tc_serve/). One L4 (Modal
L4C4, 72 W power limit), commit `da600813558c`, clean tree. Setup took 1.7
minutes and the parts 58.2. Every part returned 0, and the `cuda` part ran
42 tests with none skipped.

<!-- l4-tc-serve-score:start -->
| # | Predicted | Measured | Verdict |
|---|---|---|---|
| 1 | `cuda` passes, no test skipped | 42 passed, 0 skipped | hit |
| 2 | flag-1 step at batch 32 within 3% of 66.55 and 72.01 ms | 64.74 and 70.34 ms (-2.7% and -2.3%) | hit |
| 3a | flag-3 attention at batch 32, context 396: 2.5 to 5.0 ms | 3.33 ms | hit |
| 3b | flag-3 attention at batch 32, context 80: 0.8 to 1.8 ms | 1.03 ms | hit |
| 4 | flag-3 step 4 to 8 ms shorter at batch 32, context 396; GEMM time within 2% | 5.21 ms shorter; GEMM within 0.1% | hit |
| 5 | shared prefix, concurrency 32: ratio 0.96 to 1.03 in both orders | 1.007 and 1.010 | hit |
| 6 | short prompts, concurrency 32: ratio 0.98 to 1.04 in both orders | 1.000 and 1.001 | hit |
| 7a | shared prefix, concurrency 8: ratio 0.96 to 1.00 | 0.986 and 0.987 | hit |
| 7b | short prompts, concurrency 8: ratio 0.97 to 1.01 | 0.987 and 0.988 | hit |
| 8 | a text in common for at least 28 of 32 prompts at concurrency 32 | 32, 31, 28 and 31 | hit |
| 9a | the run inside a 120-minute cap | 59.9 timed minutes | hit |
| 9b | 60 to 95 timed minutes | 59.9 | miss |
<!-- l4-tc-serve-score:end -->

One of twelve missed: the run took 59.9 timed minutes, a tenth of a minute
under the interval's low end.

**At concurrency 32 nanoserve and vLLM cannot be told apart in this run.**
nanoserve served 1.000 to 1.010 of vLLM's tokens/s, and the min-to-max
ranges overlap in all four sessions. With the per-head kernel the same
cells were 0.921 to 0.970, vLLM ahead with ranges apart. At concurrency 8
vLLM is still ahead, by 1.2 to 1.4%, with ranges apart.

| Workload | Concurrency | Order | nanoserve, tok/s | vLLM, tok/s | Ratio | Ranges | Per-head kernel |
|---|---|---|---|---|---|---|---|
| shared prefix | 32 | vLLM first | 487.4 (484.6-488.8) | 484.1 (476.2-488.6) | 1.007 | overlap | 0.921 |
| shared prefix | 32 | nanoserve first | 488.0 (485.5-489.7) | 483.2 (476.4-486.7) | 1.010 | overlap | 0.922 |
| short prompts | 32 | vLLM first | 495.3 (495.2-495.4) | 495.4 (495.1-495.5) | 1.000 | overlap | 0.970 |
| short prompts | 32 | nanoserve first | 495.6 (495.2-495.8) | 495.2 (494.4-495.7) | 1.001 | overlap | 0.967 |
| shared prefix | 8 | vLLM first | 133.7 (133.5-133.8) | 135.6 (135.1-136.0) | 0.986 | apart | 0.965 |
| shared prefix | 8 | nanoserve first | 133.8 (133.6-133.9) | 135.6 (135.0-135.9) | 0.987 | apart | 0.966 |
| short prompts | 8 | vLLM first | 134.9 (134.9-134.9) | 136.6 (136.6-136.6) | 0.987 | apart | 0.981 |
| short prompts | 8 | nanoserve first | 135.0 (134.9-135.0) | 136.6 (136.6-136.6) | 0.988 | apart | 0.980 |

The tie at concurrency 32 comes from two opposite gaps that cancel. nanoserve
now takes less time per output token, 62.9 ms against vLLM's 64.0 on
shared prefix and 62.4 against 62.9 on short prompts (ranges apart in
every session). Its time to first token is still longer: 381.4 to 384.0
ms against 276.1 to 284.4 on shared prefix, and 330.2 to 339.9 against
270.1 to 271.5 on short prompts.

**The step profile** (batch 32, rows unshared, ms per step):

| Context | Flag 1 step | Flag 3 step | Flag 1 attention | Flag 3 attention | GEMM, flag 1 / flag 3 |
|---|---|---|---|---|---|
| 80 | 64.74 | 62.64 | 3.43 | 1.03 | 60.65 / 60.69 |
| 396 | 70.34 | 65.13 | 8.95 | 3.33 | 60.62 / 60.67 |

The new kernel took 0.372 of the per-head kernel's time at context 396 and
0.302 at context 80, against the sweep's 0.380 and 0.306. At context 396
the step shrank by 5.21 ms, 0.42 less than the attention saved.

**The model against the run.** The written model predicted 0.995 and 0.998
on shared prefix at concurrency 32; the run gave 1.007 and 1.010. On short
prompts it predicted 1.006 and 1.004 and the run gave 1.000 and 1.001.
Every concurrency-32 cell landed within 0.012 of the model.

Moving each of the model's four inputs to its measured value, one at a
time, shows what each link was worth. Each row is one input; each change
is in the predicted ratio (vLLM first / nanoserve first). The last row is
the formula's own error against the measured ratio.

| Input | Shared prefix, model → run | Change | Short prompts, model → run | Change |
|---|---|---|---|---|
| nanoserve TTFT, ms | 426.4, 416.0 → 384.0, 381.4 | +0.0050 / +0.0041 | 350.5, 348.2 → 339.9, 330.2 | +0.0013 / +0.0022 |
| nanoserve TPOT, ms | 63.52 → 62.94, 62.91 | +0.0088 / +0.0093 | 62.12 → 62.38, 62.40 | -0.0040 / -0.0044 |
| vLLM TTFT, ms | 270.2, 287.9 → 276.1, 284.4 | +0.0007 / -0.0004 | 275.8, 264.3 → 271.5, 270.1 | -0.0005 / +0.0007 |
| vLLM TPOT, ms | 64.42, 64.37 → 63.99 | -0.0064 / -0.0056 | 63.12, 63.01 → 62.90, 62.88 | -0.0034 / -0.0020 |
| formula against the measured ratio | | +0.0038 / +0.0049 | | +0.0003 / +0.0008 |

On shared prefix the largest link is nanoserve's time per token, 0.6 ms
under the model. vLLM's own time per token, faster than in the per-head
session, took back most of what nanoserve's shorter first-token time
gave. On short prompts nanoserve's time per token came in 0.26 to 0.28 ms
over the model.

Part of the time-per-token gap is the starting point. This session's
flag-1 step at batch 32, context 396 was 1.66 ms shorter than in the
profile the model used, 1.02 ms of it outside attention, and vLLM's time
per token on shared prefix also fell, by 0.38 to 0.43 ms. That reads like
a faster session, though nothing here isolates it. The smaller flag-1
attention works the other way, leaving less to save: Attention with flag 1
took 8.95 ms here, against the 9.60 the model started from, and flag 3
came in at 3.33 instead of 3.65. nanoserve's time to first token
fell by 34.6 to 42.3 ms on shared prefix (from 426.4 and 416.0). That is
likely because a request's first token waits behind the other rows'
decode steps, which are now shorter, but nothing in the run measures that.

**Text.** At concurrency 32 nanoserve and vLLM have a text in common for
32 and 31 of 32 prompts on shared prefix and 28 and 31 on short prompts.
They give the same text for 23 and 24 (shared) and 25 and 24 (short).
Each server against itself across runs: nanoserve 23 and 27 (shared), 29
and 29 (short); vLLM 28 and 28 (shared), 31 and 25 (short).

**GPU.** Every run of both servers hit the 72 W power cap (`sw_power_cap`
in all 48 runs), as in the per-head run. Within each cell the two
servers' mean loaded SM clocks are within 2.1% of each other.

### What follows

Predictions 5 and 6 hit, so flag 3 becomes the 7B configuration and the
README's 7B row now quotes this run.

### Limits

- One card, one session per order. The concurrency-32 ranges overlap, so
  this run does not show that either server is faster there.
- The power cap holds both servers below their boost clock, so the
  comparison is at the card's power limit, not at a fixed clock.
- vLLM's step was not profiled again.
