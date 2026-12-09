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
