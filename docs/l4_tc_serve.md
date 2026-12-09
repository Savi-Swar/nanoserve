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
5. **Shared prefix, concurrency 32.** The ratio is 0.99 (0.96 to 1.03) in
   both orders. Sharing cuts the new kernel's time to 0.207 of the old
   kernel's.
6. **Short prompts, concurrency 32.** The ratio is 1.01 (0.98 to 1.04) in
   both orders.
7. **Concurrency 8.** The ratio is 0.98 (0.96 to 1.00) on shared prefix
   and 0.99 (0.97 to 1.01) on short prompts, in both orders. Attention is
   a small part of a batch-8 step.
8. **Text.** At concurrency 32, nanoserve and vLLM share a text for at
   least 28 of 32 prompts in each session ("a text in common"), as they
   did with the per-head kernel (28 to 32). The tensor-core kernel is not
   bit-exact against the per-head kernel, so the same-text counts may move
   by a few.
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
