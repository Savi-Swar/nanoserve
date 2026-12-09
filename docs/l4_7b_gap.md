# Where the 7B shared-prefix step loses to vLLM on an L4

Status: PREDICTION, written and committed before the run. The Prediction
section is not changed after the run; the result goes in its own section
underneath, and any miss is reported as a miss.

## The gap

On one L4 with `Qwen/Qwen2.5-7B-Instruct` ([one_gpu_7b.md](one_gpu_7b.md#result)),
nanoserve served 0.921 and 0.922 of vLLM's tokens/s on the shared-prefix
workload at concurrency 32, against 0.970 and 0.967 on short prompts. Both
workloads run their requests in lockstep waves of 32, so TPOT is decode
alone. Going from short prompts (mean context during decode about 80
tokens: 14 to 23 prompt tokens plus half of 128 generated) to shared prefix
(about 396: 330 to 338 plus 64) added 4.73 ms to nanoserve's step at
concurrency 32 and 1.30 to 1.36 ms to vLLM's. Both servers hit their prefix
caches (nanoserve reused about 318 tokens per request), so both read the
preamble's KV from the same physical blocks in every row.

The extra context is 316 tokens a row. Read once per row at 57,344 bytes a
token, that is 580 MB a step, 2.4 ms at 240 GB/s. vLLM's 1.3 ms is under
that, so some of its reads of the shared blocks come from L2 (48 MB on the
L4; the preamble's KV is about 0.66 MB a layer). nanoserve's 4.73 ms is twice it.

The suspect is the attention kernel. nanoserve's fused decode attention
(`NANOSERVE_FUSED_ATTN=1`, `server/kernels/fused_rope_attention.py`) runs one
program per (row, query head), so each K/V tile is read once per query
head: 7 times per KV head on the 7B (28 query heads over 4 KV heads). The
dot products run on CUDA cores. On the T4 the same kernel moved only 45 to
50 GB/s of unique KV at batch 8 and 32
([micro, longctx](../results/fused_attn_micro_t4_longctx.json)), so it is
bound by latency and its own reads, not by DRAM. vLLM on an sm_89 card can
use decode kernels that read each tile once per KV head on tensor cores;
on the T4 (sm_75) it could not, which may be why nanoserve led there. A
grouped variant already exists (`NANOSERVE_FUSED_ATTN=2`: one program per
(row, KV head), the whole query group per tile through `tl.dot`) and has
never been measured at the 7B shape or on an L4.

## The run

`scripts/l4_7b_profile.py` clones a pinned commit and runs
`scripts/repro_t4.py` with the parts
`attn_micro,stepprof,vllm_stepprof,headline_gqa` on one L4 (Modal L4C4: 4
CPU cores, 32 GB of host memory), fp16:

- `attn_micro`: `bench.fused_attn_bench micro --shape 7b`, the attention
  block alone (28 layers, each with its own pools, captured in one CUDA
  graph and replayed, split count 1 as the graph engine pins it). Contexts
  80 and 396, batch 8 and 32, rows unshared and (at 396) sharing a
  320-token prefix in the same blocks. Variants: the unfused path, the
  per-head fused kernel at 4 warps (the served one) and 8, the grouped
  kernel, attention alone.
- `stepprof`: `bench.stepprof` on `paged_fused_graph_compiled` with captured
  prefill, batch 8 and 32, contexts 80 and 396, rows unshared, once with
  the per-head kernel (`stepprof_f1`) and once with the grouped one
  (`stepprof_f2`): step wall, GPU busy, GEMM time and the top kernels per
  step.
- `vllm_stepprof`: `scripts/vllm_stepprof.py`, vLLM 0.34.0, the same batches
  and contexts, with its prefix cache on (every row has the same prompt, so
  the rows share its blocks) and off (each row its own, as in `stepprof`).
- `headline_gqa`: the shared-prefix comparison of the last run
  (`headline_fused`) with the grouped kernel, vLLM first only, concurrency
  8 and 32, 3 runs. One order makes it a screen, not a result.

## Prediction

Times are per decode step over all 28 layers. "Delta" is the step at
context 396 minus the step at context 80, same batch. Batch 32 unless
stated.

1. **The per-head kernel accounts for most of nanoserve's delta.** In
   `attn_micro`, the served per-head kernel's delta, rows unshared, is 3.0
   to 6.0 ms (point 4.0). Sharing the 320-token prefix takes 0 to 25% off
   its time at 396 (point 10%): its seven reads of a tile already come
   mostly from L2.
2. **The grouped kernel is faster where the gap is.** In `attn_micro` at
   context 396, batch 32, the grouped kernel takes 1.0 to 3.5 ms less than
   the per-head one (point 2.0). At batch 8 (32 programs on 58 SMs) it is
   not faster by more than 0.3 ms, and may be slower.
3. **Warps are not the lever.** The per-head kernel at 8 warps is within
   15% of 4 warps at every cell.
4. **nanoserve's step.** In `stepprof_f1`, the delta is 3.5 to 6.5 ms (point
   4.8), and GPU busy time is at least 95% of the step's wall time at
   context 396: the step is bound by the GPU, not the host. GEMM time per
   step differs by under 2% between `stepprof_f1` and `stepprof_f2`, and
   the grouped kernel's step at context 396 is 1.0 to 3.5 ms shorter
   (point 2.0).
5. **vLLM's step.** With its prefix cache off, vLLM's delta is 1.5 to 3.0 ms
   (point 2.2); with it on, 0.8 to 2.0 (point 1.3, the serving figure). Its
   attention kernels at context 396 take no more than half the time of
   nanoserve's per-head fused kernel in `stepprof_f1` (point a third).
6. **The screen.** With the grouped kernel, nanoserve serves 0.95 of vLLM's
   tokens/s at concurrency 32 (80% interval 0.92 to 0.99), up from 0.921;
   at concurrency 8, 0.965 (interval 0.94 to 0.99), level with the last run.
   The two servers share a text no more often than either agrees with
   itself.
7. **Time.** About 50 minutes on the card: setup with vLLM about 6, the
   weight fetch about 3, `attn_micro` about 3, each `stepprof` about 7,
   each `vllm_stepprof` about 4, the screen about 15. Each profiling
   command is capped at 20 minutes and the screen at 30; the run is asked
   for with a 75-minute cap.

What follows from the result:

- If prediction 2 and the grouped half of 4 hold, and the grouped kernel
  does not lose more than 0.5 ms a step at batch 8 or on short contexts,
  the fix is to serve the grouped kernel for wide query groups, and the
  re-measure is both workloads, both orders, against a new prediction.
- If the grouped kernel does not close at least half of the per-head
  kernel's excess over vLLM, the profile says where the time goes instead,
  and the next step is a kernel change chosen from it, predicted first.
