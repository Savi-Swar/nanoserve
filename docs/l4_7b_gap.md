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
dot products run on CUDA cores. On the T4 with the 1.5B shape, the paged
attention kernel alone moved 45.5 to 47.6 GB/s of KV at batch 8 and
contexts 512 to 8192 ([longctx](../results/fused_attn_micro_t4_longctx.json)),
and 49.9 GB/s at batch 32, context 128 (30.0 at batch 8;
[short](../results/fused_attn_micro_t4_short.json)), against the T4's
320 GB/s peak. Those figures are for attention alone; the per-head fused
kernel's times are within 10% of it in every one of those cells, so it
moves about the same. It is bound by latency and its own reads, not by
DRAM. vLLM on an sm_89 card can
use decode kernels that read each tile once per KV head on tensor cores;
on the T4 (sm_75) it could not, which may be why nanoserve led there. A
grouped variant already exists (`NANOSERVE_FUSED_ATTN=2`: one program per
(row, KV head), the whole query group per tile through `tl.dot`) and has
never been measured at the 7B shape or on an L4.

On the T4 at the 1.5B shape (a group of 6), split count 1, the grouped
kernel mostly lost to the per-head one. At batch 8 it took 3.076 against
2.510 ms at context 512, 11.847 against 10.223 at 2048 and 45.776 against
40.916 at 8192, and at batch 1 2 to 2.6 times as long. At context 128 it
was faster at batch 8 (0.958 against 1.072 ms) and level at batch 32 (2.458
against 2.434). Three things differ here and could change that: the group
is 7 and its query block is padded to 16 rows either way, so more of the
padded `tl.dot` does real work; batch 32 gives it 128 programs a layer on
58 SMs, where the T4's batch 8 gave it 16 on 40; and the L4's tensor cores
(sm_89) run Triton's dot faster than the T4's (sm_75). None of these is
measured, and the T4 result is the only evidence, so the prediction for the
grouped kernel below is a small gain with an interval that includes a loss.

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
2. **The grouped kernel gains a little where the gap is, and loses at
   batch 8.** In `attn_micro` at context 396, batch 32, the grouped kernel
   takes 1.0 ms less than the per-head one, 80% interval 0.5 ms more to
   3.0 ms less. At batch 8 (32 programs on 58 SMs) it takes 0 to 1.5 ms
   more (point 0.5), as on the T4.
3. **Warps are not the lever.** The per-head kernel at 8 warps is within
   15% of 4 warps at every cell.
4. **nanoserve's step.** In `stepprof_f1`, the delta is 3.5 to 6.5 ms (point
   4.8), and GPU busy time is at least 95% of the step's wall time at
   context 396: the step is bound by the GPU, not the host. GEMM time per
   step differs by under 2% between `stepprof_f1` and `stepprof_f2`, and
   the grouped kernel's step at context 396 is 1.0 ms shorter (interval
   0.5 ms longer to 3.0 ms shorter), as in prediction 2.
5. **vLLM's step.** With its prefix cache off, vLLM's delta is 1.5 to 3.0 ms
   (point 2.2); with it on, 0.8 to 2.0 (point 1.3, near the serving figure;
   here the rows share the whole prompt at both contexts, where serving
   shared nothing at 80 and about 320 tokens at 396). Its
   attention kernels at context 396 take no more than half the time of
   nanoserve's per-head fused kernel in `stepprof_f1` (point a third).
6. **The screen.** With the grouped kernel, nanoserve serves 0.935 of
   vLLM's tokens/s at concurrency 32 (80% interval 0.91 to 0.97), against
   0.921 with the per-head kernel; at concurrency 8, 0.96 (interval 0.93
   to 0.98), against 0.965.
   The two servers share a text no more often than either agrees with
   itself.
7. **Time.** About 50 minutes on the card: setup with vLLM about 6, the
   weight fetch about 3, `attn_micro` about 3, each `stepprof` about 7,
   each `vllm_stepprof` about 4, the screen about 15. Each profiling
   command is capped at 20 minutes and the screen at 30; the run is asked
   for with a 75-minute cap. The part caps add up to more than that (160
   minutes at worst), so if the profiling parts run long the run cap cuts
   the screen, which comes last; the profile is the point of the run and
   the screen is only a screen.

What follows from the result:

- If the grouped kernel takes at least 1.0 ms off the per-head kernel's
  step at context 396, batch 32, and does not lose more than 0.5 ms a step
  at batch 8 or on short contexts,
  the fix is to serve the grouped kernel for wide query groups, and the
  re-measure is both workloads, both orders, against a new prediction.
- If the grouped kernel does not close at least half of the per-head
  kernel's excess over vLLM, the profile says where the time goes instead,
  and the next step is a kernel change chosen from it, predicted first.

Amended before the run (2026-12-09, after review, no measurement yet): the
T4 citation restated cell by cell (it had put the batch-32 figure in the
wrong file), and the T4 measurements of the grouped kernel added. With
them, predictions 2, 4 and 6 for the grouped kernel were lowered (they were
1.0 to 3.5 ms faster, point 2.0; 0.95, interval 0.92 to 0.99; and 0.965,
0.94 to 0.99), and the decision rule's threshold was stated as a number.

## Result

Run files: [results/l4_7b_gap/](../results/l4_7b_gap/). One L4 (Modal
L4C4), commit `ba5dee3c8fda`, clean tree, nanoserve on torch 2.15.0 and
vLLM 0.34.0 on torch 2.14.0. The card reported `sw_power_cap` throttling
in every run of the screen, in 96.8 to 98.5% of each run's samples (SM
clock 795 to 2040 MHz, run means 1299 to 1669, at most 80.7 C); the
profiling parts recorded no clocks. All six parts returned 0.

One cell is not a clean decode measurement: vLLM with its prefix cache
off at batch 32, context 396. vLLM ran with chunked prefill and
`max_num_batched_tokens=8192` (its log says so), and 32 rows of 396
tokens are 12,672 prompt tokens, so the prefill took two scheduler steps
and the second chunk ran mixed with the first rows' decode. The cell's
kernels show it: each layer kernel at 26.6 calls a step rather than 28;
the GEMM and flash configurations vLLM uses at batch 8, from steps that
ran with fewer rows; a large GEMM (`gemm_relu` 256x128) at 1.4 calls a
step that no other cell has; and GPU busy time (68.29 ms) above the
step's wall time (66.51). No other cell crosses
8192 tokens (batch 8 at 396 is 3,168, batch 32 at 80 is 2,560, and with
the cache on almost nothing is prefilled). Figures from that cell are
marked below as mixed or as estimates. The next vLLM profile needs
`max_num_batched_tokens` of at least batch times context.

<!-- l4-7b-gap-score:start -->
| # | Predicted | Measured | Verdict |
|---|---|---|---|
| 1a | per-head micro delta, batch 32, 3.0 to 6.0 ms | 5.67 ms | hit |
| 1b | sharing the prefix takes 0 to 25% off the per-head kernel at 396 | 23.9% | hit |
| 2a | grouped minus per-head at 396, batch 32, 3.0 ms less to 0.5 more | 23.94 ms more | miss |
| 2b | grouped minus per-head at 396, batch 8, 0 to 1.5 ms more | 7.79 ms more | miss |
| 3 | 8 warps within 15% of 4 warps at every cell | 1 of 6 cells; 8 warps took 0.731 to 0.861 of the time | miss |
| 4a | nanoserve step delta, per-head kernel, 3.5 to 6.5 ms | 5.45 ms | hit |
| 4b | GPU busy at least 95% of the step at 396 | 98.6% and 98.9% | hit |
| 4c | GEMM time per step within 2% between the two kernels | up to 3.8% apart | miss |
| 4d | grouped step at 396 minus per-head step, 3.0 ms less to 0.5 more | 28.09 ms more | miss |
| 5a | vLLM delta, prefix cache off, 1.5 to 3.0 ms | 2.74 ms, with prefill mixed in at 396 | unscored |
| 5b | vLLM delta, prefix cache on, 0.8 to 2.0 ms | 0.46 ms | miss |
| 5c | vLLM attention at 396 at most half of nanoserve's per-head kernel | 0.16 (cache on) | hit |
| 6a | screen, concurrency 32, 0.91 to 0.97 of vLLM | 0.668 | miss |
| 6b | screen, concurrency 8, 0.93 to 0.98 of vLLM | 0.832 | miss |
| 6c | the servers share a text no more often than either agrees with itself | 25/32 shared; 26 to 28 self | hit |
| 7a | the run inside a 75-minute cap | 31 minutes timed, plus an untimed weight fetch | hit |
| 7b | about 50 minutes | 31 minutes timed, plus an untimed weight fetch | miss |
<!-- l4-7b-gap-score:end -->

Nine of seventeen missed, seven hit, and one is unscored. 5a is unscored
because its 396 cell mixes prefill into the decode steps. The prefill
makes steps longer and the steps with fewer rows make them shorter; with
busy time above wall time the prefill most likely dominates, so 2.74 ms is
most likely an upper bound on vLLM's clean delta.
5c is scored on the cache-on cell; the cache-off one would give 0.40 with
prefill mixed in, about 0.37 with the estimate below, also under half.
Prediction 7 is split in two: the cap held, and the estimate of about 50
minutes, given without an interval, is scored a miss.

The grouped kernel was the prediction's main bet and it lost badly: at
context 396 it took 32.115 ms of attention a step at batch 32 against the
per-head kernel's 8.172, and it served 0.668 of vLLM's tokens/s at
concurrency 32 (TPOT 98.0 ms against 64.6). The other miss that matters is
3: warps are a lever. 8 warps took 0.731 to 0.861 of the time of 4 warps
at every cell, 1.689 ms less at batch 32, context 396. vLLM's prefix cache
saved more than predicted (5b): with every row sharing its whole prompt,
its step grew by only 0.46 ms from context 80 to 396. The GEMM drift in 4c
(2.5 to 2.6% at batch 8, 3.8% at batch 32, the grouped profile ran
second) has no clock record to explain it; a hotter card is likely, not
shown. 6c holds nearly by construction: a prompt counts as shared only if
vLLM's text was the same in every run. The time was 1.6 minutes of setup
and 29.2 of parts (micro 1.0, the two nanoserve profiles 1.9 and 1.5, the
two vLLM profiles 3.4 and 4.2, the screen 17.2), with the weight fetch
between them untimed.

### Where the time goes

At batch 32 the decode step is GEMMs plus attention, and in the clean
cells the GEMMs match:

| step part, batch 32 | nanoserve, ctx 80 | ctx 396 | vLLM cache off, ctx 80 | ctx 396, prefill mixed in | vLLM cache on, ctx 396 |
|---|---|---|---|---|---|
| step wall, ms | 66.55 | 72.01 | 63.77 | 66.51 | 63.47 |
| GEMMs, ms | 60.82 | 60.80 | 61.16 | 63.36 | 61.28 |
| attention kernel, ms | 3.75 | 9.60 | 0.90 | 3.80 | 1.55 |

(In the mixed cell the GEMMs include the prefill's, and the attention is
two flash configurations: the batch-32 one, 3.390 ms at 26.6 calls a
step, and the batch-8 one, 0.411 ms, from the steps with fewer rows. The rest of each step is elementwise kernels
of under 1 ms. Step walls are means over 20 steps; within-run ranges are
in the files and do not overlap between the servers.)

The attention kernel is the gap. At context 80, where every cell is
clean, the per-head kernel minus FlashAttention is 2.85 ms against a step
difference of 2.78 ms. At context 396 the clean comparison is only an
estimate: vLLM's decode kernel scaled from 26.6 to 28 calls a step is
about 3.57 ms, so the kernel difference is about 6.03 ms (the step
difference there, 5.50 ms, includes vLLM's prefill). The step reads 727
MB of unique KV at batch 32, context 396; the per-head kernel moves it at
76 GB/s, vLLM's at about 204 GB/s by that estimate, and the L4's DRAM
peaks at 300 GB/s. The last run's short-prompt gap (0.97 of vLLM, a TPOT
difference of 1.60 to 1.71 ms at concurrency 32) is most likely the same
kernel at short context; that is inference, since the serving gap is
smaller than this profile's 2.78 ms and serving was not profiled.

Why the two kernels are slow, from the code, not measured (the run
recorded no register counts):

- The per-head kernel converts a 256-token K tile to fp32 before its dot:
  256 x 128 floats over 128 threads at 4 warps is 256 registers a thread
  for K alone, more than the 255 a thread can hold, so it spills. 8 warps
  halve that, which fits the 14 to 27% that 8 warps saved. It also reads
  each tile 7 times, once per query head of the group.
- The grouped kernel reads each tile once but does its dots in fp32
  `input_precision="ieee"`, which runs on CUDA cores, not tensor cores,
  over K and V tiles converted to fp32, and pads the group of 7 to 16
  rows, so 9 of 16 rows of every dot are padding. At batch 8 it also
  launches only 32 programs for 58 SMs at split count 1.

### What follows

The grouped kernel took time off nowhere, so the decision rule's second
branch applies: a kernel change chosen from the profile, predicted first.
The profile points at the attention kernel alone. The target is vLLM's
decode kernel with unshared blocks at batch 32, context 396, about 3.6 ms
by the estimate above; the step would then sit about 6 ms lower. The next
run is a short micro sweep on an L4 of kernel candidates aimed at the two
causes above: the per-head kernel with smaller tiles or more warps, and a
grouped kernel whose dots take fp16 K and V on tensor cores with fp32
accumulation and a split count that fills the card at batch 8. The
candidates and their predictions go in their own doc, committed before
that run.

### Limits

- One card, one run, no repeat of the profiles; the micro bench's
  min-to-max ranges are within runs. Wherever this section calls one
  number larger than another the ranges do not overlap. The GEMM
  comparison in the table is within 1% in the clean cells.
- vLLM's cache-off profile at batch 32, context 396 mixes prefill into
  its decode steps (above); figures from it are labelled.
- The step profiles hold every row at one context, while serving mixes
  contexts and shares blocks only in the shared-prefix workload.
- The screen ran once, vLLM first, with the card throttling; it is a
  screen, and the grouped kernel lost by too much for order or clock to
  change the verdict.
- The register explanations above come from reading the code.
