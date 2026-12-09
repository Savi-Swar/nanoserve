# Attention kernel candidates for the 7B decode step on an L4

Status: PREDICTION, written and committed before the run. The Prediction
section is not changed after the run; the result goes in its own section
underneath, and any miss is reported as a miss.

## Why

The L4 profile ([l4_7b_gap.md](l4_7b_gap.md#result)) put the whole of
nanoserve's 7B decode gap to vLLM in one kernel. At batch 32 the GEMMs
match vLLM's within 1%, while the fused per-head attention kernel takes
3.75 ms a step at context 80 and 9.60 ms at 396, against FlashAttention's
0.90 ms and about 3.6 ms with unshared blocks (the 396 figure is an
estimate: that vLLM cell mixed prefill into its decode steps). In the attention-only micro bench
the served kernel took 8.172 ms at batch 32, context 396. 8 warps cut that
to 6.483. The grouped kernel took 32.115.

Reading the code gives two causes:

- **The per-head kernel spills registers.** It converts a 256-token K tile
  to fp32, which at 4 warps is 256 registers a thread for K alone. It also
  reads each tile 7 times, once per query head of the group.
- **The grouped kernel runs on CUDA cores.** It reads each tile once, but
  does its dots in fp32 ieee on tiles converted to fp32.

This run measures kernel changes aimed at both causes, in isolation,
before any of them is served.

## The candidates

`server/kernels/fused_rope_attention.py` gains `tc=True` for the grouped
kernel. With it, the scaled query, K, V and the probabilities stay in the
pool's dtype (fp16), and both dots run on tensor cores with fp32
accumulation, which is how FlashAttention decodes. The grouped kernel now
honours a `block_l` tile. The served path is unchanged: per-head kernel,
256-token tiles, 4 warps, split count 1.

The run names candidates `<family>_L<tile>_w<warps>`:

- per-head, other tiles and warps: `ph_L256_w8`, `ph_L256_w16`,
  `ph_L128_w4`, `ph_L128_w8`, `ph_L64_w4`
- grouped on tensor cores: `tc_L32_w4`, `tc_L64_w4`, `tc_L128_w4`,
  `tc_L64_w8`, `tc_L128_w8`

Every candidate runs at split counts 1, 2 and 4, next to the served kernel
(`fused`), the grouped fp32 kernel (`fused_gqa`), the unfused path and
attention alone.

Before this run, `tests/test_fused_attn_interpret.py` runs each kernel
family through Triton's CPU interpreter on Linux CI against the torch
reference. That checks the code and its math, not its speed. It also
checks that the tile size reaches the grouped kernel (tiles of 32, 64 and
128 give three different outputs on a 71-token row) and that the
tensor-core path changes the arithmetic.

## The run

`scripts/l4_attn_sweep.py` clones a pinned commit and runs
`scripts/repro_t4.py` on one L4 (Modal L4C4), fp16, no model weights, with
the parts `attn_correct,attn_sweep`:

- **`attn_correct`**: `bench.fused_attn_bench correct --variants …`. Every
  candidate runs on every case shape (groups of 7, 6, 4 and 1, head dims
  64 and 128, lengths 1 to 4096) at split counts 1 and 4. Each is compared
  with the torch reference (within 4e-3, or 8e-3 for tensor-core dots) and
  with the unfused path's KV write (bit-exact). Each tensor-core candidate
  must also show, in its compiled kernel's ttgir, both dots (q against K,
  p against V) taking fp16 operands, so a silent fp32 fallback fails; and
  each gets a CUDA graph replay check.
- **`attn_sweep`**: `bench.fused_attn_bench micro --shape 7b`. This is the
  same attention block as the last run (28 layers in one CUDA graph,
  variants interleaved, 7 repeats of 20 replays), over contexts 80 and 396,
  batch 8 and 32, rows unshared and (at 396) sharing a 320-token prefix,
  split counts 1, 2 and 4.

## Prediction

Times are the attention block's per decode step over 28 layers. The cell
is batch 32, context 396, rows unshared, unless stated. "Best" means the
lowest mean over a family's candidates and split counts.

1. **Correct.** Every candidate passes `attn_correct` in every case and
   split (for tensor-core candidates, both dots on fp16 operands), and
   every tensor-core graph replay equals its eager launch. The
   largest tensor-core error against the reference is under 4e-3.
2. **Reproducible.** The served kernel at split 1 is within 10% of the
   last run's 8.172 ms (7.35 to 8.99), and `fused_gqa` within 10% of
   32.115.
3. **Per-head tiles help.** The best per-head candidate takes 5.5 ms
   (80% interval 4.5 to 6.5): at least 1.5 ms under the served kernel.
4. **Tensor cores help more.** The best tensor-core candidate takes 3.5 ms
   (interval 2.5 to 5.0) and beats the best per-head candidate by at least
   1 ms. The floor is 727 MB of unique KV at the L4's 300 GB/s, 2.4 ms.
5. **Small batch needs splits.** At batch 8, context 396, the best
   tensor-core candidate takes 1.0 ms (interval 0.6 to 1.6). Its best split
   count is 2 or 4, since at split 1 its 32 programs leave 26 of 58 SMs
   idle. The served kernel took 1.979 there.
6. **Short context.** At batch 32, context 80, the best tensor-core
   candidate takes 1.0 ms (interval 0.6 to 1.8), against the served
   kernel's 2.501.
7. **Sharing.** With 320 of the 396 tokens shared, the best tensor-core
   candidate's time at batch 32 drops by 40% (interval 15 to 65%) against
   unshared rows. Unique KV falls to 22% of the unshared bytes, but not
   every shared read hits L2.
8. **Time.** About 15 minutes on the card: setup 2, `attn_correct` 4,
   `attn_sweep` 8. Each part is capped at 20 minutes; the run is asked for
   with a 40-minute cap.

What follows from the result:

- **Serve the tensor-core kernel.** This branch is taken if a tensor-core
  candidate passes `attn_correct` and is under 4.5 ms in the batch 32,
  context 396 cell, and at its chosen split count is no slower than the
  served kernel in any cell. Then it is served for grouped-query models.
  If its best split count is above 1, it is pinned at that count in graph
  capture, where the count is now forced to 1. The re-measure is the
  shared-prefix and short-prompt workloads, both orders, with the step
  profile, against a new prediction.
- **Serve a per-head candidate.** Otherwise, if a per-head candidate beats
  the served kernel by at least 1.5 ms there and passes `attn_correct`,
  that configuration is served, re-measured the same way.
- **Neither.** The result says why, and the next change is predicted
  first.

## Result

Run files: [results/l4_attn_sweep/](../results/l4_attn_sweep/). One L4
(Modal L4C4), commit `5aea51ffba27`, clean tree, torch 2.15.0. Setup took
2.0 minutes and the two parts 6.2 (`attn_correct` 3.1, `attn_sweep` 3.1).
Both parts returned 0.

<!-- l4-attn-sweep-score:start -->
| # | Predicted | Measured | Verdict |
|---|---|---|---|
| 1 | every candidate correct; tensor-core dots on fp16; largest tensor-core error under 4e-3 | 144 of 144 rows and 7 of 7 graph checks pass; every tensor-core row has two fp16 dots; largest error 0.00098 | hit |
| 2 | served kernel 7.35 to 8.99 ms, grouped fp32 kernel within 10% of 32.115 | 7.968 and 30.522 ms | hit |
| 3 | best per-head candidate 4.5 to 6.5 ms, at least 1.5 ms under the served kernel | 5.445 ms (`ph_L64_w4`, split 1), 2.523 under | hit |
| 4 | best tensor-core candidate 2.5 to 5.0 ms, at least 1 ms under the best per-head | 3.027 ms (`tc_L32_w4`, split 1), 2.418 under | hit |
| 5a | batch 8, context 396: best tensor-core candidate 0.6 to 1.6 ms | 0.862 ms | hit |
| 5b | batch 8, context 396: its best split count 2 or 4 | split 1 | miss |
| 6 | batch 32, context 80: best tensor-core candidate 0.6 to 1.8 ms | 0.750 ms | hit |
| 7 | sharing 320 tokens cuts the best tensor-core time 15 to 65% | 57.9% | hit |
| 8a | the run inside a 40-minute cap | 8.2 minutes | hit |
| 8b | about 15 minutes | 8.2 minutes | miss |
<!-- l4-attn-sweep-score:end -->

Two of ten missed. 5b: at batch 8 the tensor-core kernel was fastest at
split count 1, though 32 programs leave 26 of the 58 SMs idle; splitting
added the merge kernel's cost and took more than it saved (0.862 ms at
split 1 against 0.922 at split 2 for `tc_L32_w4`). 8b: the run took about
half the predicted time ("about 15" had no interval; as in the last
doc's score, within a fifth of it, 12 to 18, counts).

Times in ms per decode step over 28 layers (means of 7 repeats; every
comparison below has min-to-max ranges apart):

| cell | served (`fused`, split 1) | best per-head | `tc_L32_w4`, split 1 |
|---|---|---|---|
| batch 8, context 80 | 0.499 | 0.232 | 0.150 |
| batch 32, context 80 | 2.452 | 1.235 | 0.750 |
| batch 8, context 396 | 1.986 | 1.433 | 0.862 |
| batch 32, context 396 | 7.968 | 5.445 | 3.027 |
| batch 8, context 396, 320 shared | 1.593 | 1.178 | 0.661 |
| batch 32, context 396, 320 shared | 6.204 | 4.179 | 1.282 |

`tc_L32_w4` at split 1 takes 0.434 of the served kernel's time or less in
every cell. At batch 32, context 396 it reads the 727 MB of unique KV at
240 GB/s, against the served kernel's 91 GB/s and the L4's 300 GB/s peak.
The per-head candidates confirm the spill reading: 64- and 128-token tiles
at 4 warps beat the served 256-token tile at every cell. Their outputs are
not bit-exact against the unfused path in every case (27 of the 60
per-head rows are, against 12 of 12 for the served kernel), so serving one
would also have given up bit-exactness.

For scale only: in the step profiles of [l4_7b_gap.md](l4_7b_gap.md#result)
vLLM's FlashAttention decode took 0.90 ms a step at batch 32, context 80,
and about 3.6 at 396 (an estimate). This micro bench is a different
harness (attention alone in a CUDA graph), so these are not a head-to-head.

### What follows

The decision rule's first branch. All five tensor-core candidates qualify
at split count 1: each passes `attn_correct`, takes 3.027 to 3.165 ms at
batch 32, context 396 (under 4.5), and is faster than the served kernel in
every cell. The rule does not say how to choose among qualifiers. The
choice, made after the run, is the fastest at batch 32, context 396, the
headline workload's batch: `tc_L32_w4`. It is served for grouped-query
models at split count 1, which graph capture already forces, so capture
needs no change. The re-measure is the shared-prefix
and short-prompt workloads, both orders, with the step profile, against a
new prediction committed first.

### Limits

- One card, one run; the ranges are within the run.
- `tc_L32_w4` wins at batch 32, `tc_L128_w4` at batch 8 except unshared
  context 396 (both at split 1, ranges apart). The best tensor-core time
  at batch 8 with sharing (0.449 ms) is `tc_L128_w4`; `tc_L32_w4` takes
  0.661 there, and 0.150 against 0.130 at batch 8, context 80. A tile
  chosen per batch size is not tried here.
- Attention alone, in a CUDA graph with every row at one context. The
  served step adds the rest of the layer, and serving mixes contexts.
- The tensor-core kernel rounds the scaled query and the probabilities to
  fp16, so it is not bit-exact against the per-head kernel; its largest
  error against the fp32 torch reference here was 0.00098, and token
  agreement in serving is measured in the re-measure, not assumed.
