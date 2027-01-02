# The decode-attention kernel

> Status: the op-level table here is from an earlier run than
> `results/kernel_bench.json`. Both time the contiguous-KV kernel
> (`decode_attention`); the committed JSON has it at 4.4x to 7.7x. In both,
> the baseline's time includes copying every key and value 7 times
> (`repeat_kv`) before the SDPA call; see "What the baseline includes".
> Against SDPA with nothing copied, the lead is gone at every batch but 4;
> see "Against SDPA without the copies", which is what the README quotes.
> Neither times the paged kernel
> (`paged_decode_attention`); its op-level timings are against SDPA over K/V
> gathered beforehand (`results/verify_attn_bench_t4.json`, `per_row`) and
> alone in a CUDA graph (`results/fused_attn_micro_t4_*.json`,
> `attn_only`). This file keeps the design and the failed attempts.

The 16%-of-vLLM gap in the original numbers had one owner: decode attention ran
as `repeat_kv` copies plus unfused SDPA over a contiguous gather of the paged
pool, all orchestrated from Python. This writes that path out of existence: a
fused decode-attention kernel in Triton, one for contiguous KV and one that
indexes the paged pool through the block table directly, with split-K
flash-decoding for the small-batch regime.

## Shape of the kernel

One program per (sequence, head). The program holds the single query row,
streams K/V tiles of `BLOCK_L` tokens, and maintains an online softmax: running
max `m`, denominator `l`, and an fp32 accumulator, so the full score row never
exists in memory. GQA is native: head `h` reads kv-head `h // (H/H_kv)`, which
deletes the `repeat_kv` materialization entirely (a 7x copy for Qwen2.5-0.5B's
14:2 head ratio). The paged variant computes each token's pool slot as
`table[pos // block_size] * block_size + pos % block_size` and loads straight
from the flat pool; there is no gather step and no cross-sequence padding,
because each program walks only its own sequence's true length.

Split-K (flash-decoding): at B=1 this grid puts 14 programs on a 40-SM T4 and
the GPU starves. `NUM_SPLITS` programs share one (sequence, head), each
reducing a chunk into partial `(m, l, acc)`; a second one-launch kernel merges
the partials with the standard log-sum-exp combine.

## Measured: the contiguous-KV kernel (T4, fp16, H=14, H_kv=2, D=64, T=2048)

| B | sdpa+repeat_kv | kernel | splits | speedup |
|---|---|---|---|---|
| 1 | 0.429 ms | 0.085 ms | 8 | 5.1x |
| 4 | 0.735 ms | 0.115 ms | 4 | 6.4x |
| 8 | 1.200 ms | 0.181 ms | 2 | 5.9x |
| 16 | 1.432 ms | 0.234 ms | 1 | 6.7x |
| 32 | 2.905 ms | 0.412 ms | 1 | 7.9x |

### What the baseline includes

Each baseline call in `bench/kernel_bench.py` (`run_sdpa`) makes two
`repeat_interleave` copies, taking keys and values from 2 KV heads to 14
query heads, and then calls SDPA on the copies. Both parts are timed, and the
JSON does not split them. So the table and the committed JSON compare the
contiguous kernel with `repeat_kv` + SDPA, not with SDPA alone. The next
section has SDPA without the copies.

2027-01-01: line 33 of `results/summary.txt`, "decode kernel vs sdpa", holds
the same committed times, so its baseline is also `repeat_kv` + SDPA with the
copies timed. That file is kept as its run wrote it; `scripts/gpu_run.py` names
the baseline in full from now on.

The copies are avoidable in PyTorch. For a one-token decode step, the 7 query
heads that share a KV head can be passed to SDPA as 7 query rows against that
head's keys, with nothing copied. At a one-token step transformers 5.25.1, the
version in `uv.lock`, does this or passes `enable_gqa=True`; it still copies
under `torch.compile` with a mask. With `enable_gqa=True` SDPA's backend
decides: in PyTorch 2.15.0 the memory-efficient backend on CUDA takes the KV
heads as stored, and the math backend copies them. So part of the speedup here
is the kernel against a path that current PyTorch code need not take.

### Against SDPA without the copies (2027-01-02)

The same kernel, shape and GPU type, timed in two passes with the arm order
reversed in the second (`results/kernel_fair_t4/`; the prediction and the
outcome are in docs/kernel_fair_t4.md). Each speedup is the baseline's median
over the contiguous kernel's, first pass then second. Faster means the ranges
over 12 rounds do not overlap and both passes agree; anything else is level.

| B | kernel | SDPA, nothing copied | speedup | result | `repeat_kv` + SDPA, copies timed | speedup |
|---|---|---|---|---|---|---|
| 1 | 0.106 / 0.105 ms | 0.125 / 0.125 ms | 1.18x / 1.19x | level | 0.188 / 0.188 ms | 1.76x / 1.78x |
| 4 | 0.105 / 0.105 ms | 0.158 / 0.162 ms | 1.49x / 1.54x | kernel faster | 0.363 / 0.379 ms | 3.44x / 3.61x |
| 8 | 0.112 / 0.123 ms | 0.211 / 0.200 ms | 1.87x / 1.62x | level | 0.666 / 0.763 ms | 5.93x / 6.19x |
| 16 | 0.193 / 0.227 ms | 0.220 / 0.199 ms | 1.13x / 0.87x | level | 1.437 / 1.533 ms | 7.43x / 6.73x |
| 32 | 0.375 / 0.447 ms | 0.278 / 0.240 ms | 0.74x / 0.53x | PyTorch faster | 2.995 / 3.059 ms | 7.99x / 6.84x |

- **The lead was mostly the copies.** With nothing copied, the kernel wins at
  batch 4 only, and PyTorch wins at batch 32.
- **The old figure's batch 1 did not reproduce.** The kernel is 1.76x to 1.78x
  over `repeat_kv` + SDPA there, copies timed, against 4.4x in
  `results/kernel_bench.json`. At batch 32 it is 6.8x to 7.9x, in line with
  the old 7.7x.
- **Why batch 1 moved, as far as the data shows.** In both passes the first
  timing of `repeat_kv` + SDPA took 0.439 ms, and it settled at 0.19 ms. The GPU clock read 585 MHz before
  that cell and 1,590 MHz after it. The old bench timed this baseline first
  and once, at 0.437 ms, and timed the contiguous kernel after it. That fits a
  baseline timed before the clock had risen, but the old run did not record
  its clock.

Launch parameters were swept on the T4 (`make` target `tune`): 256-token tiles
win nearly everywhere, and modest split counts beat aggressive ones. sm_75 has
no `cp.async`, so software pipelining buys nothing; the whole game is tile
size, warp count, and split count.

End-to-end (the ladder, open-loop Poisson, rate 16): `continuous_fused` 287.8
tok/s = 10.5x naive (vs 271.6 for sdpa continuous), and `paged_fused` 276.3 vs
229.0 for gather-paged. The second number is the interesting one: paging used
to cost 16-19% of throughput against the contiguous engine, all of it the
per-step gather + unfused attention. With the kernel reading the pool directly,
the penalty is gone and paged keeps its 68%->4% fragmentation win for free.

## Two things that went wrong, on purpose kept in the record

**The merge that ate the split.** The first split-K implementation merged
partials with ~6 torch ops on the host. Six kernel launches at decode sizes
cost more than the split saved: B=1 went 0.171 ms -> 0.301 ms. Fusing the merge
into a single Triton launch flipped it to 0.089 ms. Launch overhead is not a
detail at these sizes; it is the budget.

**The fp16 tie.** The model-level oracle initially "failed": one token in 192
differed from the SDPA baseline. Teacher-forced diagnosis showed the flip sat
at a step where SDPA's own top1-top2 logit margin was exactly 0.0 — a true
fp16 tie, which argmax resolves by reduction order, and this kernel reduces in
a different order than SDPA. Token-identity across different reduction orders
is an invalid oracle. The correctness contract is now: op-level allclose
against SDPA (26 cases), plus teacher-forced model-level agreement where every
disagreement must sit at a provable near-tie (margin < 1e-3); a flip with a
real margin still fails the build.

## The knee moved

The crossover study measures engine-level decode throughput vs batch at
S=2048. With SDPA the curve kneed at B~4, ten times below the roofline's
B*=39. Through the kernel:

| B | sdpa tok/s | kernel tok/s |
|---|---|---|
| 1 | 28 | 32 |
| 4 | 109 | 126 |
| 8 | 148 | 246 |
| 16 | 162 | 495 |

SDPA scales 5.8x from B=1 to 16; the kernel scales 15.5x, near-linear, and the
knee detector finds no saturation anywhere in the measurable range (B=32 OOMs
in the sdpa prefill, not the kernel). The old knee was never memory bandwidth;
it was the attention path's own overheads, and removing them puts the
measured curve back on the roofline's shape.

## What the remaining gap is

Decode on a T4 at short contexts is launch- and Python-bound before it is
bandwidth-bound: a step is ~200 kernel launches plus the transformers Python
stack, and the attention kernel is now a small slice of it. The ladder says
the same thing: op-level the contiguous kernel wins 5-8x over `repeat_kv` +
SDPA, copies timed, end-to-end the fused engines
gain ~5-20% because attention was one slice of the step. The next factor is
not a better attention kernel; it is removing per-step launch and dispatch
overhead (CUDA graphs) and the scheduler's Python (the C++ hot path).

## CUDA graphs closed most of it

Capturing the fused decode step in a CUDA graph (one graph per batch bucket,
static buffers, replay per step) measured:

| ctx | B | eager ms | graph ms | speedup |
|-----|----|---------|----------|---------|
| 128  | 1  | 34.0 | 9.4  | 3.6x |
| 128  | 16 | 33.0 | 9.4  | 3.5x |
| 1024 | 1  | 35.1 | 9.8  | 3.6x |
| 1024 | 16 | 33.5 | 12.7 | 2.6x |

The eager step really was about three quarters launch overhead. Serving
through it, p50 inter-token latency falls 34.2 to 9.2 ms and p90 69.9 to 9.9.
End to end it is the largest single jump in the project: the graphed engine
does 578.3 tok/s peak in the ladder (23.7x naive, 34% of vLLM's 1,715 on the
same T4) against 251.7 for the eager fused engine, confirmed past the noise
floor at +88.7% over 5 runs, and its TTFT p99 of 574 ms is better than
vLLM's 966 ms on this workload. GPU utilization finally looks like a served
GPU: 94-95% peak against the eager engine's 37%.

Three details made the capture correct rather than merely fast. The paged
kernel bounds its loop with the per-row length loaded from a device tensor,
so a recorded graph tracks sequence growth with no re-capture. Split-K is
pinned to 1 during capture, because the split variant sizes its chunks from
a host value a recording would fossilize at the capture-time length. And
transformers' mask builder allocates a device scalar mid-forward, which CUDA
forbids during capture; the fused decode never reads that mask (the kernel
masks by length), so the mask interface returns None while capturing.
Equivalence held: the graphed engine is token-identical to the eager fused
engine, mid-stream admissions included.
