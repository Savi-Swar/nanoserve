# A 7B model on one GPU against vLLM

Status: PREDICTION, written and committed before the run. Nothing below this
heading's "Prediction" section is changed after the run; the result goes in
its own section underneath, and any miss is reported as a miss.

The roadmap's spring row asks for 90% of vLLM's throughput on a 7B to 8B
model at concurrency 32 on one GPU. Every 7B number in this repo so far was
taken on two T4s with pipeline parallelism, because `Qwen/Qwen2.5-7B-Instruct`
in fp16 (15.2 GB) does not fit one 16 GB card. This run puts it on one 24 GB
card.

## Setup

- Card: one NVIDIA L4 (24 GB GDDR6, 300 GB/s peak memory bandwidth, 72 W
  board power, Ada, sm_89) on Modal, 4 CPU cores and 32 GB of host memory
  (the model is loaded through host memory once per nanoserve start).
- Model: `Qwen/Qwen2.5-7B-Instruct`, fp16 for both servers (vLLM is started
  with `--dtype float16` by `bench.compare`, nanoserve defaults to fp16 on
  CUDA).
- Servers: vLLM `0.34.0` with its prefix cache (its default) and plain
  greedy decoding, against nanoserve's `paged_fused_graph_compiled` with its
  prefix cache, captured prefill and the fused rotary/KV-write/attention
  launch (`NANOSERVE_GRAPH_PREFILL=1 NANOSERVE_FUSED_ATTN=1`), the
  configuration that measured 1.11x vLLM on the T4 with the 1.5B model
  ([report](report.md#fused-attention-against-vllm)).
- Memory budgets, as `bench.compare` starts the two servers. vLLM:
  `--max-num-seqs 32 --max-model-len 2048 --gpu-memory-utilization 0.85`,
  which leaves it about 3 to 4 GiB of KV after its 14.2 GiB of weights,
  room for 55,000 to 75,000 tokens at 57 KB each. nanoserve: `--max-batch 32` and a KV pool
  that `bench.compare` sizes to 32 rows of the workload's prompt ceiling
  plus 128 tokens, plus 32 blocks of slack (576 blocks or 9,216 tokens for
  short prompts, 1,600 or 25,600 for shared prefix). Both hold the KV of all
  32 rows at once, so neither is limited by KV at concurrency 32, and
  neither preempts. The budgets are not equal in bytes. Raising nanoserve's
  pool to vLLM's would only leave blocks unused.
- Script: `scripts/one_gpu_7b.py`, which clones a pinned commit and runs
  `scripts/repro_t4.py` with `NANOSERVE_MODEL=Qwen/Qwen2.5-7B-Instruct` and
  the parts `setup,cuda,short_fused,headline_fused,summary`.
- Workloads, three runs per cell, concurrency 8 and 32, both server orders:
  - `short_fused`: the `short` prompts (the workload of the README's main
    comparison table). Short prompts never reach nanoserve's 128-token
    minimum for reusing cached blocks, so its cache does nothing here; vLLM
    keeps its own on.
  - `headline_fused`: the `shared-prefix` prompts (32 prompts behind one
    ~300-token preamble).
- `cuda`: `tests/test_fused_rope_attention.py` on the card, now with the 7B
  attention shape (28 query heads, 4 KV heads, head dim 128) among its
  cases; a skipped test fails the part.

## Prediction

Decode on this card is bound by memory bandwidth at every batch size here.
At batch 32 a step does 32 multiply-adds per weight it reads, against about
400 that the L4's fp16 tensor cores (121 TFLOPS dense) can do in the time
it takes to read one weight at 300 GB/s. A step reads the weights once:
28 layers of 233.1M parameters plus the 545M-parameter output projection,
7.07B parameters, 14.1 GB in fp16. The T4 read the 1.5B model's 3.087 GB in
12.73 ms at its best copy bandwidth, 76% of its 320 GB/s peak. At 76% to 90%
of the L4's peak, the 7B weights take 52 to 62 ms per step. KV reads add
about 1 ms per step on the short prompts at batch 32 and about 3 ms on the
shared-prefix ones (57 KB per token).

1. **Both servers fit.** nanoserve needs about 15.5 to 16.5 GiB at its
   peak (weights 14.2 GiB; the KV pool `bench.compare` sizes for 32 rows,
   0.5 GiB for short prompts and 1.4 GiB for shared prefix; the rest for
   activations, graphs and compiled kernels); vLLM is started at `--gpu-memory-utilization 0.85`.
   No server start fails for memory.
2. **vLLM's throughput.** TPOT p50 of 60 to 68 ms at concurrency 32 and 58
   to 64 ms at 8. On the T4, vLLM's served throughput was 94% to 95% of
   32 / TPOT at concurrency 32 and 96% to 98% of 8 / TPOT at 8. Carried over,
   that gives 442 to 507 tok/s at concurrency 32 (0.94 × 32 / 68 ms to
   0.95 × 32 / 60 ms) and 120 to 135 at 8 (0.96 × 8 / 64 ms to
   0.98 × 8 / 58 ms).
3. **Short prompts, concurrency 32: nanoserve at 0.95 of vLLM, 80% interval
   0.88 to 1.00.** On the T4 with the 1.5B model, short prompts, the
   compiled engine without captured prefill (commit `3f9a49c`) had a TPOT
   3.3 ms above vLLM's at concurrency 32 and 3.5 ms at 8 (26.7 against
   23.4, 19.9 against 16.4). With captured prefill on (commit `f527d6b`,
   the configuration closest to this run's), the gap was 1.5 to 1.6 ms:
   24.9 against 23.4 and 23.5 at 32, and 18.0 against 16.4 and 16.5 at 8.
   This run adds the fused attention launch, which has no T4 short-prompt
   measurement. A 1.5 ms gap on a 64 ms step alone would give about 0.98.
   The point is kept lower at 0.95 because the GPU kernel part of the gap
   grows with the model (below) and the fused launch on short prompts is
   unmeasured. That gap is small kernels the GPU
   runs outside the GEMMs and attention, plus serving-loop time on the host.
   The host part does not grow with the model and is hidden behind a longer
   step by the overlapped loop. The kernel part grows with the hidden size
   (2.3 times the 1.5B's). The GEMM floor grows 4.6 times. So the gap stays
   a few milliseconds on a step of about 64 ms. The roadmap's 90% is
   predicted to be met. The interval reaches below it.
4. **Short prompts, concurrency 8: 0.95, 80% interval 0.88 to 1.00**, for
   the same reason.
5. **Shared prefix, concurrency 32: 1.03, 80% interval 0.95 to 1.10.** The
   T4 lead (1.11x) came from decode: nanoserve's TPOT was 24.4 ms against
   vLLM's 27.3. KV per token is twice the 1.5B's, but the weights are 4.6
   times larger, so attention is a smaller share of the step and whatever
   lead nanoserve has there shrinks as a share of throughput. The 1.15x of
   the roadmap's last row is not expected here.
6. **Shared prefix, concurrency 8: 1.00, 80% interval 0.94 to 1.06.** The
   T4 was level there (1.002 and 1.007).
7. **TTFT p50 at concurrency 32 stays vLLM's.** nanoserve's prefill is the
   transformers forward under captured graphs; vLLM's is its own. On the T4,
   nanoserve's TTFT p50 at 32 was 1.4 times vLLM's on shared prefix (210
   against 153 ms). Predicted here: 1.2 to 1.8 times, on both workloads.
8. **Text.** fp16 greedy on two different kernel stacks diverges on some
   prompts. For each cell, the number of prompts with the same text from
   both servers stays at or below each server's agreement with itself.
9. **Time.** About 75 minutes on the card, most of it server starts (vLLM's
   compile and graph capture, nanoserve's model load, inductor compile and
   graph capture per bucket). Each of the four compare sessions is
   capped at 30 minutes, and the run is asked for with a 150-minute cap.

A ratio counts as a lead or a deficit only when the three-run min-max
ranges of the two servers do not overlap. Otherwise the cell is reported as
level.

Amended before the run (2026-12-09, after review, no measurement yet): the
band in prediction 2 restated from its own arithmetic (it was 430 to 520
and 115 to 138); prediction 3 names the T4 session its 3.3 ms comes from
and adds the closer `f527d6b` gap; the time cap in prediction 9 raised
from 120 to 150 minutes, since four 30-minute compare caps alone reach 120. The point predictions and intervals of
predictions 3 to 6 are unchanged.

## Result

Measured on 2026-12-09 on Modal, one NVIDIA L4 (23,034 MiB, driver
620.70.06, 72 W power limit), at commit `7499ead` with a clean tree. Every
part exited 0, and the `cuda` part ran 34 tests with none skipped
([cuda_tests.xml](../results/one_gpu_7b/cuda_tests.xml)). The run
files and all 16 server logs are in
[results/one_gpu_7b/](../results/one_gpu_7b/).

**The roadmap's row is met on both workloads.** At concurrency 32, with a 7B
model on one 24 GB GPU, nanoserve served 0.970 and 0.967 of vLLM's tokens/s
on short prompts and 0.921 and 0.922 on shared prefix (vLLM first, then
nanoserve first). Even nanoserve's slowest run against vLLM's fastest gives
0.912 on shared prefix. vLLM is ahead in every cell, with ranges apart.
nanoserve does not lead anywhere on this card, and on shared prefix it is
further behind than predicted.

Rows that do not say "short prompts" are the shared-prefix workload
(`headline_fused`).

<!-- one-gpu-7b-tables:start -->
| Concurrency | Order | nanoserve with prefix cache, tok/s | vLLM, tok/s | Ratio | Ranges |
|---|---|---|---|---|---|
| 8 | vllm first, fused attention | 130.4 (130.2-130.5) | 135.1 (134.5-135.5) | 0.965 | apart |
| 8 | nanoserve first, fused attention | 130.4 (130.3-130.5) | 135.1 (134.3-135.5) | 0.966 | apart |
| 8 | vllm first, short prompts, fused attention | 133.7 (133.6-133.7) | 136.2 (136.1-136.3) | 0.981 | apart |
| 8 | nanoserve first, short prompts, fused attention | 133.7 (133.7-133.7) | 136.5 (136.4-136.5) | 0.980 | apart |
| 32 | vllm first, fused attention | 442.1 (441.0-442.9) | 479.8 (472.5-483.7) | 0.921 | apart |
| 32 | nanoserve first, fused attention | 442.4 (441.6-443.1) | 479.7 (472.6-483.3) | 0.922 | apart |
| 32 | vllm first, short prompts, fused attention | 477.5 (477.2-478.0) | 492.1 (491.6-492.6) | 0.970 | apart |
| 32 | nanoserve first, short prompts, fused attention | 477.6 (477.5-477.8) | 493.8 (493.4-494.5) | 0.967 | apart |

| Concurrency | Order | TTFT p50 ms, nanoserve | TTFT p50 ms, vLLM | TTFT ranges | TPOT p50 ms, nanoserve | TPOT p50 ms, vLLM | TPOT ranges |
|---|---|---|---|---|---|---|---|
| 8 | vllm first, fused attention | 245.3 (235.7-261.1) | 210.0 (180.9-267.8) | overlap | 59.9 (59.9-59.9) | 58.1 (58.1-58.2) | apart |
| 8 | nanoserve first, fused attention | 244.0 (236.8-257.5) | 211.2 (179.6-272.2) | overlap | 59.9 (59.9-59.9) | 58.1 (58.1-58.1) | apart |
| 8 | vllm first, short prompts, fused attention | 217.2 (215.5-218.3) | 180.6 (179.7-181.2) | apart | 58.6 (58.6-58.6) | 57.8 (57.8-57.8) | apart |
| 8 | nanoserve first, short prompts, fused attention | 216.7 (215.5-217.4) | 180.5 (180.1-181.1) | apart | 58.6 (58.6-58.6) | 57.7 (57.7-57.7) | apart |
| 32 | vllm first, fused attention | 426.4 (413.7-444.0) | 270.2 (237.0-301.3) | apart | 69.5 (69.3-69.5) | 64.4 (64.4-64.5) | apart |
| 32 | nanoserve first, fused attention | 416.0 (409.4-422.7) | 287.9 (270.3-316.9) | apart | 69.5 (69.3-69.6) | 64.4 (64.3-64.4) | apart |
| 32 | vllm first, short prompts, fused attention | 350.5 (344.1-354.3) | 275.8 (254.1-292.8) | apart | 64.7 (64.7-64.7) | 63.1 (63.1-63.1) | apart |
| 32 | nanoserve first, short prompts, fused attention | 348.2 (346.2-351.1) | 264.3 (252.5-272.5) | apart | 64.7 (64.7-64.7) | 63.0 (63.0-63.0) | apart |

| Compared | c8: same text | c8: a text in common | c32: same text | c32: a text in common |
|---|---|---|---|---|
| vLLM and nanoserve, headline vllm first, fused attention | 25 of 32 | 29 of 32 | 23 of 32 | 30 of 32 |
| vLLM with itself, headline vllm first, fused attention | 30 of 32 | - | 25 of 32 | - |
| nanoserve with itself, headline vllm first, fused attention | 29 of 32 | - | 27 of 32 | - |
| vLLM and nanoserve, headline nanoserve first, fused attention | 25 of 32 | 28 of 32 | 23 of 32 | 29 of 32 |
| vLLM with itself, headline nanoserve first, fused attention | 32 of 32 | - | 28 of 32 | - |
| nanoserve with itself, headline nanoserve first, fused attention | 28 of 32 | - | 27 of 32 | - |
| vLLM and nanoserve, headline vllm first, short prompts, fused attention | 31 of 32 | 32 of 32 | 21 of 32 | 32 of 32 |
| vLLM with itself, headline vllm first, short prompts, fused attention | 31 of 32 | - | 25 of 32 | - |
| nanoserve with itself, headline vllm first, short prompts, fused attention | 32 of 32 | - | 25 of 32 | - |
| vLLM and nanoserve, headline nanoserve first, short prompts, fused attention | 31 of 32 | 32 of 32 | 24 of 32 | 31 of 32 |
| vLLM with itself, headline nanoserve first, short prompts, fused attention | 31 of 32 | - | 26 of 32 | - |
| nanoserve with itself, headline nanoserve first, short prompts, fused attention | 32 of 32 | - | 30 of 32 | - |

| Runs | Concurrency | SM clock mean, MHz | SM clock max, MHz | Power mean, W | Max temp, C | Runs with sw_power_cap |
|---|---|---|---|---|---|---|
| headline vllm first, fused attention: vLLM | 8 | 1,540 | 2,040 | 70.9 | 79.8 | 3 of 3 |
| headline vllm first, fused attention: nanoserve | 8 | 1,559 | 2,040 | 71.0 | 79.6 | 3 of 3 |
| headline nanoserve first, fused attention: vLLM | 8 | 1,524 | 2,040 | 70.7 | 79.7 | 3 of 3 |
| headline nanoserve first, fused attention: nanoserve | 8 | 1,546 | 2,040 | 70.9 | 79.8 | 3 of 3 |
| headline vllm first, short prompts, fused attention: vLLM | 8 | 1,531 | 2,040 | 70.8 | 79.8 | 3 of 3 |
| headline vllm first, short prompts, fused attention: nanoserve | 8 | 1,630 | 2,040 | 70.8 | 67.6 | 3 of 3 |
| headline nanoserve first, short prompts, fused attention: vLLM | 8 | 1,659 | 2,040 | 70.7 | 65.2 | 3 of 3 |
| headline nanoserve first, short prompts, fused attention: nanoserve | 8 | 1,652 | 2,040 | 70.9 | 66.5 | 3 of 3 |
| headline vllm first, fused attention: vLLM | 32 | 1,314 | 2,040 | 69.9 | 79.4 | 3 of 3 |
| headline vllm first, fused attention: nanoserve | 32 | 1,426 | 2,040 | 70.0 | 80.1 | 3 of 3 |
| headline nanoserve first, fused attention: vLLM | 32 | 1,332 | 2,040 | 70.0 | 79.9 | 3 of 3 |
| headline nanoserve first, fused attention: nanoserve | 32 | 1,435 | 2,040 | 70.0 | 79.9 | 3 of 3 |
| headline vllm first, short prompts, fused attention: vLLM | 32 | 1,407 | 2,040 | 69.8 | 72.0 | 3 of 3 |
| headline vllm first, short prompts, fused attention: nanoserve | 32 | 1,498 | 2,040 | 69.8 | 65.8 | 3 of 3 |
| headline nanoserve first, short prompts, fused attention: vLLM | 32 | 1,474 | 2,040 | 69.6 | 62.5 | 3 of 3 |
| headline nanoserve first, short prompts, fused attention: nanoserve | 32 | 1,495 | 2,040 | 69.8 | 66.9 | 3 of 3 |
<!-- one-gpu-7b-tables:end -->

### Scored against the prediction

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| 1 | Both servers fit; nanoserve peaks at 15.5 to 16.5 GiB | All 16 server starts came up and served. vLLM's KV cache was 3.28 to 3.72 GiB, or 61,440 to 69,632 tokens (stated: 3 to 4 GiB, 55,000 to 75,000). nanoserve's pool was 576 blocks on short prompts and 1,600 on shared prefix at concurrency 32, as stated. nanoserve's peak GPU memory was not recorded | Fit met. The peak was not measured, so it is not scored |
| 2 | vLLM TPOT of 60 to 68 ms at 32 and 58 to 64 at 8; 442 to 507 tok/s at 32 and 120 to 135 at 8 | TPOT of 63.0 to 64.4 ms at 32 and 57.7 to 58.1 at 8; 479.7 to 493.8 tok/s at 32 and 135.1 to 136.5 at 8 | Met at 32. **Missed at 8**: TPOT on short prompts sat up to 0.3 ms below the band, and tok/s was above the band in all four cells |
| 3 | Short prompts at 32: 0.95, interval 0.88 to 1.00 | 0.970 and 0.967 | Within the interval. The point was 2 points low |
| 4 | Short prompts at 8: 0.95, interval 0.88 to 1.00 | 0.981 and 0.980 | Within the interval. The point was 3 points low |
| 5 | Shared prefix at 32: 1.03, interval 0.95 to 1.10 | 0.921 and 0.922 | **Missed**, below the interval. The predicted lead is a deficit |
| 6 | Shared prefix at 8: 1.00, interval 0.94 to 1.06 | 0.965 and 0.966 | Within the interval, but a deficit with ranges apart, not level |
| 7 | nanoserve's TTFT p50 at 32 is 1.2 to 1.8 times vLLM's | 1.27 and 1.32 times on short prompts, 1.58 and 1.45 on shared prefix, ranges apart | Met |
| 8 | The two servers share a text no more often than either agrees with itself | Holds in all 8 cells | Met |
| 9 | About 75 minutes, 30-minute compare caps, a 150-minute cap | Setup took 5.7 minutes and the parts after it 61.8, plus a weight fetch between them that was not timed. Each compare session took 14.3 to 17.1 minutes | Met |

Prediction 2's tok/s band at concurrency 8 missed for two reasons: vLLM's
step there was at or under the bottom of its TPOT band, and vLLM served more
of its decode rate on this card than on the T4. It delivered 0.981 to 0.984 of
8 / TPOT at 8 and 0.965 to 0.972 of 32 / TPOT at 32, above the T4 shares
the band carried over (0.96 to 0.98 and 0.94 to 0.95). At 32 the TPOT was
low enough in its band that the tok/s band still held.

### Where the shared-prefix deficit comes from

The deficit is in the decode step. At concurrency 32, nanoserve's TPOT was
5.0 to 5.1 ms above vLLM's on shared prefix, against 1.6 to 1.7 ms on short
prompts. The shared-prefix prompts carry about 300 more tokens of context
per row. That longer context added 4.73 ms to nanoserve's step at 32 and
1.30 to 1.36 ms to vLLM's. At 8 it added 1.31 to 1.32 ms against 0.30 to
0.43. So nanoserve pays several times what vLLM pays for each extra token of
context read. On the T4 with the 1.5B model it was the other way round:
nanoserve's step was the faster one (24.4 ms against vLLM's 27.3 and
27.5 in the two orders), and prediction
5 assumed that lead would carry over and shrink. Instead it reversed.

Why it reversed is not measured here. The fused attention kernel's
microbenchmark (`bench/fused_attn_bench.py`, which has a case at the 7B
attention shape) has not been run on an L4. That is the next measurement.

On short prompts, the gap of 1.6 to 1.7 ms at 32 and 0.8 to 0.9 ms at 8 is
close to the `f527d6b` T4 gap that prediction 3 cites. That gap was 1.4 to
1.6 ms, not the 1.5 to 1.6 the prediction states: in
`gprefill_t4_short_on_vllm`, nanoserve's 24.9 ms was 1.4 above vLLM's 23.5.
The point of 0.95 was too low. The 0.98 that the T4 gap alone gave was
closer.

### Conditions and limits

- Every one of the 48 runs, on both servers, was held at the card's power
  limit (`sw_power_cap`, mean power 69.6 to 71.0 W), with mean SM clocks
  of 1,314 to 1,659 MHz per group of runs. Both servers ran under the same cap. These
  are numbers for an L4 at its power limit, which is how an L4 runs under
  load.
- The machine-state checks read zeros in Modal's sandbox, so these files do
  not show that the host was quiet. The sandbox showed 20 CPUs; Modal
  reserved 4 for the run.
- One session, three runs per cell. The rows are apart, but a second
  session on another L4 has not been run.
- The `gguf` field in each comparison file's environment block is
  `bench.compare`'s default; llama.cpp did not run.
