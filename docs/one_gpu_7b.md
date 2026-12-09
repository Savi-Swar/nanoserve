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
