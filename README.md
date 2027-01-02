# nanoserve

[![CI](https://github.com/Savi-Swar/nanoserve/actions/workflows/ci.yml/badge.svg)](https://github.com/Savi-Swar/nanoserve/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Savi-Swar/nanoserve/blob/main/notebooks/nanoserve_gpu.ipynb)

An LLM inference server built from scratch: continuous batching, a paged KV
cache, a Triton decode kernel and CUDA graphs, behind an OpenAI-compatible
HTTP API.

## Results

| what | result | baseline | source |
|---|---|---|---|
| Throughput, engine ladder (T4, Qwen2.5-0.5B; open-loop Poisson arrivals, 32 requests of 48-token outputs, each engine's peak across 4, 8 and 16 req/s) | **578.3 tok/s, 23.6x** | 24.4 tok/s, one request at a time; vLLM's run in that session served another workload, so no ratio is drawn from it (on a matched workload: 0.86 of vLLM, an interval that includes parity, below; vLLM's version was not recorded) | [summary.txt](results/summary.txt), one run per engine; the ratio is the lowest its rounded figures allow ([the ladder](#results-on-a-t4-gpu)) |
| Decode-attention kernel, contiguous KV (Triton, T4) | At op level, against PyTorch SDPA with nothing copied: **1.49x faster at batch 4**, level at batch 1, 8 and 16, and slower at batch 32, where PyTorch is 1.35x to 1.87x faster | PyTorch SDPA with no key or value copied; the faster, at each batch, of two calls: the 7 query heads that share a KV head passed together, or `enable_gqa=True`, on a backend that takes the KV heads as stored. One session on one T4. Faster means the ranges over 12 rounds do not overlap, in both of two passes. 2048-token context, 14 heads over 2 KV heads with head dimension 64 (Qwen2.5-0.5B's shape). The old row's baseline copied every key and value; see [docs/kernel.md](docs/kernel.md) | [summary.json](results/kernel_fair_t4/summary.json), [docs/kernel_fair_t4.md](docs/kernel_fair_t4.md) |
| Speculative decoding vs vLLM (T4, Qwen2.5-1.5B-Instruct, concurrency 1; the grounded-edit workload, copy-heavy passages of 282 to 319 tokens asked back with a rename, 256-token outputs; the `spec_graph` engine) | **0.969 to 0.980 of vLLM's tok/s**, vLLM ahead, with each server's draft length tuned (k=12 for both) and vLLM decoding plain greedy, over two sessions; an earlier session, before vLLM's decoding was fixed and with its draft length untuned, put it at 1.01x to 1.04x | vLLM `0.34.0` with its own n-gram speculation, same session, both orders | [draft-length outcome](docs/draftk.md#outcome-2026-12-13), [earlier stepsplit summary](results/stepsplit_t4_summary.json) |
| Time to first token at concurrency 1, on prompts neither server has seen (Kaggle T4, Qwen2.5-1.5B-Instruct, grounded-edit, the `spec_graph` engine at commit `09cb0bb` against vLLM `0.34.0` with n-gram speculation, before the captured prefill existed; the earlier session of the row above) | **70.3 ms** | vLLM: 90.8 ms, with its prefix cache on, which cannot help on a prompt's first sight; on repeated prompts it likely answers from that cache, in 44.6 ms | [stepsplit summary](results/stepsplit_t4_summary.json) |
| Time to first token at concurrency 1 after the admit fix, vLLM's prefix cache off so neither server answers from a cache (warm runs; the same GPU, model, workload and engines as the row above, in the next Kaggle session, commits `09cb0bb` and `fad1652`) | **66.5 ms, 28% lower than vLLM with its cache off** | vLLM: 93.5 ms; with its prefix cache on, on repeated prompts, 44.5 ms, so on repeated prompts vLLM's first token comes sooner | [TTFT summary](results/ttft_t4_kaggle_summary.json) |
| Shared-prefix serving vs vLLM (T4, Qwen2.5-1.5B-Instruct, concurrency 32, both servers caching prefixes, vLLM decoding plain greedy) | **1.10x vLLM's tok/s** in both orders with the fused attention launch on, ranges apart; level with vLLM at concurrency 8 | vLLM `0.34.0`, same session; with fused attention off, at most 1.05x in one session and 1.06x in another (rounded up, as the arm the 1.10x is set against) and 794.8 and 790.7 tok/s without nanoserve's cache; 1.07x and 1.08x, one per order, in an earlier session where vLLM ran a repetition penalty | [report](docs/report.md#fused-attention-against-vllm), [fused, vLLM first](results/repro_t4_fused/headline_fused_vllm_first.md), [fused, nanoserve first](results/repro_t4_fused/headline_fused_nanoserve_first.md), [off, vLLM first](results/plain_t4_shared_vllm_first.md), [off, nanoserve first](results/plain_t4_shared_nanoserve_first.md) |
| Short prompts vs vLLM (T4, Qwen2.5-1.5B-Instruct, the engine's defaults as of 2026-12-14, commit `fed90fd`, vLLM decoding plain greedy) | **96% and 97% of vLLM's tok/s at concurrency 8**, one per order, which meets the roadmap's 90%; 97% at 1 and 95% to 96% at 32; vLLM ahead with ranges apart in every cell. Later sessions measured these cells again under later defaults: with the captured prefill, 0.973 and 0.976 at 8 and 0.970 and 0.965 at 32, vLLM still ahead with ranges apart ([repeat](docs/ttft_repeat.md#2026-12-16-the-outcome)); concurrency 1 is the next row | vLLM `0.34.0`, same session; the same engine with the fused attention launch off, 0.895 and 0.899 of vLLM at 8; time to first token at concurrency 1 is 1.49 and 1.50 times vLLM's with the prefill eager; with the captured prefill, the default since, it is 0.84 times vLLM's in both orders of a later session, on a card that ran hot and slowed vLLM, so that session did not decide the row ([outcome](docs/gprefill_default_2.md#2026-12-14-the-outcome)); **run again on a card at its usual clock it is 0.98 and 0.98 times vLLM's, which meets the roadmap's 1.10** ([repeat](docs/ttft_repeat.md#2026-12-16-the-outcome)) | [prediction and outcome](docs/fused_default.md#2026-12-14-the-outcome), [summary](results/fused_default/summary.md) |
| Concurrency 1 vs vLLM (T4, Qwen2.5-1.5B-Instruct, short prompts, 128-token outputs, 3 runs per cell, the engine's defaults, which on a T4 include the skinny-GEMM table, vLLM decoding plain greedy) | **1.055x vLLM's tok/s at concurrency 1** in both orders, ranges apart, which meets the roadmap's 100%; without the table the same engine serves 0.979 of vLLM's in the same session | vLLM `0.34.0`, same session; measured with the table named by `NANOSERVE_GEMV_TABLE`, the setting the T4 default now applies ([default](docs/gemv_default.md)); at concurrency 8 it serves 0.977 and 0.976 of vLLM's, as it does without the table; one of the 8 prompts decodes to different text with it | [prediction and outcome](docs/gemv_c1.md#2026-12-18-the-outcome), [summary](results/gemv_c1/summary.json) |
| 7B on one GPU vs vLLM (L4, Qwen2.5-7B-Instruct, fp16, concurrency 32, both servers caching prefixes, tensor-core attention kernel, the engine's defaults) | **1.00x vLLM's tok/s on short prompts and 1.01x on shared prefix**, ranges apart in each order (1.00x to 1.01x); with the per-head kernel it was 0.98x and 0.97x on short prompts and 0.93x on shared prefix, vLLM ahead | vLLM `0.34.0`, same session; at concurrency 8, 0.99x on both workloads, vLLM ahead with ranges apart in each order | [report](docs/l4_pack_attn.md#result), [short, vLLM first](results/l4_pack_attn/short_pp_vllm_first.md), [shared, vLLM first](results/l4_pack_attn/headline_pp_vllm_first.md), [per-head run](docs/one_gpu_7b.md#result) |
| Tensor parallel, two GPUs vs one (L4, Qwen2.5-7B-Instruct, fp16, short prompts, concurrency 32, the compiled CUDA-graphed engine with the engine's defaults on both arms; measured before the LM head was split by vocabulary: every rank computed the full logits from a replicated head, with no gather, and `NANOSERVE_TP_VOCAB_HEAD=0` reproduces that arm) | **1.431x and 1.436x one L4's tok/s** in the two orders, ranges apart; the roadmap's 1.7x is missed | one L4, same engine, same session: 495.0 tok/s against 708.4 and 710.9; before the tensor-parallel path ran CUDA graphs, two L4s served 0.965 and 0.986 of one ([earlier outcome](docs/tp_l4.md#2026-12-16-the-outcome)) | [prediction and outcome](docs/tp_graph.md#2026-12-20-the-outcome), [summary](results/tp_graph_l4/summary.json) |
| 7B on two T4s vs vLLM (Kaggle, Qwen2.5-7B-Instruct, fp16, short prompts, concurrency 32, tensor parallel in both servers with the same KV pool and no prefix cache, the engine's defaults with the LM head split by vocabulary, measured with the full logits gather before the local argmax became the default at two ranks (`NANOSERVE_TP_LOCAL_ARGMAX=0` reproduces that arm); the two-GPU form of the 7B row, since on one T4 its 15.2 GB of fp16 weights leave no room for a KV pool) | **Not met: 90% reached on one host, not replicated on a second: 0.946x to 0.956x vLLM's tok/s over four rounds (median 0.952x) in the primary session; 0.871x and 0.885x in the secondary replication** ([the row's status](docs/tp7b_gap.md#the-rows-status-2026-12-23-after-the-replication)) | vLLM `0.34.0`, same session each time; greedy texts identical on 26 to 29 of 32 prompts per round in both sessions. On the primary host the 70 W power cap held vLLM's GPU 0 at a mean 652 MHz against nanoserve's 992; on the replication's host their clocks were close (vLLM at 0.86 and 0.90 of nanoserve's), and the ratio stayed at an earlier session's level before the split (0.872x to 0.923x, median 0.882x). On the primary host the split head alone saves about 1.79 ms of GPU (kernel) time per step (3.36 ms of GEMM less a 1.57 ms gather; 1.42 and 2.17 ms against the two replicated runs alone). Predictions: primary 3 of 8 items, replication 2 of 5 | [prediction and outcome](docs/tp7b_gap.md#the-outcome-2026-12-23), [the clocks](docs/tp7b_gap.md#the-clocks-2026-12-23-after-the-outcome), [replication](docs/tp7b_gap.md#the-replications-outcome-2026-12-23-secondary), [summary](results/tp7b_gap/summary.json), [replication summary](results/tp7b_gap/replication_summary.json), [earlier outcome](docs/tp7b_vllm.md#the-outcome-2026-12-23) |
| RL rollouts inside a GRPO loop (Kaggle, two T4s, Qwen2.5-0.5B base, GSM8K prompts sampled at temperature 1) | **1.86x Hugging Face generate's rollout tok/s** (round median; 1.70x to 1.90x per round, every nanoserve batch faster than every HF batch, in both orders) and **1.34x faster GRPO steps**, where the update is most of a step | HF `generate` on the same weights and sampling, default attention, not compiled | [rl_s1_t4.md](docs/rl_s1_t4.md) |
| Zero-RL on GSM8K with nanoserve's rollouts (Kaggle, two T4s, Qwen2.5-0.5B base, GRPO on GSM8K prompts, three seeds) | **GSM8K 0.381 → 0.528** greedy on the test set (mean over seeds; 0.519 to 0.539 per seed, each above the base's confidence interval), and MATH-500 0.168 → 0.253 without training on MATH | the same base model before training, evaluated the same way | [rl_s2_t4.md](docs/rl_s2_t4.md) |
| SimpleRL-Zoo's Qwen2.5-0.5B row, attempted (Kaggle, two T4s, Qwen2.5-0.5B base, GRPO on MATH levels 1 to 4 with nanoserve's rollouts, three seeds) | **Short of the paper's scores, as predicted:** GSM8K 0.457 against 0.495 and MATH-500 0.276 against 0.344, sampled, mean over seeds. Each step used a sixteenth of the paper's batch, and answers stopped at 512 tokens against its 8,192 in training. Against the base model, greedy: GSM8K 0.376 → 0.490 and MATH-500 0.146 → 0.255; part of that may be answer format | the paper's Table 1 (arXiv 2503.18892v3), and the same base model before training | [rl_dp1_t4.md](docs/rl_dp1_t4.md) |
| What RL changed inside the model (Kaggle, two T4s, Qwen2.5-0.5B; one seed of the zero-RL run above, retrained; linear probes and layer patching on its base and trained weights) | **Mixed, against the prediction, on a retrain that, unlike the run above, did not learn the boxed answer format (post hoc):** after RL, correctness is not decodable earlier (L90, the probe's near-peak position, is 13 before and 14 after; the interval includes no shift), and half the gain on newly solved problems comes back with the trained weights of just 3 adjacent layers starting in the first half, not a late window | 8 random sets of 3 trained layers: 0.377 to 0.477 of the gain, against 0.533 for the best window | [rl_s4_t4.md](docs/rl_s4_t4.md) |
| The same analysis on a retrain that boxes its answers (Kaggle, two T4s, Qwen2.5-0.5B; the row above's retrain, run again under the zero-RL run's evaluation schedule) | **As predicted, the row above's reading holds on a retrain that learned the boxed answer format:** 0.967 of its step-100 GSM8K answers are boxed (the row above's retrain: 0.230), at GSM8K 0.519; correctness is still not decodable earlier (L90 is 13 before and 13 after; the interval includes no shift), and half the gain on newly solved problems comes back with the trained weights of just 2 adjacent layers in the first half (layers 5 and 6). One run cannot tell the schedule from chance | 8 random sets of 2 trained layers: 0.206 to 0.469 of the gain, against 0.505 for the best window | [rl_s5_t4.md](docs/rl_s5_t4.md) |
| KV blocks leaked under cancellation | **0** in 1,500 allocator abort cycles on every CI run; the engine test (6 cycles on the CPU, Qwen2.5-0.5B) runs weekly (the scheduled run of 2026-12-28 passed) or on demand | | [tests/test_cancel.py](tests/test_cancel.py) |
| Upstream | a fix that frees `_re_block_ids` on aborted requests when `enable_return_routed_experts` is on, sent as a pull request (open, not merged as of 2026-12-30) | | [vllm-project/vllm#49684](https://github.com/vllm-project/vllm/pull/49684) |

Every number in this README maps to a committed result file through
[tests/readme_numbers.json](tests/readme_numbers.json), and CI fails on a
number with no source. What did not work, and where nanoserve trails, is in
[Limits and negative results](#limits-and-negative-results). The RL rows
are summed up on one page in [docs/rl_report.md](docs/rl_report.md).

**A caveat on every vLLM row above that was measured on
Qwen2.5-1.5B-Instruct.** Until 2026-12-08 `bench.compare` started vLLM
without `--generation-config vllm`, so vLLM took a repetition penalty of 1.1
from the model's `generation_config.json` and applied it on every step,
while nanoserve decoded plain greedy. vLLM's text therefore differed from
nanoserve's on every short and shared-prefix prompt. The flag is now passed. One session reran the short, shared-prefix and grounded-edit comparisons with it; there, on short prompts, the penalty cost vLLM at most 6.6% of its tokens per second, and on the other workloads its cost was not measured. Every vLLM row above from later sessions (speculative decoding, shared prefix, short prompts, concurrency 1, 7B on one GPU and on two) has vLLM decoding plain greedy. The two time-to-first-token rows were measured before the fix, with the penalty, and stand as measured. The "vLLM's decoding in
these comparisons" paragraph under
[Results on a T4 GPU](#results-on-a-t4-gpu) has the check, and the
paragraph after it the rerun.

## Quickstart

```bash
git clone https://github.com/Savi-Swar/nanoserve.git && cd nanoserve
uv sync                                   # .venv with torch, transformers, pytest
uv run python -m pytest -q                # the test suite on a tiny random model, no download
uv run python serve.py --engine paged --port 8000 --model Qwen/Qwen2.5-0.5B-Instruct
curl -s -XPOST localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":16}'
```

`serve.py` picks CUDA, else MPS (Apple Silicon), else CPU. On a CUDA GPU,
`--engine paged_fused_graph_compiled` runs the Triton kernel inside a
captured CUDA graph. [Running it](#running-it) and [Serving](#serving) have
the rest.

## What it is

**The question:** which published LLM-serving optimizations actually pay off
on realistic workloads, and by how much, when each is measured on its own
against a reference server on the same hardware?

nanoserve is a from-scratch inference server in Python and PyTorch built to
answer that. It has a continuous batcher, a paged KV cache, a Triton decode
kernel, CUDA graphs, and an OpenAI-compatible HTTP API. The models are stock
Qwen2.5 checkpoints. The T4 ladder and the audit use Qwen2.5-0.5B, the scale
runs use 1.5B and 3B, the runs on one or two L4s and the pipeline-parallel
runs use 7B, and the Mac
comparison serves 1.5B-Instruct. The scheduler, the layer that decides how
requests share the accelerator, is the part I built. The rest of the repo uses
it as an audit rig. Each lossless optimization (batching, paging, prefix
caching, prompt-lookup speculation) is checked token-exact against
single-sequence decoding before any speed number is taken. The lossy or
precision-sensitive ones (weight and KV quantization, fp16 draft-model
speculation, tensor parallelism) are measured against the base model
instead, and the sections below say how far each departs from it.

## Results on a T4 GPU

Everything in this section was measured on NVIDIA GPUs with fp16 weights in 2026, mostly on Kaggle T4s; where the text says so, on a Colab or Modal T4, on one or two L4s, or, for checks that need no GPU, on a Kaggle CPU or this Mac. The Mac benchmark does not reproduce any of it: vLLM does not run on
macOS, and the Triton kernel and CUDA graphs need CUDA.
[results/summary.txt](results/summary.txt) is the output of
`scripts/gpu_run.py` from 2026-08-31. The raw per-study JSON behind it was not
kept when that session ended, so summary.txt is the committed artifact for
every row that cites it. Those rows are single runs. The rows that cite a JSON
file use that file, and the text says how many runs it holds.

![throughput vs offered load](results/throughput_vs_rate.png)

_T4, Qwen2.5-0.5B, fp16: peak output tok/s per engine against offered load,
one run per point ([results/summary.txt](results/summary.txt),
2026-08-31)._

**The engine ladder.** Qwen2.5-0.5B on an open-loop Poisson load at 4, 8 and
16 req/s, with 32 requests and 48-token outputs. Each row is that engine's
peak across the rates, one run. Figures from `results/summary.txt` were
rounded to nearest by the original script, and the raw data was not kept.
So each ratio to naive here is the lowest that the rounded throughputs
allow, each taken at the far edge of its rounding (the script printed
23.7x for the last row).

| engine                           | peak throughput | vs naive  | TTFT p99   |
| -------------------------------- | --------------- | --------- | ---------- |
| naive                            | 24.4 tok/s      | 1x        | 62.8 s     |
| static batching                  | 126.3 tok/s     | 5.1x      | 7.4 s      |
| continuous batching              | 242.8 tok/s     | 9.9x      | 2.6 s      |
| paged KV (gather + SDPA)         | 206.0 tok/s     | 8.4x      | 3.4 s      |
| paged KV + Triton kernel         | 251.7 tok/s     | 10.2x     | 2.4 s      |
| continuous + Triton kernel       | 262.0 tok/s     | 10.7x     | 2.3 s      |
| **paged + kernel + CUDA graphs** | **578.3 tok/s** | **23.6x** | **0.58 s** |

The decode attention is hand-written in Triton, as two kernels with online
softmax, native GQA and split-K flash-decoding: one over contiguous KV, and
one that indexes the paged pool through the block table. At op level the
contiguous-KV kernel has little lead over PyTorch SDPA with nothing copied:
at a 2048-token context it is 1.49x faster at batch 4, level at batch 1, 8
and 16, and at batch 32 PyTorch is 1.35x to 1.87x faster
([results/kernel_fair_t4/summary.json](results/kernel_fair_t4/summary.json)).
Until 2027-01-02 this README gave a larger speedup, over SDPA on keys and
values copied 7 times inside the timed part; PyTorch does not need those
copies ([docs/kernel.md](docs/kernel.md)). That bench does
not time the paged kernel. The paged kernel's op-level timings are against
SDPA over K/V gathered beforehand
([results/verify_attn_bench_t4.json](results/verify_attn_bench_t4.json))
and alone in a CUDA graph
([results/fused_attn_micro_t4_short.json](results/fused_attn_micro_t4_short.json)). With SDPA the
measured decode-scaling knee sat at about batch 4, against a roofline
prediction of 39. With the kernel, throughput still scaled linearly at the
largest batch that fit
([results/crossover_triton.json](results/crossover_triton.json)). Capturing
the whole fused decode step in a CUDA graph removed the launch overhead that
dominated it. The step at batch 1 and a 128-token context falls from 33.9 ms
to 9.4 ms ([results/graph_bench.json](results/graph_bench.json)).
[docs/kernel.md](docs/kernel.md) has the details and the failed attempts.

**Against vLLM.** On a matched offered load (Poisson at 16 req/s, 32
requests, 48-token outputs, five runs per system), the graphed engine reached
543.8 ± 29.6 tok/s against vLLM's 631.1 ± 91.8, each a 95% Student-t
interval over the five runs, its half-width rounded up. That is a ratio of
0.86, with an interval of [0.71, 1.07], its ends rounded outward
([results/match.json](results/match.json)), so parity is not excluded. None
of these August files records vLLM's version
([results/match.json](results/match.json),
[results/vllm.json](results/vllm.json),
[results/vllm_3B.json](results/vllm_3B.json)), so it is not known. vLLM's spread comes mostly from its first run, 754.2 tok/s, 25% above the mean of its other four. The 0.80 under "What it found" is the
single-run version of this comparison. The 1,716 tok/s vLLM figure in
summary.txt is not comparable with the ladder: that vLLM run served 48
requests of 128 tokens ([results/vllm.json](results/vllm.json)) against the
ladder's 32 of 48, so no ratio or TTFT comparison is drawn from it. At 3B on
the matched workload, with one run per system, the graphed engine reached
232.0 tok/s against 386.2
([results/scale_serve.json](results/scale_serve.json),
[results/vllm_3B.json](results/vllm_3B.json)). [HANDOFF.md](HANDOFF.md)
tracks reproducing the vLLM rows on a GPU box.

**Same-session comparison against vLLM, December 2026.** One Kaggle
session, `Qwen/Qwen2.5-1.5B-Instruct` in fp16, the README's own harness
(`bench.compare`: greedy 128-token completions, five runs per cell), vLLM
`0.34.0` against `paged_fused_graph`, run twice with the server order
swapped. Every run started at a 1-minute load of 1.93 or below with no other
process over the harness's limits; the session's load was 5.08 when the
first comparison began. The files record commit `51ae345` (no dirty flag
existed then). nanoserve matches vLLM at concurrency 1
(108% and 109% of its tokens/s, within noise in both orders), with a higher
TTFT p50 (49 against 34 ms). It falls to 74% at concurrency 8 and to 52%
and 52% at concurrency 32 ([vLLM first](results/compare_t4_vllm_first.md),
[nanoserve first](results/compare_t4_nanoserve_first.md)). The roadmap's
90% of vLLM at concurrency 8 is not met.

**After the graph-bucket fix.** CUDA graphs had been captured only for
small batches, so concurrency 32 decoded eagerly. With buckets up to the
batch limit, a second Kaggle session (commit `bb5365c`, clean tree, same
harness, both orders; every run started at a 1-minute load of 1.9 or
below) measured 72% of vLLM at concurrency 32 in both orders (948.9 and
946.5 against 1,300.3 and 1,303.0 tok/s), with TPOT p50 31.8 and 31.9 ms
against vLLM's 23.5. Concurrency 8 stays at 72%
([vLLM first](results/compare_t4_vllm_first_v6.md),
[nanoserve first](results/compare_t4_nanoserve_first_v6.md)). Concurrency 1
does not reproduce the first session's parity. nanoserve held 48.2 and
48.2 tok/s in the two orders; vLLM's runs spread from 47.2 to 66.5 with
vLLM first (a ratio of 84%) and from 47.0 to 53.4 with nanoserve first
(94%), against a mean of 43.4 in the first session. At one request the
ratio moves with vLLM's own runs, more in the vLLM-first order.

**Where the concurrency-8 gap is.** A third session profiled one decode
step at batch 8 for both servers on the same card (`bench.stepprof`,
`scripts/vllm_stepprof.py`; [nanoserve](results/stepprof_t4_v7.json),
[vLLM](results/stepprof_t4_vllm_v7.json)). GEMM time is level: both run the
same cutlass kernel, for 13.86 and 13.84 ms per step (197 calls against
vLLM's 113, which fuses q/k/v and gate/up), and attention takes 1.09 and
1.09 ms. The rest of the GPU work takes 3.25 ms against about 1.2 (vLLM's
kernel total exceeds its measured step by 0.25 ms, so its residual is no
finer than that): small unfused kernels (RMSNorm, rotary, residual adds,
KV writes) against vLLM's compiled
Triton fusions. The served TPOT from the second session (22.4 ms) is
3.3 ms above nanoserve's 19.1 ms step, while vLLM's (16.4 ms) sits
0.4 ms above its 15.9: that difference is consistent with time spent in
the serving loop outside the step, which this profile does not time
directly. At
batch 32 the steps are 24.6 and 21.4 ms, and the served TPOT sits
7.2 ms above nanoserve's step against 2.1 ms for vLLM.

**Merging the decode projections.** Two flags in `server/decode_gemm.py`,
both off by default ([DESIGN.md](DESIGN.md) item 18). The first merges each
layer's q, k and v projections into one GEMM and its gate and up
projections into another, which cuts GEMM launches per decode step from 197
to 113 ([step profile](results/stepprof_t4_gemv.json)). The second routes a
projection to a Triton skinny GEMM wherever a T4 dispatch table, built from
a per-shape benchmark ([results/gemv_dispatch_t4.json](results/gemv_dispatch_t4.json)),
says it beats cuBLAS. Kaggle T4 sessions generated 128 tokens per row on
the graphed engine, the variants interleaved, three runs each, and every row
is token-exact against both flags off
([batch 8 and 32](results/gemv_check_t4.json), commit `37871ae`;
[batch 1, 2 and 4](results/gemv_check_t4_gemv_small.json), commit `480da0b`).
Merging takes batch 32 from 1,039.6 to 1,054.4 tok/s, ranges apart, and
batch 8 from 385.7 to 389.9, ranges overlapping. The skinny GEMM wins only
at the smallest batches: at batch 1, off gives 55.1 tok/s, merged 56.0 and
merged with the skinny GEMM 60.6; at batch 2, 108.6, 110.0 and 116.2. At
batch 4 it gives 214.1 against 214.3 for merging alone, and from
batch 8 up the table never selects it, because it loses to cuBLAS in
every shape there. At batch 8 the merged GEMMs take 13.86 ms per step,
against 12.72 ms to read the 3.087 GB of fp16 weights once at the best copy
bandwidth of 10 runs in the same session, so little is left there for a GEMM
kernel to win.
Since 12-19 the T4 table is the default on a Tesla T4 (sm75) and nowhere
else; `NANOSERVE_GEMV_TABLE=0` turns it off and a path names another table
([docs/gemv_default.md](docs/gemv_default.md)).

**The serving loop.** The step-versus-TPOT difference above pointed at the
loop around the step. An opt-in timer (`server/loopprof.py`, set
`NANOSERVE_LOOP_PROF`) splits each pass into admission, eviction, the step,
and delivery (the per-row callbacks that detokenize and stream). Two
changes followed: incremental detokenization (`fd348bc`: each row decodes
only its new tokens instead of its whole output every step) and overlap
(`a42ca28`: the next step is issued before the host waits for the previous
step's tokens, through a pinned double buffer). Another Kaggle session ran
the three commits one after another, nanoserve alone, two runs each
(one directory per commit under `results/loopprof_t4/`:
[before](results/loopprof_t4/d4a78aa/compare_c32.md),
[detokenization](results/loopprof_t4/fd348bc/compare_c32.md),
[overlap](results/loopprof_t4/a42ca28/compare_c32.md)). At batch 32 delivery fell
from 1.88 to 0.95 ms per pass with incremental detokenization, and overlap
cut the wait for the step from 27.9 to 26.0 ms; the whole pass went from
30.8 to 28.8 ms, matching the served TPOT p50 of 28.8 ms in the same
run. Served throughput at concurrency 32 went from 963.1 to 971.0
to 1,032.0 tok/s (TPOT p50 31.2, 31.0, 28.8 ms). At concurrency 8 the three
are within a few percent of each other (354.4, 350.0, 358.1 tok/s): delivery
fell from 0.53 to 0.29 ms, but the 19.4 ms step dominates the pass. The
commits ran in sequence on one card, so drift over the session is not
separated from the changes. In the same session `a42ca28` against vLLM, in
both orders, reached 74% and 80% at concurrency 8 and 78% and 82% at
concurrency 32 (1,023.6 and 1,023.5 tok/s against 1,302.3 and 1,239.3),
against 72% at both in the earlier session. At concurrency 1 it is 79% and
121%: within each order the ranges are apart, but on opposite sides, so the
server order decides it (vLLM's runs across the two orders spread from 34.6
to 65.9 tok/s)
([vLLM first](results/compare_t4_vllm_first_v8.md),
[nanoserve first](results/compare_t4_nanoserve_first_v8.md)).

**Compiling the graphed step.** The engine `paged_fused_graph_compiled`
runs each decoder layer and the final norm through `torch.compile`
(inductor) while the CUDA graph is captured, so the graph replays
inductor's fused Triton kernels instead of the eager ones; compilation
stops at paged attention. A separate Kaggle session (commit `cc15c43`)
measured it against the plain graphed engine in the same session
([direct check](results/graph_compile_check_t4.json)). Direct engine, five
runs each: every row is token-exact at batch 8 and 32; 433.4 against 407.7
tok/s at batch 8 (1.06x) and 1,114.8 against 1,072.4 at batch 32 (1.03x),
ranges apart. The first capture at batch 8 takes 64 s against 2.1 s while
inductor compiles. Served alone at concurrency 8, in both engine orders, it gives
384.5 and 384.4 tok/s against 363.3 and 363.2 (TPOT p50 20.0 against 21.1 ms);
at concurrency 32, 1,101.9 and 1,102.9 against 1,052.3 and 1,053.5 (26.9
against 28.2 ms) (compiled engine:
[graph first](results/compare_t4_fuse_graph_first_paged_fused_graph_compiled.md),
[compiled first](results/compare_t4_fuse_compiled_first_paged_fused_graph_compiled.md);
plain engine:
[graph first](results/compare_t4_fuse_graph_first_paged_fused_graph.md),
[compiled first](results/compare_t4_fuse_compiled_first_paged_fused_graph.md)).
The step profile ([results/stepprof_t4_compiled.json](results/stepprof_t4_compiled.json))
shows where it comes from: at batch 8 the GPU work outside GEMM and
attention falls from 3.32 to 2.35 ms per step, against about 1.2 for vLLM
in the earlier session. The eager RMSNorm reductions leave the top
kernels, and the most-launched elementwise kernel drops from 169 to 112
launches per step. The largest remaining small kernels include that
elementwise kernel (0.51 ms), a concatenation (56 calls, 0.30 ms) and an
indexing kernel (56 calls, 0.27 ms); by name the last two look like the
rotary concatenation and the KV-pool writes next to attention, where
compilation stops, though the profile names kernels, not the ops that
launched them. Against vLLM in a later Kaggle session (commit `3f9a49c`,
clean tree, five runs per cell, both server orders, every run started at a
1-minute load of 1.62 or below), the compiled engine reached 80% and 80% of
vLLM's throughput at concurrency 8 (383.2 and 383.7 tok/s against 476.5 and
476.0) and 84% in both orders at concurrency 32 (1,104.2 and 1,104.2 against
1,304.1 and 1,305.3), ranges apart in every cell. TPOT p50 is 20.0 and 19.9 against
16.3 ms at concurrency 8 and 26.8 and 26.7 against 23.4 ms at 32; TTFT p50 at
concurrency 8 is 135 against 64 and 66 ms. At concurrency 1 it is 83% and 95%
with ranges overlapping in both orders, so that cell does not separate the
servers. This session is not the one that measured `a42ca28` above at
74–80% and 78–82%, so the change between the two mixes the compiled step
with drift between Kaggle sessions
([vLLM first](results/compare_t4_vllm_first_compiled.md),
[nanoserve first](results/compare_t4_nanoserve_first_compiled.md)).

**Capturing the prefill.** On the T4 the eager prefill of a short batch is
launch-bound: admitting one 23-token prompt takes 48.8 ms and eight short
prompts 51.4 ms (`bench.gprefill_check`,
[results](results/gprefill_check_t4.json)). Behind
`NANOSERVE_GRAPH_PREFILL=1` (the graphed engines' default since
[docs/gprefill_default_2.md](docs/gprefill_default_2.md), off before it),
`server/kernels/graph_prefill.py` captures the batched prefill in CUDA
graphs, one per batch and length bucket, and left-pads each batch to its
length bucket. The one prompt is admitted in 25.1 ms and the eight in 41.0.
A first session with coarse buckets (32 to 512 tokens) lost wherever padding
dominated and 5 of its 82 rows left the eager path's tokens, one at the
first token ([first session](results/gprefill_check_t4_s1.json)), so the
buckets now step finely and stop at 192 tokens; larger batches run eagerly.
In the second session only the short batches of 1 and 8 fit a bucket, and
all 9 of their rows match the eager path's first 64 greedy tokens. Served
on the short workload (commit `f527d6b`, three runs per cell, flag on with
vLLM in both orders and off twice, one session), TTFT p50 falls from 47 and
47 ms to 31 at concurrency 1, from 114 and 112 to 86 and 86 at 8, and from
214 and 211 to 182 and 188 at 32, against vLLM's 68 and 63 at 8 and 136 and
139 at 32 ([on, vLLM first](results/gprefill_t4_short_vllm_on.md),
[on, nanoserve first](results/gprefill_t4_short_on_vllm.md),
[off](results/gprefill_t4_short_off_1.md),
[off again](results/gprefill_t4_short_off_2.md)). Throughput barely moves:
429.5 and 429.4 tok/s against 425.1 and 425.2 off at concurrency 8, which is
90% of vLLM's 474.0 in both orders, and 93% at 32 (1,221.8 and 1,218.8
against 1,304.9 and 1,299.9). What is left is the decode step: TPOT p50 is
18.1 against 16.4 and 16.4 ms at concurrency 8 and 24.9 against 23.4 and
23.5 at 32.

**The captured prefill is not token-identical to the eager path**, at any
concurrency, max batch 1 included. It pads each prompt to a length bucket
and each batch to a batch bucket; the padded GEMMs and attention add the
same numbers in a different order, so some fp16 logits round differently,
and greedy decoding can take the other token where two are nearly tied.
On the T4 (Qwen2.5-1.5B, 128 tokens) 9 of 164 rows took another token
than the unpadded eager path, each at a margin of 0 to 2 units in the last
place of the top logit (4 of them exact ties), against an 8-ulp threshold
stated before the run. It is deterministic and token-exact against the
same padded forward run eagerly: the same tokens in all six cells
([diagnostic](results/gprefill_default/diag_run2/gp_diag.json),
[docs/gprefill_default_2.md](docs/gprefill_default_2.md)).
`NANOSERVE_GRAPH_PREFILL=0` pads to the batch's longest prompt, as before.
Every first-token time measured with the default is measured with this
padded prefill; it is not a claim of identical output to the old path.

**Fusing rotary, the KV write and attention.** With
`NANOSERVE_FUSED_ATTN=1` (the paged fused engines' default on CUDA since
[docs/fused_default.md](docs/fused_default.md); off by default before it),
one Triton launch per layer
applies rotary to q and k, writes k and v into the paged pool and runs paged
decode attention, in place of about thirteen small kernels per layer on the
graphed engine and fifteen on the compiled one ([DESIGN.md](DESIGN.md)
item 17). A Kaggle T4 session at commit `a832ff7`, clean tree, checked its
output and both KV pools bit for bit against the unfused path
([kernel checks](results/fused_attn_correct.json)) and served 32 rows of 128
tokens token-exact with the flag on, on both graphed engines
([serving check](results/fused_attn_serve_t4.json)). The whole decode step,
two profiles each with the flag off and on
([off](results/stepprof_t4_attn_f0_r1.json),
[off again](results/stepprof_t4_attn_f0_r2.json),
[on](results/stepprof_t4_attn_f1_r1.json),
[on again](results/stepprof_t4_attn_f1_r2.json)): the compiled engine at
batch 32 goes from 24.3 and 24.9 ms per step to 23.1 and 23.5, and the
graphed engine at batch 8 from 19.1 and 19.8 to 18.2 and 18.3, ranges apart
in both. The compiled engine at batch 8 overlaps (one 19.8 ms step with the
flag on) and the graphed engine at batch 32 is within noise. The serving
check also timed generation through the engine loop, prefill included, three
runs per setting in one session with every flag-off run before the flag-on
ones: 1,038.3 against 1,071.1 tok/s on the graphed engine, ranges apart, and
1,125.7 against 1,133.0 on the compiled engine, ranges overlapping. The runs
were neither interleaved nor order-swapped and the gain is a few percent,
so it was not claimed, and the flag stayed off by default until the
interleaved ablation in [docs/report.md](docs/report.md) and the exactness
gate in [docs/fused_default.md](docs/fused_default.md).
The first version lost exactness: Triton fused the rotary into an fp16
multiply-add one ulp off, and on the graphed engine 26 of 32 rows matched
([v1 serving check](results/fused_attn_serve_t4_v1.json)).

**A workload picked to beat vLLM, and the miss.** The roadmap asks for one
workload where nanoserve serves at least 1.15 times vLLM's tokens per second
on the same model and GPU. The candidate was copy-heavy generation:
`bench/grounded_edit.py` builds 32 seeded passages of code and prose, 282 to
319 tokens each, and asks for each one back with a rename applied, so most
output tokens already sit in the prompt, which is where prompt-lookup
speculation pays. A Kaggle T4 session at commit `c695264`, clean tree, ran
four servers on Qwen2.5-1.5B fp16, 32 requests of 256 tokens, 5 runs per
cell, in both orders ([vLLM first](results/beat_screen_t4_vllm_first.md),
[nanoserve first](results/beat_screen_t4_nanoserve_first.md)): vLLM as it
ships, vLLM with its own n-gram speculation (8 draft tokens), the compiled
nanoserve engine, and nanoserve's batched speculation engine `spec_cont`. At
concurrency 1, `spec_cont` serves 76.8 and 77.1 tok/s against plain vLLM's
44.8 in both orders, 171% and 172% of it. vLLM with n-gram speculation serves 215.0
and 215.2, so `spec_cont` reaches 35% of it. At concurrency 4 it is 232.0
and 233.7 against 511.0 and 512.1, 45% and 45%. Drafting is not the gap:
74.3% of `spec_cont`'s output tokens came from accepted drafts against 78.9%
for vLLM's, and all four servers returned the same text for all 32 prompts
in every run. The gap is the cost per step. `spec_cont` commits 3.78 tokens
per step and spends about 50 ms of wall time per step at concurrency 1
(lookup, scheduling and HTTP included). The profile in the next
paragraph puts that cost in the verify step: each step copies the paged KV
cache into a dense one and runs the plain Hugging Face forward, with none of
the graphed engine's kernels or CUDA graphs. Clearing 1.15 times vLLM with n-gram speculation at concurrency 1
takes 248 tok/s, 3.3 times what `spec_cont` serves; at the same 3.78 tokens
per step that is a step of about 15 ms, which means speculation inside the
graphed engine.

**Speculation inside the graphed engine: closer, still a miss.** A Kaggle
T4 profile of the verify step (`bench/stepprof.py` on the grounded-edit
passages, 20 steps, 3 repeats, commit `64b70df`, clean tree,
[profile](results/stepprof_t4_spec.json)) puts `spec_cont`'s loss on the CPU,
not in the GPU's math. At batch 1 a step takes 51.0 ms. The GPU is busy for
19.7 ms of it, 15.1 ms of that in matrix multiplies, and the other 31 ms is
the CPU issuing 7,516 PyTorch operations per step to an idle GPU.
`spec_graph` (`server/spec_graph.py`) verifies the same drafts as extra rows
of the compiled, CUDA-graphed decode step: a row's last token and each of its
draft tokens become one decode row apiece, over that row's own block table
and at their own positions, so verifying is one graph replay. A step then
takes 18.2 ms at batch 1 (the plain compiled step takes 17.6 ms) and commits
the same 3.40 tokens per step: 187 tok/s against `spec_cont`'s 68 in the same
profile, and 663 against 256 at batch 4 (26.4 ms a step). It returns the
same tokens as the compiled engine on every row at batch 1 and 4
([check](results/spec_check_t4_spec.json)). The first version did not. A
CUDA graph pads its batch up to a fixed size, and the pad rows kept the block
table of whichever live row had last used their slot and wrote KV into it.
At batch 4 one row left the reference at output token 33, where the model's
own logits rank the reference token 13.8 above the one taken in fp16 and 13.8
in fp32 ([before the fix](results/spec_check_t4_spec_before_fix.json)). The
plain graphed engines had the same bug whenever a batch shrank inside a
bucket; the fix resets pad rows to the scratch block on every step. Served in
the same harness as above, at the same commit and in both orders
([vLLM first](results/beat_graph_t4_vllm_first.md),
[nanoserve first](results/beat_graph_t4_nanoserve_first.md)), `spec_graph`
serves 153.5 and 153.5 tok/s at concurrency 1 against vLLM with n-gram
speculation's 213.7 and 213.6: 0.71 of it, up from 0.36. At concurrency 4 it
is 403.5 and 401.7 against 505.3 and 506.7, 0.79 and 0.79 of it, up from 0.46. All
four servers again returned the same text for all 32 prompts. The 1.15
target is still not met. Matrix multiplies are now 13.9 of the 18.2 ms step,
so the next gap is the GEMV kernels.

**Drafting policy: 0.83 to 0.84 of vLLM, still a miss.** With greedy
decoding and exact verification, what a request commits does not depend on
what was drafted, only on how many verify steps it takes. So a drafting
policy can be scored without a GPU: `bench/draft_sim.py` replays a policy
over saved greedy outputs and counts the steps. The outputs here come from
fp32 on a Kaggle CPU at commit `18f5057`
([outputs](results/grounded_edit_ref_cpu.json),
[scores](results/draft_sim_cpu.json)). On them the policy served so far
(`recent3`: match the last three tokens, copy from the most recent match)
takes 2,158 steps per run, the same count `spec_graph` took serving on the
T4. Of 21 policies, `earliest2-6` does best: try suffixes of six down to two
tokens, longest first, and copy from the earliest match. It takes 1,738 steps,
0.806 of `recent3`, at 4.69 tokens per step. Most of the gain is allowing
two-token matches (`recent2` takes 1,901); requiring four is worse (2,536).
Served on a T4 at commit `42848d8` with `recent3` as a same-session control,
in both orders ([vLLM first](results/beat_policy_t4_vllm_first.md),
[nanoserve first](results/beat_policy_t4_nanoserve_first.md)), the server
took 1,738 verify steps per run at concurrency 1, as the replay said. `spec_graph` with
`earliest2-6` serves 183.1 and 183.3 tok/s at concurrency 1, against 157.6
and 158.1 for the control and 220.0 and 216.9 for vLLM with n-gram
speculation: 0.83 and 0.84 of vLLM, where the control gets 0.72 and 0.73.
At concurrency 4 it serves 461.2 and 460.8, against 414.1 and 417.2 for the
control and 514.5 and 514.7 for vLLM: 0.89 in both orders, where the control
gets 0.81 and 0.82. vLLM's own runs spread by up to 7.5% of its mean, and no
`earliest2-6` cell's range overlaps its control's. All three servers
returned the same text for all 32 prompts. Drafting is no longer the gap:
at concurrency 1 nanoserve verified 1,738 times per run and vLLM 1,803, and accepted drafts
supplied 78.3% and 78.9% of the output tokens. What is left is time per
step. `earliest2-6` is now the served default for `spec_cont` and
`spec_graph`, measured served on `spec_graph` only (the run above passed it
explicitly); `--draft-lookup N` keeps the old policy. These served numbers,
like every streamed nanoserve number before the next paragraph, include a
stream-close delay of up to 250 ms per request, since fixed.

**Stream close: parity with vLLM at concurrency 1.** Split per step
([breakdown](results/step_breakdown_t4.json)), the run above left nanoserve
4.8 ms a step behind vLLM at concurrency 1, and the server's own share of a
step was 5.1 ms. A CPU bench of the real server and engine loop around a stub
forward (`bench/hostprof.py`, [before](results/hostprof_mac_before.json),
[after](results/hostprof_mac_after.json)) found most of it: the stream
reader polled its queue every 250 ms, so each streamed response sent its
final chunk and `[DONE]` up to 250 ms after its last token. The benchmark
client stops the clock at `[DONE]` for every server, so this was a real delay
that any streaming client sees, and every streamed nanoserve number above
carries it: at concurrency 1 the fix below saves 0.24 s of a 256-token
request, nearly the whole poll, about 17% of a `spec_graph` request's time.
The stream now ends at an end marker. Served on a T4 at the merge of
the fix, with the commit before it as a same-session control, in the order
vLLM, fix, control, control, fix, vLLM
([vLLM first](results/stepsplit_t4_vllm_first.md),
[nanoserve first](results/stepsplit_t4_nanoserve_first.md), control
[runs](results/stepsplit_t4_base_1.md) [again](results/stepsplit_t4_base_2.md),
[summary](results/stepsplit_t4_summary.json)), `spec_graph` with
`earliest2-6` serves 224.5 and 224.3 tok/s at concurrency 1, against 184.9 and 184.8 in the two control runs and 218.7 and 218.9 for vLLM with n-gram speculation: 1.21
times the control, which matches the run above (0.85 of vLLM here). Against
vLLM the means give 1.02 in both orders. Every run sends the same 32 prompts
and the warmup sends the first 8, and vLLM caches prefixes by default while
`spec_graph` has no prefix cache, so vLLM's later runs likely re-serve
prompts from its cache. Its time to first token fits that: at concurrency 1
it is 90.8 ms on a prompt's first sight (the first run's 24 prompts that
the warmup did not send), 46.3 ms on the first run's other 8, and
44.6 ms on second runs (all 32 prompts), against 70.3, 72.3 and 69.1 for
nanoserve. vLLM exported no cache counters, so the cache
is an inference from that pattern, not a measurement. It is the likely
reason vLLM's first run in each order is its slowest, as in all but one of
the committed T4 n-gram cells; nanoserve's
first runs are also its lowest, by about 1%. Of the
throughput ratios, the first runs' (1.04 in both orders, where 24 of the 32
prompts are new to vLLM) come closest to unseen prompts, the second runs'
(1.01, every prompt a repeat) favour vLLM's cache, and the means (1.02) mix
the two.
vLLM's runs span 214.3 to 223.1 and the fix's lowest is 223.0: parity within
noise on tokens per second, not a win, and the 1.15 target is not met. At
concurrency 4 it serves 507.5 and 507.0 against 465.7 and 463.1 for the
control and 515.3 and 514.6 for vLLM: 1.09 times the control and 0.98 of
vLLM on means, 1.01 on first runs and 0.95 on second runs in both orders. So
at concurrency 4 nanoserve is level with vLLM on mostly new prompts and
about 5% behind it when every prompt repeats, likely served from vLLM's
cache.
On a prompt's first sight (the same 24 prompts on both servers, 48
requests over the two orders), nanoserve's time to first token is the lower
one: 70.3 ms against 90.8 at concurrency 1, about 20 ms lower, and 104.7
against 142.8 at concurrency 4. Both commits and vLLM returned the same text for all 32
prompts. A served verify step now takes 19.8 ms at concurrency 1, against vLLM's 19.7 (an upper bound for vLLM), and nanoserve takes fewer of them: 54.4 per
request against at least 56.3. Time to first token rose from 62.1 to 69.9 ms
at concurrency 1 against the control, not yet explained; the fix's servers
also ran with the loop profiler on (`NANOSERVE_LOOP_PROF`, a few timer calls
per pass) and the control's without it. At concurrency 4, averaged over
1,582 passes at batch 4, the loop profile puts 5.2 ms of a 35.9 ms pass
(15%) into the admit phase, which includes the prefills, and 30.3 ms into
the step: those are the next levers.

**Time to first token after the admit fix.** The admit path tokenized each
prompt three times and ran the LM head over every prompt position; the fix
(`fad1652`) tokenizes once and keeps the last position's logits only. One
Kaggle T4 session served the workload above in the order vLLM with its
prefix cache, vLLM without it, the fix; the commit before the fix twice;
then the reverse ([vLLM first](results/ttft_t4_vllm_first.md),
[nanoserve first](results/ttft_t4_nanoserve_first.md), base
[runs](results/ttft_t4_base_1.md) [again](results/ttft_t4_base_2.md),
[summary](results/ttft_t4_kaggle_summary.json)), discarding each server's
first run in each file. At concurrency 1 the fix's time to first token is
66.5 ms, against 72.5 for the commit before it and 93.5 for vLLM without
its prefix cache, where neither server answers from a cache: 27.0 ms lower.
With the cache on, its default, vLLM answers these repeated prompts in
44.5 ms, and a prompt's first sight takes it 90.5; with the cache off its
repeats stay at 93.5, which turns the paragraph above's inference about the
cache into a measurement. At concurrency 4 the fix takes 123.5 ms against
169.7 for vLLM without its cache and 93.9 with it. On tokens per second the
fix is 1.06 of vLLM without its cache at concurrency 1 and 1.01 of vLLM
with it, and every server returned the same text for all 32 prompts. The
prediction for this run missed; see
[Limits and negative results](#limits-and-negative-results).

**Shared-prefix serving.** Another session ran the same harness on the
shared-prefix workload: the 32 prompts behind one long system preamble,
commit `b541bef`, clean tree, both orders, every run started at a 1-minute
load of 1.1 or below
([vLLM first](results/compare_t4_prefix_vllm_first.md),
[nanoserve first](results/compare_t4_prefix_nanoserve_first.md)). The
prefix cache needs the gather engine (`paged`), so both nanoserve rows run
it; vLLM caches prefixes by default. With `--prefix-cache`, TTFT p50 falls
from 495 to 409 ms at concurrency 8 and from 2,082 to 1,629 at 32 with vLLM
first (496 to 403 and 2,080 to 1,674 with nanoserve first), TTFT p99 at
concurrency 1 falls 35% (to 58 ms) while its p50 does not improve (53 to
56 ms and 53 to 54), so at one request the cache trims the tail only; and
tokens/s at 32 rises from 382.2
to 404.7 (385.5 to 398.8), with the five-run ranges apart in both orders.
The ratios are consistent with the engine underneath being the limit: the
gather path runs at 34% to 40% of vLLM, whose TTFT p50 is 91 and 179 ms at
those concurrencies with vLLM first (91 and 166 with nanoserve first; its
concurrency-8 runs alone span 67 to 176 ms). The next paragraph runs the
cache on the compiled engine.

**The prefix cache on the compiled engine.** `--prefix-cache` now runs on
the fused and graphed engines. A hit reuses its cached blocks only when they
cover at least 128 tokens: a hit prefills apart from the batch, and on the
short workload, where a hit reuses at most one block, that cost throughput
at concurrency 32 ([vLLM first](results/fusedpc_t4_short_vllm_first.md),
[nanoserve first](results/fusedpc_t4_short_nanoserve_first.md)). The first
version admitted hits one at a time, a batch-1 forward each, and on
shared-prefix at concurrency 32 its TTFT p50 was 1,660 and 1,651 ms against
vLLM's 189 and 190, at 79% of vLLM's tokens/s in both orders
([vLLM first](results/gprefill_t4_s1_shared_vllm_first.md),
[nanoserve first](results/gprefill_t4_s1_shared_nanoserve_first.md)). Now
every hit in an admission shares one forward: the cached pasts are gathered
left-padded to the longest, the suffixes left-padded to the longest, and
each row's suffix KV is written after its own cached blocks. The second
session (commit `f527d6b`, three runs per cell, both orders, captured
prefill on for both nanoserve rows) measured 1,053.0 and 1,052.4 tok/s with
the cache against vLLM's 976.6 and 973.2 at concurrency 32, 1.07x and 1.08x in the two orders with the ranges apart (short of the roadmap's 1.15x), and 394.8 and
395.8 against 413.7 and 413.9 at 8 (95% and 95%). Without the cache the same
engine serves 716.5 and 716.1 at 32. TTFT p50 at 32 is 252 and 252 ms
against vLLM's 178 and 172, and 53 against 34 and 33 at concurrency 1
([vLLM first](results/gprefill_t4_shared_vllm_first.md),
[nanoserve first](results/gprefill_t4_shared_nanoserve_first.md)). Both
servers cache: vLLM enables prefix caching by default, and `bench.compare`
sends the same 32 prompts every run, so after the first run whole prompts
repeat on both sides. These cells were measured before a fix to the
admission order: `f527d6b` matched every hit before allocating any, so with
the free list empty one hit's new blocks could evict a cached block another
hit had matched, and that row then decoded from the wrong KV. The fix
allocates each hit as it is matched, which pins its blocks; whether the
served runs ever reached that case is not recorded. A rerun at the fixed
commit (`76373f3`) on a Colab T4, three runs per cell in both orders,
measured 1,039.0 and 1,033.6 tok/s with the cache against vLLM's 959.5 and
941.9 at concurrency 32 (1.08x and 1.09x, ranges apart in both orders), and
387.4 and 387.6 against 406.1 and 405.7 at 8 (95% and 95%, which the tables
mark as within noise: vLLM's own runs spread 5.9% and 6.3%)
([tables](results/pr22_colab_t4.md)). These rerun figures are provisional on
two counts. They were typed from the notebook's tables, not generated from
data: the session's per-request data was not retrieved. And, as in every
session before it, vLLM ran with a repetition penalty that nanoserve did not
(the next paragraph but one).

**The batched hits' tokens on the GPU.** The same Colab session ran
`bench.gprefill_check --prefix`, which seeds the preamble, admits a batch of
hits and compares 64 greedy tokens with a state that has no cache, at batch
1, 8 and 32. Of 41 rows, one differs: in the batch of 8 it leaves at token
33, where the fp16 logits of the two tokens are equal (23.34375). In fp32 on
a CPU the same batch of 8 matches the no-cache state on all 8 rows, with 304
tokens cached per row, and those two tokens are the best two, 0.0077 apart,
which is less than the 0.0156 between neighbouring fp16 values of that size
([fp32 check](results/prefix_fp32_check_b8.json)). The rule applied: a row
passes when it is token-equal, or when it first differs between the plain
fp16 forward's best two tokens and their gap is at most two fp16 steps. By
that rule the check passes, and it is reported as one row of 41 differing,
not as token-exact. The rule was written after this result was seen, and a
row that passes by it is not compared past the token where it left. The CPU
tests (fp32) also cover a drained free list.

**vLLM's decoding in these comparisons.** Until 2026-12-08 `bench.compare`
started vLLM without `--generation-config vllm`. vLLM then takes its
sampling defaults from the model's `generation_config.json`, which for
Qwen2.5-1.5B-Instruct sets a repetition penalty of 1.1, and the penalty
stays on at temperature 0. vLLM says so when it starts: its warning that the
model's file has overridden its sampling defaults is in all 46 vLLM server
logs kept from 15 earlier T4 sessions. The logs are not in the repository;
[the warning lines from them](results/vllm_genconfig_warnings.json) are.
nanoserve decodes plain
greedy. The sign was in the text hashes `bench.compare` stores: on the short
and shared-prefix workloads vLLM's text matched nanoserve's on no prompt in
any session, while on grounded-edit it matched on all 32.
`bench.served_text_probe` decodes the prompts both ways with a transformers
loop on a CPU in fp32 and looks each text's hash up among the ones the two
servers returned on the T4 ([result](results/served_text_probe.json)). On
the 8 short prompts the penalised text is vLLM's on 7 and the plain text on
none; the plain text is nanoserve's on 7 and the penalised on none. On 4
grounded-edit prompts the penalty changes no token in 256, so one text
serves both, which is why those sessions agreed. Each of the two misses is
on a prompt whose first token is a near tie in fp32 (the best two are 0.0002
apart on one and 0.0333 on the other), where an fp16 server can start
differently; where each text actually left was not recorded.

So every vLLM row measured on this model ran a penalty that nanoserve did
not: on prose it produced different text, and what it cost vLLM was
measured only later (the next paragraph). `bench.compare` now passes the
flag, and also sends a repetition penalty of 1.0 in every request to vLLM,
so plain greedy does not rest on the flag alone. vLLM `0.34.0`'s own code, run without a GPU, resolves a
request that sets only temperature 0 to a penalty of 1.1 under its default
and 1.0 with the flag, and a request that names the penalty to 1.0 under
both ([check](results/vllm_genconfig_check.json)). A server started this way
has since served on a GPU, in the rerun below. With the penalty out of the
way, the Colab session compared tokens directly on the 8
short prompts ([tables](results/pr22_colab_t4.md)): nanoserve's served
engine equals a plain transformers loop on all 8 alone and on 7 of 8 with
all 8 in one batch (which prompt left, and its logit gap, were not
retrieved), and vLLM run offline without the penalty leaves the loop on
three, at tokens 11, 101 and 0; the last is the prompt with the 0.0002 tie.
On a CPU in fp32 the engine equals the loop on all 8 prompts, alone and
batched, at three commits
([`76373f3`](results/divergence_probe_cpu_head.json),
[`69eb383`](results/divergence_probe_cpu_p69eb383.json),
[`d2c3e28`](results/divergence_probe_cpu_pd2c3e28.json)).

**vLLM decoding plain greedy: the rerun.** One session on a Modal T4
container with 4 CPUs (GPU `Tesla T4, 15360 MiB, 620.70.06`, commit
`6ce6717`, vLLM `0.34.0`) ran the short, shared-prefix and grounded-edit
comparisons again with the flag, in both server orders, three runs per cell
and six on grounded-edit, with the old launch beside plain vLLM on the short
workload ([session](results/plain_t4_session.json),
[summary](results/plain_t4_summary.json), built by
`bench/plain_t4_summary.py` from the per-request files beside it; the
session script is `scripts/t4_vllm_plain.py`). The vLLM-first short part hit
its 26-minute cap before nanoserve's concurrency-32 cell, so that cell has
one order. The container reports its load, swap and free memory as zero, so
these files carry no quiet-machine evidence; the noise basis is each cell's
spread across its runs. On the 8 short prompts at concurrency 1, vLLM with
the flag never returned the CPU loop's penalised text and the old launch
returned it on 7; plain vLLM's text equals nanoserve's on 7 in both orders,
the eighth being the prompt with the 0.0002 tie. In no run did the old
launch return plain vLLM's text for a prompt, at any concurrency.

The penalty cost vLLM little. At concurrency 32 the old launch served 1.6%
fewer tokens per second than plain vLLM with vLLM first and 6.6% fewer with
nanoserve first, ranges apart in both; that order's penalised runs started
at 70 to 74 °C, warmer than any other short cell's (at most 64.5), so
part of the 6.6% may be the card. At concurrency 8 it cost 0.8% and 1.6%, and at 1
nothing consistent (67.1 tok/s in both orders against 67.4 and 66.0).
Because the penalty slowed vLLM, it flattered nanoserve in the earlier
short-prompt rows, by a few percent at most; it is not what kept nanoserve
behind there. Shared-prefix and grounded-edit ran no penalised launch, so
its cost on them is not measured. Against plain vLLM on short prompts,
nanoserve in that session, before the fused attention launch was a
default, served 94% and 96% of its tokens per
second at concurrency 1 (63.7 and 63.5 against 67.4 and 66.0), 88% and 88%
at 8 (441.1 and 440.1 against 499.8 and 497.2), and at 32, with nanoserve
first only, 1,275.4 against 1,413.6; ranges apart in every cell. TTFT p50
at concurrency 1 was 58 and 56 ms against 42 and 41, and TPOT p50 at 32 was
23.4 against 21.3 ms. The paragraph "The fused launch as the default" below has the short prompts with that default (2026-12-14); the T4 skinny-GEMM default came after it (2026-12-19, the concurrency-1 row above). The short and grounded-edit runs used nanoserve's
defaults, captured prefill off; the shared-prefix runs turned it on, as the
session behind the earlier 1.08x row did
([vLLM first](results/plain_t4_short_vllm_first.json),
[nanoserve first](results/plain_t4_short_nanoserve_first.md)).

With its prefix cache nanoserve serves 1.04 times plain vLLM's tokens per
second on shared-prefix at concurrency 32 in both orders (1,111.9 and
1,115.0 against 1,061.9 and 1,063.2) and 92% and 93% at 8 (408.8 and 412.2 against
441.0 and 442.1), ranges apart in all four; without the cache it serves 82% at 8 and 74% at 32, in both orders. TTFT p50 at 32 is 267 and 254 ms against
179 and 162. Neither server repeats its own text on every prompt at these
batch sizes (vLLM's varies across runs on 13 of 32 prompts at concurrency 32
in both orders); where both did, nanoserve with its cache and vLLM agree on
16 of 16 prompts at 32, and on 20 of 21 and 20 of 22 at 8
([vLLM first](results/plain_t4_shared_vllm_first.md),
[nanoserve first](results/plain_t4_shared_nanoserve_first.md)).

On grounded-edit at concurrency 1, `spec_graph` serves 1.03 times vLLM with
n-gram speculation with nanoserve first (231.0 against 222.4 tok/s, ranges
apart) and 0.98 with vLLM first (225.9 against 228.4, ranges overlapping),
1.01 over both orders' runs. vLLM's own runs spread 1.5% and 2.0% of its
mean. In each order the server that ran first is ahead. Each server's last
run is 1.4% to 1.5% below its fastest while the card warmed (each server's
runs started between 48 and 54 °C and reached 64 to 76); the harness reads
the clock only at idle before each run (585 MHz every time), so whether the
card slowed is not recorded. The order, not the server, picks the sign at
concurrency 1: parity, not a win. At concurrency 4 it is 0.99 and 0.94,
ranges overlapping in both orders. Both servers returned the same text for
all 32 prompts in every run
([vLLM first](results/plain_t4_parity_vllm_first.md),
[nanoserve first](results/plain_t4_parity_nanoserve_first.md)). So in this session, against vLLM decoding what nanoserve decodes, the one comparison nanoserve leads in both orders with ranges apart is shared-prefix serving at concurrency 32, at 1.04 times; the roadmap's 1.15 is not met. Later sessions added two more: shared prefix at 1.10 times with the fused attention launch on, and concurrency 1 at 1.055 times with the T4 skinny-GEMM table (the rows at the top).

**Reproduced and taken apart.** A second session ran the comparison again
from one script (`scripts/repro_t4.py`, commit `eb370b4`, a Modal T4) and got
1.053 and 1.051 times vLLM at concurrency 32, ranges apart in both orders. Its
ablations change one piece of nanoserve at a time. Without the prefix cache
nanoserve serves 0.715 of the full configuration at 32, and without
torch.compile 0.953, both apart. Captured prefill makes no measurable
difference (0.999, ranges overlapping). The fused attention launch, which was
off in the headline, adds 3.8% (1.038, apart in both blocks). A third session
(commit `2b914d3`, a Modal T4) ran it against vLLM: 1.109 and 1.108 times
vLLM's tokens per second at concurrency 32, ranges apart in both orders, and
1.001 and 1.006 at 8, ranges overlapping, so level there. The lead is decode
speed: TPOT p50 at 32 is 24.4 ms against 27.3 and 27.4. Time to first token at
32 is vLLM's, 210 and 212 ms for nanoserve against 153 and 146. The roadmap's
1.15 is still not met. The card sat at its power cap in every run of both
servers. Method, tables and limits are in [docs/report.md](docs/report.md).

**Draft length, the last lever on grounded-edit.** A pre-registered sweep
([docs/draftk.md](docs/draftk.md)) tuned each server's draft length on a
Kaggle T4 (k = 8, 12 and 16; both peaked at 12), then scored 5 fresh runs
per cell in both server orders, in two sessions. In the scored session
nanoserve served 0.971 and 0.980 of vLLM's tokens per second at concurrency
1 and 0.941 and 0.945 at 4; in the second, 0.969 and 0.974, and 0.943 and 0.942. No cell is a win. nanoserve's lookup takes 4.4% fewer verify steps
(5.447 tokens per step against 5.205), and its step is 5.9% and 6.7% longer
than vLLM's at concurrency 1. The card sat at its power cap in every run,
and its clock during nanoserve's runs was 0.904 to 0.945 of its clock
during vLLM's, so that step time was not measured at equal clocks. From its second run of the same prompts on,
vLLM's median time to first token falls from 84.5 to 92.1 ms to 46.1 to
48.5 ms at concurrency 1. The tuning pass ran each cell once and did not
see that, so the prediction's ratio band (0.97 to 1.04) missed on the low
side; its other three items held in both sessions. Grounded-edit is closed
as the 1.15 candidate on this card and model. The measured win then stayed
1.10x at shared-prefix serving, concurrency 32 (a later session added
1.055x on short prompts at concurrency 1, the row at the top), and the
roadmap's 1.15 is not met
([outcome](docs/draftk.md#outcome-2026-12-13),
[tables](results/draftk/outcome.md)).

**The fused launch as the default, on short prompts.** A pre-registered
session ([docs/fused_default.md](docs/fused_default.md)) on a Modal T4
(commit `fed90fd`, vLLM `0.34.0`) served the short prompts with the engine's
defaults, the fused attention launch now one of them, beside the same engine
with the launch off and plain vLLM: three runs per cell, both orders, the
kernel tests and a token-for-token gate first in the same session. Nanoserve
serves 0.970 and 0.972 of vLLM's tokens per second at concurrency 1 (66.2
and 66.3 against 68.3 and 68.2), 0.969 and 0.974 at 8 (490.5 and 491.6
against 506.2 and 504.8) and 0.963 and 0.952 at 32 (1,389.0 and 1,374.0
against 1,442.4 and 1,443.0). vLLM is ahead with the ranges apart in every
cell. With the launch off the engine serves 0.959 and 0.960 at 1, 0.895 and
0.899 at 8, and 0.908 and 0.910 at 32, so the launch is worth 1.2% and 1.3%
at concurrency 1, 8.3% and 8.4% at 8, and 6.0% and 4.7% at 32, ranges apart
in each order. The roadmap's 90% of vLLM at concurrency 8 is met in both
orders, and only with the launch. Its parity row at concurrency 1 is not
met. On 12-18 the T4 skinny-GEMM table met it at 1.055 times vLLM's
in both orders ([outcome](docs/gemv_c1.md#2026-12-18-the-outcome)), and
since 12-19 the table is the engine's default on a T4
([default](docs/gemv_default.md)). TTFT p50 at concurrency 1 is 40.3 and 39.0 ms against 27.1 and 26.0,
which is 1.49 and 1.50 times vLLM's against a target of 1.10, so
that row is not met either. The prediction hit six of its ten items. It
expected the launch to save 0.7 to 1.5 ms a token at every concurrency; it
saved 0.19 ms at concurrency 1 and 1.34 to 1.45 at 8 and 32. It expected the
TTFT ratio between 1.20 and 1.45. The exactness check it merged on failed
its first run and passed only after the check's launch count and one test
were changed. The card sat at its power cap in every run of every server
([outcome](docs/fused_default.md#2026-12-14-the-outcome),
[tables](results/fused_default/summary.md)).

**The captured prefill as the default, on short prompts.** A second
pre-registered session ([docs/gprefill_default_2.md](docs/gprefill_default_2.md))
on a Modal T4 (commit `8852c74`, vLLM `0.34.0`) served the same prompts
with the prefill captured (the default), with it eager, and with plain
vLLM, both orders, after the gate passed in the same session. The first
token at concurrency 1 comes 18.5 to 19.1 ms earlier than with the
eager prefill, and 37.0 to 38.4 ms earlier at concurrency 8, in each
order. Tokens per second against eager is not called a gain: the ranges
are apart in one order only at 8 and at 32, and the arms' clocks differed
by about as much. Against vLLM the first token at concurrency 1 comes at
0.84 times vLLM's in both orders (32.9 and 33.2 ms against 39.4 and
39.8), under the roadmap's 1.10. That figure is not called met. The card
ran at 79 to 84 °C, at about half the 12-14 session's clock at
concurrency 1, and vLLM slowed more than nanoserve did: its first token
went from 27.1 and 26.0 ms on 12-14 to 39.4 and 39.8. Against vLLM's
12-14 figures the default's would be 1.22 and 1.28 times. vLLM's arms
also ran at a lower clock than nanoserve's in every cell, which may
favour nanoserve. A repeat on a card at its usual clock decided the row
(next paragraph). The prediction hit four of its ten items: the gains were
larger than its bands, and its check on the card failed. These times are
measured with the padded and captured prefill, whose output is not
token-identical to the eager path (see above); this is not a claim of
identical output to the old path ([outcome](docs/gprefill_default_2.md#2026-12-14-the-outcome),
[summary](results/gprefill_default/summary.json)).

**The first-token row, run again.** The same session, pre-registered
again with a check on the card stated first
([docs/ttft_repeat.md](docs/ttft_repeat.md)), ran on a Modal T4 that
passed it: vLLM served 1.008 to 1.014 of its 12-14 tokens per second in
every cell, and every arm at concurrency 1 ran at 1,224 to 1,249 MHz.
The captured prefill's first token at concurrency 1 is 26.4 and 26.5 ms
against vLLM's 26.9 and 27.1, 0.977 and 0.974 times, so the roadmap's row
(within 1.10 times vLLM's) is met in each order. The eager prefill's was
39.5 and 40.2 ms. The prediction hit seven of seven. At concurrency 8 the
first token is still 1.36 and 1.23 times vLLM's; the row is at
concurrency 1 only. These are measured with the padded and captured
prefill, whose output is not token-identical to the eager path
([outcome](docs/ttft_repeat.md#2026-12-16-the-outcome),
[summary](results/ttft_repeat/summary.json)).

**Tensor parallel on two T4s.** `Qwen/Qwen2.5-3B-Instruct` served with
`--tp 2` is slower than on one T4: 0.74x the single-GPU tokens/s at
concurrency 8 and 0.78x at concurrency 32, though TTFT p50 at 32 is lower
(336 against 475 ms) ([results/compare_t4_tp.md](results/compare_t4_tp.md)).
A second session at a later commit measured 0.75x and 0.79x
([rerun](results/compare_t4_tp_rerun.md); its file marks the tree dirty only
because the preceding check's output sat in `results/`, which provenance
now ignores).
The likely cause: the T4s are joined over PCIe, every layer adds two
all-reduces, and at this size a decode step is launch-bound rather than
bandwidth-bound, so halving the weights per GPU saves less than the
synchronization costs, on a 4-core host that also runs both ranks, the
HTTP server and the load generator. The roadmap's 1.7x is set for an 8B
model; these runs are 3B, where two T4s are slower than one, so they show
the target missed at 3B and do not test 8B. A direct-engine check
agrees once both paths run fp16: at batch 16 the two T4s decode 231
against 307 tok/s on one (0.75x, three runs each, ranges apart), 13 of 16
rows match the single-GPU output token for token, the first divergence is
at token 88 (probably the fp16 all-reduce summing in a different order;
not yet measured), and the
control channel saw no mismatch
([results/tp_check.json](results/tp_check.json)). Its first two runs
reported a speedup because their single-GPU baseline ran in fp32 (an
indexed device such as `cuda:0` fell through to the CPU dtype; fixed in
`server/model.py`); those runs are not committed.

**Tensor parallel at 7B on two L4s.** From here on the roadmap's row is
measured on two L4s, not the earlier T4 setup: an L4 holds
`Qwen/Qwen2.5-7B-Instruct` in fp16 with room for a KV cache, so one GPU and
two run on the same hardware in one session (Qwen2.5 has no 8B). The
prediction, pushed before the run, hit seven of seven
([docs/tp_l4.md](docs/tp_l4.md)), two of them (the run as written and the
missed row) only after a fix to the scorer's request count made after the
results were read. **The row is missed:** at concurrency
32 two L4s serve 475.0 and 485.2 tokens/s in the two orders, against
492.4 for the compiled engine on one L4, 0.964 and 0.985 times, not 1.7.
Against the same eager engine on one GPU (435.7 and 436.3) two GPUs are
1.090 and 1.112 times, and 1.049 and 1.049 at concurrency 8. Both paths
give the same 16 rows token for token in the direct-engine check. The
eager engine's host is busy for 53 to 54 ms of its 64 to 72 ms decode step at context 80, and the tensor-parallel path has no CUDA graphs, which most likely
caps the gain. The one-GPU arms ran without the engine's prefill-first and
skip-idle defaults, which could only widen the miss. How the two GPUs are
joined is unknown: `nvidia-smi topo -m` failed on the host. The first
session was void (that same command broke its topology step) and is
reported beside the rerun, on the same side of every band
([outcome](docs/tp_l4.md#2026-12-16-the-outcome),
[summary](results/tp_l4/summary.json)).

**Tensor parallel with CUDA graphs at 7B on two L4s.** The tensor-parallel
path now runs the graphed engines: every rank records the same CUDA graphs,
with the all-reduces inside the recordings. With the engine's defaults on
both arms as they were then (the compiled engine with the tensor-core kernel,
and a replicated LM head on every rank, before the head was split by
vocabulary; `NANOSERVE_TP_VOCAB_HEAD=0` reproduces it), two L4s serve
708.4 and 710.9 tokens/s at concurrency 32 in the two orders against 495.0
on one L4: 1.431 and 1.436 times, ranges apart. **The 1.7x row is still
missed.** The prediction, pushed before the run and read by a verifier
before the spawn, hit four of four, its band for the ratio included
([docs/tp_graph.md](docs/tp_graph.md)). The decode step falls from 62.6 and 62.7 ms
to 43.9 and 43.7. Each rank reads 0.54 of one GPU's bytes, so about ten milliseconds of
the two-GPU step does not split (the all-reduces, the control message to
the second rank before each step, the host's scheduling), about what two
T4s at 3B showed; two GPUs would reach 1.7x only if that fell to about three milliseconds.
Development ran on Kaggle's two T4s, where the first graphed ranks hung in
teardown; the fix drops the graphs before the process group goes, under a
watchdog
([outcome](docs/tp_graph.md#2026-12-20-the-outcome),
[summary](results/tp_graph_l4/summary.json)).

**Goodput** is requests per second that meet a 500 ms TTFT and 50 ms TPOT
SLO. It was 3.0 for continuous, 0.4 for paged, 0.2 for static and 0.0 for
naive (summary.txt).

## What it found

- **The paged cache's throughput penalty came from the attention path, not
  from paging.** With gather plus SDPA, paged runs at 206.0 tok/s against
  continuous at 242.8, about 16% behind. When the kernel reads the pool
  through the block table directly, paged reaches 251.7 against 262.0 for
  continuous with the kernel. It keeps the fragmentation win: 68% of reserved
  KV is wasted with contiguous reservation and 4% with paged, so 128
  sequences fit in 256 MiB instead of 42. These are all single runs.
- **Speculative decoding is a net loss under batching on generic traffic.**
  Speculation inside the continuous batch is token-exact. On generic prose it
  peaks at 1.0x against plain continuous batching and is a net loss from batch
  2 upward. On repetitive, grounded text it stays a win, peaking at 5.4x. At
  batch 1, prompt-lookup drafting commits 2.6 tokens per forward on the
  audit's grounded prompts (two prompts, 48 tokens each); the scale study's
  single repeated-list prompt over 32 tokens gives 4.0, so the figure moves
  with the prompt. On generic text the scale study gives 1.00 to 1.07 (1.00 at 1.5B). The
  often-quoted speculative speedup is a batch-1 figure on a grounded workload
  (summary.txt).
- **Static batching had the worst TTFT tail of any engine on the Azure trace,
  worse than naive, consistent with head-of-line blocking.** The synthetic
  benchmark hid this. The only committed evidence is the table of one
  representative CPU fp32 run in [docs/writeup.md](docs/writeup.md), which
  reports that the ordering reproduced across runs; no run's raw output was
  kept.
- **8-bit KV holds perplexity; 4-bit does not.** 8-bit KV gives perplexity
  28.0 against 28.7 for fp16 at half the memory, with 0.92 top-1 agreement
  with fp16. A naive 4-bit quantizer gives 444. Prefix caching skips 70% of
  prefill when prompts share a prefix and 6% when they do not, with
  identical output (summary.txt).
- **The C++ port of the scheduler hot path claims only what a pre-written gate
  allows.** The gate, written before measuring, makes an end-to-end p99
  claim viable if Python overhead is at least 15% of a decode step. Overhead
  is 12% to 18% of a decode step on the gather path and 0% to 6% on the fused path ([results/overhead_gate.json](results/overhead_gate.json)). The
  file's verdict is "viable", set by the worst gather-path share, 17.9%; the
  fused path stays under the threshold. Beyond that framing, the C++ work
  rests on:
  - It makes identical scheduling decisions to the Python scheduler, checked
    by hash over replayed traces.
  - It serves token-identical output through the C++ allocator.
  - It has a lock-free allocator. On a GitHub-hosted ARM runner (Neoverse-N2,
    4 cores, one thread per core), over 5 runs at 4 threads, a Treiber stack
    with backoff held 116.2 to 117.2 Mops/s against a mutex freelist's 8.2 to
    10.3, at least 11.2 times it. The naive CAS loop it replaced fell from
    117.9 to 120.8 Mops/s at one thread to 5.9 to 6.7 at 4
    ([results/contention_arm_n2.txt](results/contention_arm_n2.txt)). On two
    x86 runners of one model (Xeon 6975P-C, 2 cores, 4 hyperthreads), five
    runs on each, the Treiber stack held at least 10.3 times the mutex freelist
    ([summary](results/contention_machines.json)). The first run, on a
    machine it did not record, measured 365.5 against 68.0 at 8 threads
    ([results/contention.txt](results/contention.txt),
    [docs/cpp.md](docs/cpp.md)).
- **The kernel's latency claim survived the noise rule.** Over five runs on
  the T4, p99 inter-token latency per run ranged from 66.9 to 67.9 ms for
  continuous with the kernel, and from 71.4 to 74.6 ms for continuous. The
  ranges do not overlap ([results/latency_cont.json](results/latency_cont.json)).
  The claim is about p99 only: the worst single gap was larger with the
  kernel, 456.3 ms against 210.1 ms.
- **Measuring the tail caught two real bugs.**
  - A worst-case inter-token gap of seconds, caused by Triton JIT-compiling a
    kernel variant inside a request. Every variant now compiles at engine
    start, and the re-run's worst gap was 154.7 ms
    ([results/latency.json](results/latency.json)). The pre-fix run is not
    committed.
  - An admission wedge, where a request too big to ever fit killed the engine
    thread. Such requests are now rejected.
- **Predictions were committed before measurement.** A two-bandwidth cost
  model was calibrated only on 0.5B. Its preregistered two-point fit predicted
  the 3B decode step at 29.2 ms, and the measurement was 30.9 ms, inside the
  15% band. Its interval priors were falsified in one consistent direction:
  the T4 streams weights at 263 GB/s, outside the prior range of 105.5 to
  184.2. Its claim about vLLM was wrong. In those runs, of the engine as it was on
  2026-08-31, the percent-of-vLLM fell with scale, 0.80 to 0.67 to 0.60 at
  0.5B, 1.5B and 3B, one run of each system per size (at 0.5B the five-run
  matched rerun above gives 0.86, interval [0.71, 1.07]). That was
  consistent with what remained at scale being kernel quality rather than
  per-step overhead. It does not describe the engine since: the December
  same-session rows at the top run from 95% to 1.055 times vLLM's tok/s at
  1.5B on short prompts and 0.99x to 1.01x at 7B on an L4, and no 3B
  comparison has been run since
  ([results/scale_serve.json](results/scale_serve.json),
  [results/scale_serve_predictions.json](results/scale_serve_predictions.json)).
- **A model bigger than the GPU.** Qwen2.5-7B (15.2 GB in fp16) does not fit
  on one T4, so the runner shards layers and their KV pools across two. The
  output stays token-exact through the cut. All rows are single runs:

  | engine (7B, two T4s)  | load                   | tok/s | TTFT p99 | GPU util | source                                                         |
  | --------------------- | ---------------------- | ----- | -------- | -------- | -------------------------------------------------------------- |
  | continuous            | 8 req/s, 24 × 48 tok   | 114.4 | 3.48 s   | 37%      | [sweep_7B_cont.json](results/sweep_7B_cont.json)               |
  | paged + kernel        | 8 req/s, 24 × 48 tok   | 114.9 | 3.69 s   | 36%      | [sweep_7B_fused.json](results/sweep_7B_fused.json)             |
  | + CUDA graphs         | 8 req/s, 24 × 48 tok   | 119.1 | 3.40 s   | 37%      | [sweep_7B_graph.json](results/sweep_7B_graph.json)             |
  | + CUDA graphs         | 16 req/s, 24 × 48 tok  | 125.7 | 4.22 s   | 37%      | [sweep_7B_graph.json](results/sweep_7B_graph.json)             |
  | microbatch interleave | 8 req/s, 24 × 48 tok   | 97.2  | 0.51 s   | 36%      | [sweep_7B_pp2.json](results/sweep_7B_pp2.json)                 |
  | interleave, threaded  | 8 req/s, 24 × 48 tok   | 93.8  | 0.59 s   | 34%      | [sweep_7B_pp2t.json](results/sweep_7B_pp2t.json)               |
  | CUDA graphs           | 16 req/s, 32 × 128 tok | 151.2 | 15.30 s  | 37%      | [sweep_7B_decodeheavy.json](results/sweep_7B_decodeheavy.json) |
  | graphs + interleave   | 16 req/s, 32 × 128 tok | 142.0 | 2.34 s   | 37%      | [sweep_7B_decodeheavy.json](results/sweep_7B_decodeheavy.json) |

  The GPU utilization near 36% to 37% is the pipeline bubble. Interleaving
  microbatches did not fill it, because on this host the per-round Python
  issue time is larger than the overlap the hardware allows.
  [docs/pp.md](docs/pp.md) has the diagnostics. The interleave's measured
  value is the TTFT tail under overload: p99 fell from 15.30 s to 2.34 s at a
  small cost in throughput.

[docs/writeup.md](docs/writeup.md) has the method, the tables, and the numbers
that did not hold up. Its tables come from earlier runs than summary.txt;
each doc's status line says which.

## The audit

Each published optimization is implemented in a rig I control and ablated in
isolation, on workloads I pick instead of the one its paper picked. Every
lossless one is checked token-exact against naive before any speed number
is taken; KV quantization is lossy and is judged by perplexity and top-1
agreement instead. The
comparisons that claim a speedup are marked with their run count. The T4 rows
below are single runs from summary.txt unless a file is named.

| optimization                | result                                                                                                                                           | `make`                    |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------- |
| spec decoding, batch 1      | 2.6 (audit prompts) to 4.0 (scale-study prompt) tokens per forward on grounded text, 1.07 on generic: a property of the workload, not the method | `spec`                    |
| spec decoding, in the batch | peak 1.0x and a net loss from batch 2 on generic, up to 5.4x on grounded                                                                         | `spec-batched`            |
| prefix caching              | 70% of prefill saved with a shared prefix, 6% without, output identical                                                                          | `prefix`                  |
| KV quantization             | 8-bit: perplexity 28.0 vs 28.7, top-1 agreement 0.92; 4-bit collapses (444)                                                                      | `kvquant`                 |
| goodput under SLO           | 3.0 req/s continuous, 0.0 naive                                                                                                                  | `goodput`                 |
| roofline crossover          | predicted B* of 39, measured knee near batch 4 with SDPA; real overheads pull it in                                                              | `crossover`               |
| scale axis                  | at 0.5B, 1.5B and 3B the predicted B* moves 39, 53, 82; generic batch-1 spec stays near 1.0 tokens per forward and grounded at 4.0               | `scale-predict` / `scale` |
| chunked prefill             | left out: its payoff is tail latency the noise floor would bury                                                                                  |                           |

## Running it

```bash
uv sync                                  # .venv with torch, transformers, pytest, ruff
uv run python -m pytest -q               # fast tests, no download
make compare                             # the Mac benchmark block (needs llama.cpp + make gguf)
make all                                 # memory ablation + engine sweep + graphs -> results/
make audit                               # spec + prefix + KV-quant ablations
make bench DEVICE=cuda                   # the sweep on a GPU
```

Every `make` target runs through `uv run`, and `make` with no target lists
them all. The full GPU pipeline (ladder, trace, audit, batched spec, goodput,
vLLM ceiling) is one command, `uv run python scripts/gpu_run.py`, or the
Colab/Kaggle notebook linked at the top. See [docs/gpu_run.md](docs/gpu_run.md).
The shared-prefix comparison against vLLM and its ablations (captured
prefill, the prefix cache, torch.compile, the fused attention launch, one at
a time) are one script on a CUDA box, `python3 scripts/repro_t4.py`: it
clones the repository, installs vLLM in its own venv, and writes every
bench.compare file plus a summary (`bench/repro_summary.py`) to one
directory and one archive.
There is also a Dockerfile:

```bash
docker build -t nanoserve . && docker run --rm -v $(pwd)/results:/app/results nanoserve
```

## Serving

It runs as an HTTP server with a real request lifecycle. Concurrent clients
land in one shared queue, and the continuous batcher serves them together.

```bash
uv run python serve.py --engine paged --port 8000 --model Qwen/Qwen2.5-1.5B-Instruct --log
# picks CUDA, else MPS (Apple Silicon, fp16), else CPU

# OpenAI-compatible: point any OpenAI client at http://localhost:8000/v1
curl -s localhost:8000/v1/models
curl -s -XPOST localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":16}'
curl -sN -XPOST localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Tell me a story"}],"max_tokens":64,"stream":true}'

# native
curl -s localhost:8000/healthz
curl -s localhost:8000/info      # model, engine, device, effective dtype
curl -s localhost:8000/metrics
curl -s  -XPOST localhost:8000/generate -d '{"prompt":"The capital of France is","max_tokens":16}'
curl -sN -XPOST localhost:8000/generate -d '{"prompt":"Tell me a story","max_tokens":64,"stream":true}'
```

`/v1/completions` and `/v1/chat/completions` follow the OpenAI shapes:

- JSON or SSE streaming, ending with `data: [DONE]`;
- `finish_reason`;
- `usage`, sent in the final chunk when `stream_options.include_usage` is set;
- `response_format` with a JSON schema, for constrained decoding.

Chat requests go through the model's chat template. The benchmark harness
drives nanoserve and llama.cpp through this endpoint with one client.

- **Backpressure and load shedding.** A request is admitted only while fewer
  than `--max-queue` requests are in flight. The check and the reservation
  happen in one step, so a burst cannot overshoot. Past the limit the server
  returns a 503 instead of queueing without bound.
  `tests/test_engines_tiny.py` fires 20 concurrent requests against a limit of
  6: 6 are served and 14 shed.
- **Cancellation on disconnect.** `stream:true` streams tokens over SSE. When a
  client hangs up, the engine evicts that sequence from the running batch
  mid-step and returns its KV blocks to the pool. `make cancel-chaos` checks
  that no block leaks across thousands of abort cycles: allocator stress, plus
  the real paged engine killing a random subset of each batch mid-stream.
- **Lifecycle.**
  - Timeouts: `--request-timeout`.
  - Graceful shutdown: SIGTERM drains in-flight work.
  - Structured per-request logs: `--log` records `queued → scheduled →
first_token → finished|cancelled|timeout`, traceable by id.

`/metrics` is Prometheus text. The values below are an illustrative example,
not a measurement:

```
$ curl -s localhost:8000/metrics
nanoserve_requests_accepted_total 5
nanoserve_requests_cancelled_total 4
nanoserve_requests_timed_out_total 0
nanoserve_queue_depth 0
nanoserve_throughput_tokens_per_second 8.8
nanoserve_ttft_p99_ms 464.5
```

## The ladder

Four engines, each a step up from the last:

```
naive           one request at a time             baseline
static batching wait for N, run together          GPU idles when short reqs finish
continuous      evict finished, admit waiting     slot reused right away
paged KV cache  block allocator + free list       more sequences per byte
```

The paged engine stores KV in fixed blocks from a free list. A sequence grows
on demand instead of reserving room for the longest length it might reach. On
length-skewed sequences that drops fragmentation from 68% to 4%. With gather
plus SDPA it costs about 16% throughput against the contiguous engine, in one
T4 run, because the per-step block gather is real work even after vectorizing
it. The gain is capacity under memory pressure.

## Correctness

Each of these is checked token-for-token against naive single-sequence
decoding under greedy:

- batched decoding;
- paged decoding;
- speculative decoding, both single-sequence and in-batch, and with a draft
  model;
- prefix-cached decoding;
- batching over int8 and int4 weight-quantized models, against the same
  quantized model.

The checks include 1-token prompts, permutation across batch positions, block
boundaries, and speculative accept and reject. These change speed and memory,
not the output. The guarantee covers this list only: weight quantization is
gated on perplexity and top-1 agreement against the unquantized model, fp16
draft-model speculation on MPS left plain greedy at token 32 on one prose
prompt of three (the CPU fp32 oracle is exact), two-GPU tensor parallelism matched the single GPU on 13 of 16 rows, the captured prefill took another token than the eager path on 9 of 164 rows (each at a near tie; the T4 section), and the LoRA delta kernel, off by default, matched the two-matmul path on 29 of 32 rows at a batch of 32 (each first difference at a tie). Separately, a chaos
harness asserts that the KV block pool never leaks under cancellation. Every
block is always either free or in exactly one sequence (`make cancel-chaos`).

```bash
uv run python -m pytest -q                      # fast tests (engines + service on a tiny random model)
RUN_SLOW=1 uv run python -m pytest -q -rs       # adds the oracles that load Qwen2.5-0.5B
```

## Layout

```
server/
  request.py       Request + SamplingParams, latency/SLO properties
  model.py         ModelRunner: prefill / decode / decode_many, sampling, weight quant
  batched.py       BatchState: left-padded contiguous batched KV
  paged_cache.py   BlockAllocator: free list, block tables, fragmentation metrics
  paged_exec.py    PagedKVStore + PagedBatchState: KV in blocks, vectorized gather
  prefix_blocks.py block-level prefix sharing for the paged engine
  speculative.py   single-sequence prompt-lookup speculative decoding
  spec_batched.py  speculative decoding inside the continuous batch (paged)
  spec_draft.py    draft-model speculative decoding with adaptive k
  constrained.py   JSON-schema constrained decoding (pushdown automaton + vocab index)
  weight_quant.py  weight-only int8 / int4 linear layers
  stops.py         stop strings across token boundaries
  prefix_cache.py  prefix KV reuse
  kv_quant.py      low-bit KV cache quantization
  kernels/         Triton decode attention
  engine.py        naive / static / continuous / paged / fused / graph engines
  service.py       HTTP service: OpenAI /v1 + native /generate, admission, /metrics
serve.py           run it as a server
cpp/               C++ scheduler hot path + lock-free allocator (pybind11, `make cpp`)
bench/
  compare.py       nanoserve vs llama.cpp on this machine -> the README block
  fill_readme.py   pastes results/compare.json into README.md; --check for CI
  workload.py      open-loop Poisson load generator + prompt bank
  trace.py         Azure LLM inference trace replay
  metrics.py       throughput, TTFT/e2e/queue/TPOT tails, goodput
  sweep.py         engine x rate grid
  repeat.py        N-run stats: mean, 95% CI, noise floor
  regression.py    perf-regression gate for CI
  *_study.py       one ablation each (memory, goodput, spec, prefix, kv_quant,
                   constrained, spec_draft, weight_quant, scale, latency, storm)
  roofline.py      analytical throughput ceiling + predicted crossover
  vllm_ref.py      vLLM reference ceiling
scripts/gpu_run.py the whole GPU pipeline -> results/summary.txt
notebooks/         Kaggle/Colab GPU + scale notebooks
DESIGN.md          architecture as it is, the plan, benchmark methodology
docs/              writeup.md, kernel.md, cpp.md, pp.md, research.md, frontier/
tests/             fast tests (tiny.py: a random 2-layer model for the engines),
                   plus guarded oracles that load the real model
```

On Apple Silicon the server runs fp16 on MPS. That is token-exact against CPU
fp32 greedy on torch 2.15; bf16 is not, so it stays off. CUDA runs fp16 and
CPU runs fp32.

## CI

GitHub Actions installs with uv and runs these on every push:

- `ruff check .` and `ruff format --check .` over the whole tree;
- `make cpp` to build the C++ extension, so its tests run instead of
  skipping;
- `bench.fill_readme --check`, which requires the benchmark block to match
  `results/compare.json`, or to hold the pending notice while that file is
  absent;
- `pytest -q -rs`.

The fast suite runs every CPU engine and the real `InferenceService` over a
random 2-layer Qwen2 with a byte-level tokenizer (`tests/tiny.py`). That
covers admission and shedding, cancellation, timeouts, drain and streaming,
with no download.

A perf-regression gate (`bench.regression --check`) uses a deterministic
no-model proxy. It fails the build if paged fragmentation or capacity
regresses past its threshold. Allocator ops/s only warns, because runner
timing is noisy. A weekly scheduled job, also runnable on demand, runs the
model-loading oracles on the real Qwen2.5-0.5B on CPU. An outside probe
(`.github/workflows/uptime.yml`) checks the public endpoint and renders a
status page. Its first scheduled run fired at `13:52Z` on 4 December, about
fifteen hours after the workflow landed on main and about ten hours after it
was disabled and re-enabled in GitHub (`04:09Z`) to restart the schedule.
That was the only scheduled run in its first day, so the probe now chains
itself: a dispatched run probes every fifteen minutes for five and a half
hours, committing each probe, then dispatches the next, and the cron is
kept only as a fallback that restarts a broken chain. The first failed
probe, at `13:52Z` (no answer within twenty seconds while the server process
was running), stays in the record; its cause is not established. The probe
is reported, not a target. The endpoint runs on a laptop and is down while
it sleeps, so the status page also splits each probe by the host's state
(`bench/uptime.py --host-sleep`, from the Mac's `pmset -g log`): a probe
within 90 s of a sleep interval counts as host-asleep, and one outside the
exported record as unknown, not awake. Over the record to `03:53Z` on 13
December ([split](results/uptime/split_20261213T0353Z.json),
[probes](results/uptime/probes_20261213T0353Z.csv),
[sleep record](results/uptime/host_sleep.json)), 529 of 855 probes (61.87%)
were up. Of the 391 probes with the host awake, 382 were up (97.69%); of the
321 with it asleep, 70 were (the Mac answers during some of its brief
wakes); 143 fall outside the sleep record, which starts on 6 December. All 9
failures with the host awake came in two runs of twenty-second timeouts,
each starting soon after a wake ([outage note](docs/outage_2026-12-12.md)).
No availability is claimed beyond these measured figures. The endpoint's
test is a 72-hour soak under scripted load from outside
(`.github/workflows/soak.yml`,
`bench/soak.py`): legs of just under six hours on GitHub runners, each
dispatching the next, send a steady stream of streamed chat requests under
the public rate limit, a health check every minute, and a burst every two
hours meant to draw `429` responses and no `5xx`. Each leg's log and the
rendered status page land on the `soak` branch; time between legs counts as
unmeasured, not up. The soak ran to completion; its result is under
[Limits and negative results](#limits-and-negative-results).
`tests/test_readme_numbers.py` fails if a number in this README is not
generated or mapped to a committed result.

## Limits and negative results

- **vLLM was not decoding what nanoserve was.** Every vLLM comparison on
  Qwen2.5-1.5B-Instruct before 2026-12-08 served vLLM with a repetition
  penalty of 1.1 (the model's `generation_config.json` default, which
  `bench.compare` did not switch off) against nanoserve's plain greedy. One
  session has since rerun the short, shared-prefix and grounded-edit
  comparisons with plain greedy. On short prompts the penalty cost vLLM at
  most 6.6% of its tokens per second; on the other workloads its cost was not
  measured. On short prompts nanoserve trailed plain vLLM in every cell with the
  engine's defaults as of 2026-12-14 (95% to 97% of its tokens per second;
  88% to 96% before the fused attention launch was one of them). Since then
  it leads at concurrency 1 with the T4 skinny-GEMM table (1.055x, ranges
  apart in both orders) and still trails at 8 and 32. On shared-prefix
  serving it leads at concurrency 32 (1.04x, or 1.10x with the fused
  attention launch on). The earlier rows stay as measured. The "vLLM's
  decoding in these comparisons" paragraph under
  [Results on a T4 GPU](#results-on-a-t4-gpu) has the check, and the
  paragraph after it the rerun.
- **Against vLLM, the target is not met.** The roadmap target is 1.15 times
  vLLM's throughput on one workload. The next sentence is the stream-close
  session on grounded-edit (commit `09cb0bb`: `spec_graph` against vLLM with
  n-gram speculation, vLLM's draft length untuned and its repetition penalty
  on), and the tuned sessions later in this bullet supersede it. At concurrency 1 nanoserve is level
  (parity within noise); at concurrency 4 it is 0.95 of vLLM when every
  prompt repeats and vLLM likely serves it from its prefix cache, and on
  repeated prompts vLLM's time to first token is the lower one (44.6 ms
  against 69.1). The "Stream close" paragraph under
  [Results on a T4 GPU](#results-on-a-t4-gpu) has the runs. Against vLLM
  decoding plain greedy, the best cell is shared-prefix serving at
  concurrency 32, at 1.10 times with the fused attention launch on (1.04
  with it off), and grounded-edit at concurrency 1 is level, its sign set
  by the server order. With each server's draft length tuned (k=12 for
  both), two later sessions put nanoserve at 0.969 to 0.980 of vLLM at
  concurrency 1 and 0.941 to 0.945 at 4, so grounded-edit is closed as the
  candidate ([docs/draftk.md](docs/draftk.md#outcome-2026-12-13)).

  **Reattempted on 2026-12-25 with a cascade attention kernel, and missed
  again.** A T4 session timed 18 attention kernels alone, 14 of them
  sharing one read of the common prompt across the batch's rows. The
  fastest correct
  one saves 0.62 ms a decode step on shared-prefix serving, under the
  0.94 ms the target needs, by the rule pushed before the run
  ([the outcome](docs/cascade_kernel_t4.md#outcome-2026-12-25)). It costs
  about as much again when nothing is shared. No engine served it, so the
  1.10x above stays the best served result.
- **Speculative decoding's 1.8x is closed as missed on a T4 with these
  models.** The roadmap asks for 1.8x or better on greedy generation. With
  Qwen2.5-0.5B drafting for Qwen2.5-1.5B on one T4, the best measured
  result is 1.52x on code against a compiled graphed plain decode timed in
  the same run (1.37x on rewrites, 1.10x on prose;
  [docs/spec_compile_t4.md](docs/spec_compile_t4.md#2026-12-17-the-outcome)).
  The reason is measured: a code token costs 10.36 ms, and 1.8x of a 15.74
  ms plain step needs 8.74. Each 48.5 ms code round spends 30.8 ms drafting.
  The served draft length already matches the best fixed length, and the
  0.5B is the smallest model that shares the tokenizer. Even a free
  catch-up step would not reach 1.8x. Reopening the row needs a draft that
  agrees with the target more often, or a cheaper target step.

  **Reattempted on 2026-12-25 with a cheaper drafter, and missed again.** A
  go/no-go check trained an EAGLE-style draft head, one decoder layer over
  the 1.5B's own features, for 20 minutes and replayed speculative rounds
  offline. It models to 1.38x on the code prompts against today's plain
  step, under the 1.65x go line pushed before the run
  ([the outcome](docs/spec_eagle_check_t4.md#outcome-2026-12-25)). A head
  step costs 2.46 ms against the draft model's 6.08, but 67% of its first
  drafts are accepted against the draft model's 92%. No engine served the
  head, so the figure is a round model, and 20 minutes of training does not
  bound a longer run.
- **50 LoRA adapters under 5% is closed as missed on a T4 at rank 16.** The
  roadmap asks for 50 adapters hot-swapped at under 5% throughput cost. On
  one T4 with Qwen2.5-1.5B and 50 rank-16 adapters on q/k/v/o, the best
  measured costs are 5.5% with every row on a different adapter and 5.8%
  while hot-swapping, with the all-base skip, the fused q/k/v delta and the
  async copy all on
  ([docs/lora_qkv_t4.md](docs/lora_qkv_t4.md#2026-12-18-the-outcome)). The
  reason is measured. With every row on its own adapter, a decode step
  reads 279 MB of adapter weights. The delta launches already read them at
  210 GB/s, 78% of the 269 GB/s the same kind of card reads in a plain fp16
  sum ([bandwidth probe](results/lora_serve_defaults_t4/session/bandwidth.json)).
  A kernel at that full rate would save 0.28 ms of the 31.4 ms step with adapters (31.4 in both conditions), about 0.8 point. To bring hot-swapping under 5% it
  would need 259 GB/s, 95% of that rate; a plain copy on the card moves
  242 GB/s. Segment batching
  saves nothing here, since no two rows share an adapter. Quantized adapter
  weights were tried next and did not reopen it. With an int8 bank the
  served costs were 5.2% with every row on its own adapter and 5.6% while
  hot-swapping. int8's paired gains over fp16 were within noise, and the mixed
  gain changed sign between run orders
  ([docs/lora_int8_t4.md](docs/lora_int8_t4.md#2026-12-22-the-outcome)).
  Scored under the bands registered before any GPU run (`39a5f50`), that
  session hits 2 of 8 items and does not call the row, because it ran a
  16-warp kernel config where 4 warps were registered (3 of 8 with that
  check set aside; both costs miss their registered bands). Its bands were
  then moved after a GPU profile; under the moved bands it hits 5 of 8 and
  the row is missed. It also departed from the comparison that closed the
  row: its arms ran the 16-warp config against the unfused fp16 path, not
  the closing session's fused arms or the served 4-warp config. The int8 bank
  (`serve.py --lora-quant int8`) stays as a memory option, off by default:
  it halves the adapter bytes, and its top-1 token agrees with fp16's 0.998
  of the time. It makes no speed claim. Reopening the row
  needs rows that share adapters, a lower rank, or a GPU with more memory
  bandwidth.
- **Tensor parallel's 1.7x is closed as missed on two L4s at 7B.** The
  roadmap asks for two GPUs to serve 1.7 times one GPU's throughput on an
  8B model. With `Qwen/Qwen2.5-7B-Instruct` (Qwen2.5 has no 8B) on two L4s
  against one, at concurrency 32 with the compiled CUDA-graphed engine and
  the engine's defaults on both arms, two GPUs serve 1.431 and 1.436 times
  one in the two orders
  ([docs/tp_graph.md](docs/tp_graph.md#2026-12-20-the-outcome)). Before the
  tensor-parallel path ran CUDA graphs they served 0.965 and 0.986 times the compiled engine on one GPU. The reason is measured: the decode step
  falls from 62.6 and 62.7 ms on one L4 to 43.9 and 43.7 ms on two. Each rank reads
  0.54 of one GPU's bytes, so the part of the step that does not split is
  about ten milliseconds, as on two T4s at 3B. For 1.7 times, that part
  would have to fall to about three milliseconds. It holds the all-reduces,
  the control message to the second rank before each step and the host's
  scheduling, which were not timed one by one, and the two GPUs' link is
  unknown (`nvidia-smi topo -m` failed on the host). Reopening the row
  needs that part cut by about two thirds, or GPUs joined by a faster link.
- **The 7B row is not met: 90% reached on one host, not replicated on a second.** On Kaggle's two T4s at
  concurrency 32, with the LM head split by vocabulary, nanoserve served
  0.946 to 0.956 of vLLM's tok/s on one host, in both orders, and that was
  not replicated on a second host at the same code, where it served 0.871
  and 0.885 ([outcome](docs/tp7b_gap.md#the-outcome-2026-12-23),
  [replication](docs/tp7b_gap.md#the-replications-outcome-2026-12-23-secondary)).
  No further 7B sessions are planned for this row.
  - **The hosts:** on the primary host the 70 W power cap held vLLM's GPU 0
    at much lower clocks than nanoserve's (652 against 992 MHz;
    [the clocks](docs/tp7b_gap.md#the-clocks-2026-12-23-after-the-outcome)).
    On the replication's host the two engines' clocks were close, and the
    ratio stayed near an earlier session's level before the split (median
    0.882). So the first host's hit is consistent with the host.
  - **The fix alone:** on the primary host, the split head saves about 1.79
    ms of GPU (kernel) time per step (1.42 and 2.17 ms against the two
    replicated runs alone).
  - **What is still slower:** nanoserve's TPOT stays 2.3 to 3.0 ms above
    vLLM's on the primary host and 6.3 to 7.4 ms above it on the
    replication's.
- **Reopened on 2026-12-24, and not reattempted.** The missed targets were
  reopened and ranked by whether meeting one would change a headline claim,
  and by whether a new idea stands behind a fresh attempt. Four are recorded
  as not reattempted. Three have no new idea behind a retry, and one is met
  in another form:
  - **tensor parallel's two-GPU target:** the LM head split by vocabulary
    landed after the closing session, but the closing note needs the part
    of the step that does not split cut by about two thirds, far more than
    the split head saved on two T4s. No idea is in hand for the rest, and
    the cards this project can use without spend, Kaggle's, are T4s;
  - **the LoRA target:** a kernel at the card's full plain read rate would
    save about a point, by the closing note, and the routes that note names
    change the test (shared adapters, a lower rank, another GPU);
  - **the 7B row on two T4s:** the roadmap's one-GPU form is met on an L4
    (the 7B row in the results table);
  - **time to first token at concurrency 32:** no idea beyond the retries
    its closing session already ran ([ttft_repeat](docs/ttft_repeat.md)).

  The 1.15x target against vLLM was reattempted on 2026-12-25 behind a
  prediction pushed before its run, and missed again (its row above).
  Speculative decoding's target was reattempted on 2026-12-25 and missed
  again (its row above). Their old misses above stay as recorded. One idea for the 1.15x
  target was dropped before any GPU time: serving the grouped tensor-core
  attention kernel (flag 3) on the T4. The Triton version pinned here
  lowers a dot to tensor cores only on Ampere and later cards, and the T4
  is a Turing card, so flag 3 compiles FMA dots there
  (docs/fused_default.md). The grouped kernel
  without tensor cores, flag 2, was already timed on a T4 within noise of
  the per-head kernel
  ([flag 2](results/stepprof_t4_attn_f2_r1.json),
  [again](results/stepprof_t4_attn_f2_r2.json)). One idea for speculative
  decoding was dropped the same way: cutting the draft model's output
  vocabulary, which needs no training. The draft model's LM head is too
  small a share of its step. With that head free and acceptance unchanged,
  the round model stays under the target against today's plain step
  ([the draft-head check](docs/spec_eagle_check_t4.md) has the arithmetic).
- **The local argmax for greedy steps under tensor parallel is on by
  default at two ranks**, where the second session below measured it.
  `NANOSERVE_TP_LOCAL_ARGMAX=0` turns it off, and `=1` turns it on at other
  sizes, which stay off by default because none was measured. Each rank
  takes the argmax of its half of the vocabulary and the ranks gather 64
  numbers a step instead of the full logits. It applies only when every row
  in the step is greedy and unconstrained. A step with a sampled or
  constrained row, and every prefill, gathers the full logits as before.
  With one GPU there is no split head, so nothing changes. With CUDA
  graphs, each batch bucket also records a second graph for the local
  argmax, which costs graph memory and startup time. The default also
  covers GPUs and models at two ranks that were not measured; only Kaggle's
  two T4s on Qwen2.5-7B were. On Qwen2.5-7B
  on Kaggle's two T4s, nanoserve against itself in two sessions, at batch
  32
  ([docs/tp_local_argmax_t4.md](docs/tp_local_argmax_t4.md#the-outcome-2026-12-23)):
  - **Served at concurrency 32, first session:** TPOT p50 fell 0.94 ms
    (0.74 and 1.14 by order), to 54.12 to 54.92 ms from 55.11 to 55.81, and
    tok/s rose 1.015x. The ranges do not overlap.
  - **Per step, first session:** the gather's kernel time fell from 0.89 to
    0.02 ms. But the step runs' frozen verdict is "no measurable saving",
    with 0.27 ms of GPU time saved. The evidence points to the first
    (switch-off) run running cooler and faster than the three after it. The
    prediction held 3 of 7 items. That verdict stays the result for its own
    claims.
  - **Per step, second session, both arms in one process**
    ([docs/tp_argmax_alt_t4.md](docs/tp_argmax_alt_t4.md#the-outcome-2026-12-24)):
    after a warm-up until both GPUs were steady, 25 passes alternated off
    and on, A B A B ... A, and each on pass was scored against its two
    neighbours. GPU busy time per step fell 0.93 ms (every one of the 12
    pairs positive on both ranks): the on passes ranged 49.90 to 50.25 ms
    a step and the off passes 50.68 to 51.17. Wall time per clean step fell
    0.82 ms: 52.19 to 52.55 ms on, 53.06 to 53.25 off. Neither pair of
    ranges overlaps. The kernels the switch leaves alone were unchanged on
    net: a mean of -0.02 ms, with the 12 pairs from -0.21 to 0.21. The frozen
    verdict is "saves GPU time", and the prediction held 7 of 7 items.
- **On a 7B model on one L4, nanoserve trails vLLM at concurrency 8, and
  its first token comes later at 32.** At concurrency 32 it reached vLLM's
  tokens/s only once the per-head attention kernel was replaced: 0.93x
  before, 1.00x after on shared prefix. A step profile had put the whole of
  the decode step's gap in that kernel ([profile](docs/l4_7b_gap.md#result),
  [kernel sweep](docs/l4_attn_sweep.md#result),
  [served](docs/l4_tc_serve.md#result)). With the engine's defaults
  ([result](docs/l4_pack_attn.md#result)) it serves 0.99x at concurrency 8
  with ranges apart in each order. Its first token comes earlier than vLLM's at 8, and
  later at 32: by 10.7 ms on short prompts and 80.8 ms on shared prefix,
  pooled.
- **The time-to-first-token prediction missed.** The
  [prediction](results/ttft_prediction_t4.md), committed before the run, put
  the admit fix at 55 to 62 ms; it measured 66.5. In-process
  ([fix](results/ttft_split_t4_fix.json),
  [base](results/ttft_split_t4_base.json)), one admit of a workload prompt
  fell from 69.8 to 63.0 ms. Tokenizing once saved 1.6 ms and last-position
  logits 0.9, against predicted savings of 2 to 6 and 5 to 7; the rest of
  the drop is not yet explained. The prefill's forward spends 36.6 to 39.0 ms
  issuing kernels from the CPU at every prompt length measured, so launch overhead, not the LM head, was most of what was left, and a captured prefill was the next lever. It has been the default since 2026-12-14, and time to first token at concurrency 1 now meets the roadmap's 1.10 (the short-prompts row at the top).
- **The public endpoint's availability is the laptop's, not the server's.**
  The 72-hour soak covered 74.17 h. Chat requests succeeded 75.6% of the
  time and health checks 72.7%
  ([cause split](results/soak_causes_20261204T1834Z.json), a manual stop's
  28 rows left out). The Mac hosting it was asleep for 30.18 of those hours
  (the union of its sleep intervals from `pmset -g log`,
  [here](results/soak_mac_sleep_20261204T1834Z.csv); 8.73 h began on AC
  power and 21.45 h on battery; `bench/soak_causes.py`). Of 3,056 chat
  failures, 3,055 came within 90 s of a sleep interval, as did all 1,175
  health failures. More than 90 s from any sleep interval, chat succeeded on
  7,568 of 7,569 requests (the miss was a `429` right after a burst) and
  health on 2,496 of 2,496; with no margin at all, chat succeeded on 7,928
  of 8,036. The bursts also drew 503s, not only 429s: the public queue holds
  8, so the server sheds what the rate limiter lets through. Two burst
  requests got a `502` from the tunnel: one at `2026-12-06T03:17:16Z` while
  the Mac was awake (cause unknown), one at `12:41:49Z` while it slept. The
  roadmap's 99.9% over 90 days was replaced on 2026-12-04 by this 72-hour
  soak, and no availability target is claimed: a 24/7 endpoint needs
  always-on hardware, such as a rented GPU.
  The outside probe shows the same split: 97.69% of probes up while the host
  was awake against 61.87% overall (above).
- **At 3B vLLM was well ahead in the one comparison made there, with the engine as it was on 2026-08-31; at 0.5B parity is not excluded.** On the matched workload at 3B, one run per system, the graphed engine served 232.0 tok/s against vLLM's 386.2; at 0.5B the ratio is 0.86, with an interval that includes parity (the T4 section). No 3B comparison has been run since, and vLLM's version was not recorded in those runs. The December rows at the top are the current engine at 1.5B and 7B. The engine ladder's vLLM run served another workload and draws no ratio.
- **On a Mac, llama.cpp is faster.** On an Apple M4, nanoserve's gather
  engine on MPS serves 76% of llama.cpp's tokens per second at concurrency
  1, falling to 56% at concurrency 32 (the table below).
- **Single runs.** The T4 engine ladder is one run per engine, from a session
  whose raw JSON was not kept; `results/summary.txt` is the artifact, and
  the ladder paragraph says how its figures were rounded.
- **A verify-attention kernel made speculation slower.** It is correct on
  the T4 but serves 0.82 to 0.84 of the flag-off throughput;
  [Verify attention: a negative result](#verify-attention-a-negative-result)
  has the runs.

### Verify attention: a negative result

A `spec_graph` verify step runs each sequence's last token and draft as
separate rows of one decode step, and every row re-reads the same K/V; at
batch 4 attention is about half of the verify step's extra time over a plain
step ([offline profile](results/stepprof_t4_stepsplit.json)). A Triton
kernel that gives each draft segment and head one program, reading the K/V
once for all of the segment's rows
(`server/kernels/verify_attention_triton.py`, off unless
`NANOSERVE_VERIFY_ATTN=1`), is correct on a T4: its CUDA tests pass,
`bench.spec_check` finds no divergence from the plain graphed engine, and
served outputs match vLLM's on all 32 prompts. It is also slower at every
measured shape: 2.0 to 3.8 times the per-row kernel's time for one layer's
attention ([microbench](results/verify_attn_bench_t4.json)), apart from one
cell at 4.0 whose five verify-kernel repetitions ranged from 121 to 297 µs,
while SDPA over K/V gathered beforehand takes 78 to 98 µs. The offline step grows from 17.8
to 21.6 ms at batch 1 and from 25.8 to 32.3 at batch 4, and served
throughput falls to 0.82 of the flag-off runs at concurrency 1 and 0.84 at
concurrency 4, with every flag-on run below every flag-off run
([summary](results/attnv2_t4_summary.json), same session, order on, off,
off, on). The likely causes, not yet tested: one program per segment and
head leaves a dozen busy programs per segment for the T4's 40
multiprocessors, and the probabilities-times-values product runs as an fp32
dot without tensor cores. Splitting the context across programs and an fp16
product are the next things to try. The flag-off runs reproduce the "Stream
close" paragraph under [Results on a T4 GPU](#results-on-a-t4-gpu): at
concurrency 1 they serve 224.9 tok/s against 219.8 for vLLM, each the mean
of every file's first and second runs, and 226.1 against 222.0 over the
second runs alone.

### Benchmark: nanoserve vs llama.cpp on this Mac

<!-- compare:start -->
<!-- prettier-ignore-start -->

**Headline (2026-12-03 17:48, 1-minute load average at most 3.6 on 10 cores during the runs):** serving `Qwen/Qwen2.5-1.5B-Instruct` in fp16 with greedy 128-token completions on this Apple M4 (16 GB), `nanoserve/paged` on MPS delivers 76% at concurrency 1, 72% at concurrency 8 and 56% at concurrency 32 of `llama.cpp/metal` output tokens/s (llama.cpp 1.1.0 build 12774, same GGUF weights, same client, 5 runs per cell). TTFT p50 is 99 ms against 45 ms at concurrency 1 and 771 ms against 92 ms at concurrency 32.

| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | llama.cpp/metal | 31.5 (30.8–32.1) | 45 (45–45) | 56 (52–61) | 31.6 (31.0–32.3) | reference |
| 1 | nanoserve/paged | 23.8 (23.6–23.9) | 99 (97–101) | 140 (106–260) | 41.4 (41.1–41.6) | 76% |
| 8 | llama.cpp/metal | 203.0 (199.1–206.8) | 270 (249–292) | 367 (297–459) | 37.3 (36.9–38.0) | reference |
| 8 | nanoserve/paged | 147.0 (140.7–149.4) | 282 (263–295) | 678 (341–1370) | 51.9 (51.2–53.1) | 72% |
| 32 | llama.cpp/metal | 552.6 (522.2–562.5) | 92 (71–169) | 254 (76–947) | 57.1 (56.7–57.8) | reference |
| 32 | nanoserve/paged | 311.7 (308.7–313.1) | 771 (718–837) | 1054 (881–1164) | 97.0 (95.9–99.0) | 56% |

Noise floor: the reference against itself spreads up to 7.3% of its mean tokens/s across 5 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.6) and no other process above 50% CPU or holding 1 GB or more (swap used at most 4.4 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.

<!-- prettier-ignore-end -->
<!-- compare:end -->

`make compare` writes this block (`bench/compare.py`, then
`bench/fill_readme.py`). No number in it is typed by hand. Both servers get
the same 32 prompts through the same streaming OpenAI-style client at a fixed
concurrency. EOS is ignored on both, so every request emits exactly
`max_tokens` tokens, and the harness checks this. The reference server's own
run-to-run spread is the noise floor. Before each run the harness records the
load average and every other process above 20% CPU, and waits for the machine
to go quiet. It refuses to write the block if any run was contended.
[DESIGN.md](DESIGN.md) §3 has the full procedure. It needs
`brew install llama.cpp` and `make gguf`, a 3.6 GB download.

Two things the block does not show. Swap in use was uneven between the
servers: llama.cpp's runs started with 2.5 to 2.7 GiB and nanoserve's with
3.9 to 4.3 GiB. Each latency cell is the mean of the five runs' own
percentiles; at concurrency 32 one llama.cpp run had a TTFT p50 of 169 ms
and the other four 71 to 73 ms, so that cell's median is 73 ms against its
mean of 92. Against the roadmap's TTFT p50 target, within 10% of the
reference, concurrency 8 is inside it (282 against 270 ms, 5% above) and
concurrency 1 and 32 are not (99 against 45 ms, 771 against 92).

### Since the Mac table: kernel, speculation, quantization, structured output

Measured on the same Mac the same evening, `Qwen/Qwen2.5-1.5B-Instruct` in
fp16 on MPS, each from a committed result. These runs measured the working
tree that became commits `85bb4e8` to `51ae345`; the result files' `git`
field names its parent, `14406ab` (studies now also record a dirty flag and
a hash of the uncommitted code). The 3B quantization run and the LoRA
study ran later, under the bench lock at commit `154bd97` (clean tree). No
other process held 1 GB or more when any of them started, but the machine
was less quiet than for the table: swap in use at the start was 4.1 to 7.2
GiB for the first group and 8.2 GiB for the 3B quantization run. The
speculative-decoding study was
rerun on 4 December under the bench lock at commit `154bd97` (clean tree):
it started at load 1.6 with 5.8 GiB of swap in use and no other busy
process, and each of its 30 timed passes started only once the 1-minute load
was under 2.5 (the gate checks the start of a pass; during the prose passes
the load rose to 2.9).

- **Paged decode attention as a Metal kernel.** The fused engine reads K and
  V straight from the paged pool in a Metal kernel instead of gathering
  every sequence's cache each step. Against the gather engine the table
  above runs, timed here on the engine directly rather than over HTTP (so
  its batch-32 figure is not the table's concurrency-32 row), it decodes
  168.3 against 148.6 tok/s at batch 8 (1.13x) and
  346.8 against 290.0 at batch 32 (1.19x), every output token-exact, with
  no overlap between the five-run ranges
  ([results/metal_study.json](results/metal_study.json)). The benchmark table has not been re-measured with this engine.
- **Speculative decoding with a draft model.** Qwen2.5-0.5B-Instruct
  drafting for the 1.5B at batch 1 gives 1.40x on code, 1.27x on structured
  rewrites and 0.99x on open prose, the means of five runs
  ([results/spec_draft.json](results/spec_draft.json)). Trying prompt
  lookup first (`--lookup 3`: propose what followed the last 3 tokens
  where they already occur in the context, and call the draft model only
  on a miss) lifts structured rewrites to 1.34x (1.30 to 1.37, clear of
  plain drafting's 1.25 to 1.29); code (1.40x) and prose (1.03x) are
  within noise of plain drafting
  ([results/spec_draft_hybrid.json](results/spec_draft_hybrid.json),
  same lock and gate, started with a browser renderer process at 33.4% CPU,
  the display server at 25.5% and 6.4 GiB of swap in use). The
  roadmap target is 1.8x; this machine does not reach it. On a Kaggle T4
  the eager draft model is a loss (0.85x on code: its forward costs nearly
  what the target's does); stepping it through the CUDA-graphed decode path
  (`draft_graph=True`) gives 2.14x on code, 1.84x on rewrites and 1.35x on
  prose against the same eager plain decode, but 1.00x on code against the
  target's own graphed decode, so the row is still missed
  ([docs/spec_graph_t4.md](docs/spec_graph_t4.md)). Verifying through the
  graphed step too (`verify_graph=True`) lifts that to 1.35x on code, 1.21x
  on rewrites and 0.97x on prose against the target's graphed decode (2.76x
  on code against eager plain); the row is still missed, and drafting is
  now two thirds of each round
  ([docs/spec_verify_t4.md](docs/spec_verify_t4.md)). Feeding the
  drafter's two catch-up tokens after a fully accepted round in one step
  (`merge_catchup=True`) brings that to 1.48x on code, 1.33x on rewrites
  and 1.06x on prose; the row is still missed
  ([docs/spec_catchup_t4.md](docs/spec_catchup_t4.md)). With compiled
  layers in the draft, the verify and the plain decode it is scored
  against (`graph_compile=True`), each run timed beside its own graphed
  plain decode, speculation gives 1.52x on code, 1.37x on rewrites and
  1.10x on prose; 1.8x is out of reach for these two models on a T4
  ([docs/spec_compile_t4.md](docs/spec_compile_t4.md)). In fp16 one
  prose output of three leaves plain greedy at token 32, because verifying several tokens
  in one forward rounds differently from one token at a time; the CPU fp32
  oracle is exact.
- **Weight-only int8 and int4.** int8 cuts the weights from 2944 to 1697
  MiB, moves held-out perplexity from 13.365 to 13.359, and lifts batch-1
  decode from 24.7 to 35.9 tok/s. At batch 8 it is slower, 148.4 against
  159.0: the fused int8 matmul wins as a matrix-vector product and loses
  as a matrix-matrix one, so it pays for single-stream latency only. int4
  reaches 44.1 tok/s at batch 1 for 10.8% more perplexity (speeds are the
  mean of two repetitions of 20 decode steps per batch size;
  [results/weight_quant.json](results/weight_quant.json)). At 3B
  (`Qwen/Qwen2.5-3B-Instruct`) int8 cuts the weights from 5885 to 3242 MiB
  with perplexity 11.340 against 11.329, and int4 to 2000 MiB for 13.128,
  15.8% more ([results/weight_quant_3b.json](results/weight_quant_3b.json)).
  The 3B speeds are not reported: the machine swapped during that run.
  On a T4 (`Qwen/Qwen2.5-1.5B-Instruct`, the served engine) the row took
  two scored Kaggle sessions. The first was not called: the served A/B
  against fp16 ran into its 30-minute cap and wrote no figures. It did
  show int8 holding quality on CUDA, perplexity 13.360 against 13.350 and
  top-1 agreement 0.984, and int4 not running at all (torch has no int4
  kernel for the T4's compute capability 7.5; 0 of 196 projections
  converted). The second, registered after seeing the first, ran as
  written and missed the row, as it predicted: int8 decoded at 0.222
  times fp16's tokens/s one request at a time (14.3 against 64.6; 0.221
  to 0.223 over 6 rounds in both orders) and 0.067 times at 8 (29.7
  against 440.5). Read from its source, torch 2.15's CUDA int8 kernel
  computes one output per thread, which fits these figures; on this card
  weight-only int8 saves memory and costs speed
  ([docs/weight_quant_t4.md](docs/weight_quant_t4.md), both predictions
  pushed before their sessions;
  [session 1](results/weight_quant_t4/summary.json),
  [session 2](results/weight_quant_t4b/summary.json)). A Triton int8
  decode GEMV (`server/kernels/int8_gemv.py`, now the int8 path for up to
  16 rows; `--quant int8_aten` keeps torch's kernel) was tried next. Its
  scored session was not called: the tests part failed on a bug in a test
  the row added, which read the kernel's launch counter for the whole
  pytest process, and the prediction allows no rerun for a harness bug;
  that stays the row's scored outcome. A second session, secondary, ran
  outside that host-failure clause by control's approval, registered in a
  dated addendum with the same bands, and missed the row as predicted:
  int8 through the kernel decoded at 0.617 times fp16's tokens/s one
  request at a time (39.1 against 63.5; 0.612 to 0.621 over 6 rounds in
  both orders) and 0.130 times at 8 (0.127 to 0.133), at perplexity
  13.358 against 13.350 and top-1 agreement 0.984. Against 0.223 and
  0.068 with torch's kernel above, that is faster than torch's kernel,
  still slower than fp16, and far under the 1.74 times the smaller weights
  would allow ([docs/int8_gemv_t4.md](docs/int8_gemv_t4.md), prediction
  and addendum pushed before their sessions;
  [session 1](results/int8_gemv_t4/summary.json),
  [session 2](results/int8_gemv_t4/summary2.json)). A 7B model in fp16
  does not fit a 16 GB T4, so the roadmap's 7B to 8B row at concurrency 32
  against vLLM was run on two T4s, where it is not met (the 7B row above;
  [status](docs/tp7b_gap.md#the-rows-status-2026-12-23-after-the-replication)).
- **JSON-schema constrained decoding.** 1,000 random nested schemas,
  every output validated with jsonschema:
  0 violations, constrained decoding at 24.8 tok/s
  against 25.4 unconstrained
  ([results/constrained_suite.json](results/constrained_suite.json)). The
  first run had one violation, a document cut mid-number by
  `max_tokens` ([before](results/constrained_suite_before_budget.json));
  the constraint now knows the token budget and only allows tokens after
  which the document can still be closed in the tokens left. On a T4 with
  the served engine (`paged_fused_graph`, CUDA graphs and the Triton
  attention kernel), 8 requests at a time, the same 1,000 schemas give 0
  violations and 0 errors, with 1 output cut by `max_tokens`
  ([docs/constrained_t4.md](docs/constrained_t4.md), predicted before the
  Kaggle session; [results](results/constrained_t4/summary.json)).
  Constraints cost throughput there: plain decoding took 0.688 of the
  constrained wall time in the mean (0.629 and 0.747 by first arm), though
  through a harness defect the doc describes the constrained arm decoded
  3.7% to 6.1% fewer tokens than plain in each round.
- **Many LoRA adapters in one batch.** 50 rank-16 adapters on q/k/v/o, a
  batch of 32 with every row on a different adapter: throughput falls from
  284.0 tok/s (280.2 to 287.8) for the plain model to 241.0 (236.7 to
  246.8), a 15.2% cost, and to 232.4 (230.0 to 235.1), 18.2%, while one
  adapter is unloaded and a fresh one loaded every 8 decode steps. With the
  adapters installed and every row on the base model it runs 286.8, within
  noise of plain. The roadmap target is under 5%, so this is a miss
  ([results/lora_study.json](results/lora_study.json); five runs per
  condition at commit `154bd97` under the bench lock, each started at a
  1-minute load under 2.5; the study began with a browser renderer process at 80.7%
  CPU, the display server at 40.9% and 7.1 GiB of swap in use, and neither process
  was over the harness's limit by its end).
  The gather cache (`6c406ad`: each adapted projection keeps its gathered
  adapter weights until the batch's rows or the adapter bank change) was
  measured against its parent `b541bef` on a Kaggle T4 in one session,
  same study on CUDA, three runs per condition, in two rounds with the
  commit order reversed: the cost with every row on a different adapter
  fell from 37.1% to 20.1% and while hot-swapping from 38.5% to 25.1% (means of
  the two rounds; mixed throughput 357.8 to 452.9 tok/s, the plain model
  569.5 and 566.4). Still a miss against 5%
  ([before](results/lora_study_t4_b541bef_r0.json),
  [after](results/lora_study_t4_6c406ad_r0.json); the `_r1` files hold the
  reversed round). The Mac figures above predate the cache.
  The delta kernel (`server/kernels/lora_delta.py`, off by default, on with
  `NANOSERVE_LORA_KERNEL=1`) replaces the two batched matmuls per adapted
  projection with one launch that reads the bank by slot. It was measured on
  a Modal T4 with one vCPU at `410c4cd`. Per call it is faster at every
  projection shape: 20.7 against 31.1 µs as a replayed CUDA graph at the
  widest shape and a batch of 32, and 52.1 against 56.2 µs eager, where the
  launch from Python is most of both
  ([microbench](results/lora_delta_bench_t4.json); within one fp16 step of
  its fp32 reference, and deterministic). Its greedy tokens match the
  two-matmul path on 6 of 8 rows at a batch of 8 and 29 of 32 at a batch of
  32 over 64 tokens, and every row that differs first differs at a tie
  ([check](results/lora_kernel_check_t4.json)). End to end it does not close
  the gap. With every row on a different adapter the cost is 20.0% against
  19.3% for the two matmuls, within noise; while hot-swapping it is 21.4%
  against 24.3%, the one change outside noise (five runs per condition,
  [study](results/lora_study_t4_kernel_ab.json)). The packed bank alone,
  against the bank before it at `4569e8f` in two rounds with the order
  reversed, changes neither cost by more than the drift within the session,
  where the plain model moved from 656.9 to 678.3 tok/s
  ([rounds](results/lora_study_t4_swap_packed_r0.json), with the `base` and
  `_r1` files beside it; [session](results/lora_kernel_t4_session.json)).
  The eager engine pays 112 adapter launches from Python each step, so the
  kernel's per-call gain mostly disappears there. Timed as replayed graphs,
  the kernel's calls would come to 1.80 ms a step against 3.03 ms for the
  matmuls, so
  the next step was LoRA under CUDA graphs. `paged_fused_graph` now serves
  adapters through a capturable path, and on a Kaggle T4 the same 50
  adapters with every row on a different one cost 5.6% through the kernel
  and 8.7% while hot-swapping, against 19.5% and 20.9% on the eager engine
  in the same session: still a miss against 5%, half a point over with
  every row on a different adapter and 3.7 points over while hot-swapping.
  The plain model runs 1,146.9 tokens/s graphed against 564.1 eager, so with
  adapters
  the graphed engine serves 1.92 times what the eager one serves without
  them. Under graphs every row runs the adapter math, so rows on the base
  model pay too (23.5%, measured on the two-matmul path only), and the
  two-matmul path, which gathers each row's adapter every step, costs
  27.1%; the kernel is the path to use there
  ([prediction and outcome](docs/lora_graphs_t4.md), six of seven;
  [summary](results/lora_graphs_t4/summary.json)). The kernel is now the
  graphed engine's default LoRA path. A second T4 session with it measured
  6.6% with every row on a different adapter and 9.0% while hot-swapping,
  still a miss, and rows on the base model 4.3%, their runs overlapping
  the plain model's, against 23.7% on the two matmuls. Every arm ran at the
  T4's power cap, the kernel arms 94 to 131 MHz below the plain model. Per
  MHz their costs come out below zero, an adjustment that over-corrects and
  so does not say how much of the cost the lower clock explains; the lower
  clock may itself be the kernel's doing at the cap (not measured)
  ([prediction and outcome](docs/lora_kdef_t4.md), seven of seven;
  [summary](results/lora_kdef_t4/summary.json)). A third session split a
  hot swap's cost: most of it was staging the adapter on the host, 6.8 ms a
  swap, not copying it. With staging on a worker thread, as a server's HTTP
  thread does it, and the copy on a side stream (`LoRABank(async_copy=True)`,
  now the default), hot-swapping cost 5.9% against 5.5% with every row on a
  different adapter. The row stays missed on the mixed cost itself
  ([prediction and outcome](docs/lora_swap_t4.md), seven of eight;
  [summary](results/lora_swap_t4/summary.json)).
  A fourth session went after the kernel's fixed cost. When no row has an
  adapter, the graphed engine now replays a second recording without the
  adapter math (`LoRABank.skip_idle`, now the default): base-only batches
  cost 0.5% against the plain model, down from 3.5%. One launch for the q,
  k and v deltas (`set_qkv_fused`, off by default) gained only 0.2 points
  with every row on a different adapter, and only when it ran first, so it
  stays off. The row stays missed, at 5.5% with
  rows on different adapters and 5.8% while hot-swapping
  ([prediction and outcome](docs/lora_qkv_t4.md), six of seven: the clock
  control missed; [summary](results/lora_qkv_t4/summary.json)). The served
  bank allocates its pinned staging buffers when it is built, before the
  engine captures any graph, and a load never allocates pinned memory.
  A fifth session held the adapters as int8 (`serve.py --lora-quant int8`,
  off by default): half the bytes, but no faster in the served step
  ([prediction and outcome](docs/lora_int8_t4.md), 2 of 8 items on the bands registered first, the row not called;
  [summary](results/lora_int8_t4/summary.json)).

## License

MIT, see [LICENSE](LICENSE).
