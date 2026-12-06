# TTFT on a T4: prediction before measuring (2026-12-06)

Written before `bench/ttft_split.py` ran anywhere, so the T4 run can be
scored against it. The inputs are committed data, not new measurements.

## What is known

- `spec_graph`, grounded-edit, concurrency 1, Qwen2.5-1.5B fp16 on a T4
  (results/stepsplit_t4_*.json, fix runs): mean TTFT 69.0 ms on second runs,
  70.2 ms on a prompt's first sight. Prompts are 324 to 368 tokens (mean 345).
- A least-squares line of TTFT against prompt length over those 64 requests
  gives about 0.108 ms per prompt token plus 31.6 ms. The range is only 44
  tokens wide, so the intercept is an extrapolation and loose.
- The serving loop's profile (results/stepsplit_t4_loopprof/, batch 1) gives
  1.285 ms of admit per pass over 3,892 passes for 72 requests, about 69 ms
  of admit per request. Admit is therefore nearly all of TTFT; the HTTP
  side and the first chunk's delivery are small.
- vLLM's TTFT is 90.9 ms on a prompt's first sight and 44.7 ms on a cached
  repeat (its prefix cache).

## The admit path today

`PagedBatchState._add_batched` runs the HF model eagerly (spec_graph's
`GraphedDecode` has no `prefill`):

1. The prompt string is tokenized up to three times on the engine thread:
   `can_admit`, `add`, and the spec state's `add` each call
   `Request.input_ids`, which re-encodes.
2. One eager forward over the whole prompt with a 2D attention mask of ones.
   transformers builds a 4D mask from it, and SDPA runs with an explicit mask.
3. The LM head runs on every prompt position: 345 x 1536 x 151,936, about
   161 GFLOP, and a 105 MB fp16 logits tensor, to use one row.
4. KV is copied into the paged pool layer by layer (`write_range`, 28 layers).
5. The device tables and lengths are rebuilt, and the spec context list is
   built.

## Prediction for one 345-token admit on the T4

| part                                              | predicted ms | why                                                  |
| ------------------------------------------------- | ------------ | ---------------------------------------------------- |
| model body on the GPU                             | 30 to 36     | 2 x 1.31e9 x 345 = 0.90 TFLOP at 25 to 30 TFLOP/s    |
| LM head over all positions                        | 5 to 7       | 161 GFLOP at the same rate                           |
| tokenization, 3 x                                 | 3 to 8       | fast tokenizer on ~1,400 characters, slow Kaggle CPU |
| eager launch and Python not hidden behind the GPU | 10 to 20     | ~1,000 kernel launches through HF's eager layers     |
| KV write and bookkeeping                          | 1 to 3       | 56 copies plus small host-to-device uploads          |
| total                                             | 60 to 74     | observed 69                                          |

## Predicted effect of each fix

- Logits for the last position only (`logits_to_keep=1`): minus 5 to 7 ms.
- Tokenize once per request: minus 2 to 6 ms.
- No attention mask when the batch has no padding (causal SDPA): minus 0 to
  3 ms.
- Together: TTFT at concurrency 1 from 69 to about 55 to 62 ms. That is
  still above vLLM's cached 44.7 ms and further below its first-sight
  90.9 ms.
- The rest is the model body and launch overhead. Closing it further needs
  a graphed or compiled prefill, or a prefix cache in `spec_graph` (which is
  what gives vLLM its 44.7 ms on repeats). Neither is in this change.

## How it will be checked

On the T4, `bench/ttft_split.py` times each part in-process:

- before and after, at 32 to 512 tokens and on the workload's prompts;
- reporting GPU time against CPU issue time, which tells launch-bound from
  compute-bound.

A same-session served A/B against vLLM then measures served TTFT on warm
runs only (the first run is discarded and the text says so). It reports
TTFT both on first sight and on repeats, because vLLM's prefix cache makes
those two different numbers.

## Addendum before the T4 run (2026-12-06, still unmeasured)

- Dropped: the no-mask lever. Under `use_triton_attention` the prefill
  gets transformers' eager-style float mask and falls back to SDPA with it,
  and a T4 has no FlashAttention kernel, so removing the mask buys little
  and risks the token-exact outputs.
- Kept: tokenize once (`Request.input_ids` caches per tokenizer) and
  last-position logits (`logits_to_keep=1`). A CPU run of the bench on the
  Mac (not a T4 number) put one encode of a 350-token workload prompt at
  4 to 6 ms, so three encodes may be nearer the top of the 3 to 8 ms range
  above, or past it on Kaggle's CPU.
- The served run adds vLLM n-gram with prefix caching off. Prediction for
  it: TTFT at concurrency 1 near its first-sight 90.9 ms on every run,
  since nothing is cached. nanoserve after the fix: 55 to 62 ms on every
  run. If both hold, nanoserve's TTFT is about 30 ms lower than vLLM
  without its prefix cache, and vLLM with its cache keeps the lower TTFT on
  repeated prompts (about 45 ms).
- Throughput should not move: the fix touches only admit, which is about
  1.3 ms per pass at concurrency 1.
