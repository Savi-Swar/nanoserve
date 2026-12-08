# Batched prefix hits on a Colab T4, commit 76373f3 (2026-12-08)

One Colab session on a free Tesla T4 ran three checks at commit
`76373f31e33b33eed6b0d4a8715e502c16ae8b90` (clean tree), fp16,
Qwen/Qwen2.5-1.5B-Instruct, torch 2.15.0+cu132, vLLM 0.34.0 in its own venv
(torch 2.14.0+cu130). All parts finished with exit status 0 in 45.0 minutes.

**What is and is not in this file.** The tables and scalar fields below were
read from the notebook's output and are verbatim. The per-request data
behind them (about 200 KB of JSON) was not retrieved from the notebook and is
not committed, so nothing here can be recomputed from samples. Kaggle, where
the earlier sessions ran, had refused the run: the account's weekly GPU quota
was used up.

**vLLM's decoding in part (b).** vLLM was served as in every earlier session:
without `--generation-config vllm`, so with the repetition penalty of 1.1
from the model's `generation_config.json` (see
[served_text_probe.json](served_text_probe.json)). Part (c) ran vLLM offline
with explicit sampling parameters and no penalty.

## (a) GPU token check of the batched hits

`python -m bench.gprefill_check --device cuda --batch 1 8 32 --max-tokens 64 --repeats 10 --prefix --skip-graph`
(7.0 minutes). Shared-prefix workload, prompts of 330 to 338 tokens, 304
tokens cached on every row. "ref" is a state with neither the prefix cache
nor the captured prefill.

| batch | rows equal | divergence                                                                         | ref admit median ms | served admit median ms |
| ----- | ---------- | ---------------------------------------------------------------------------------- | ------------------- | ---------------------- |
| 1     | 1/1        | none                                                                               | 61.05               | 49.86                  |
| 8     | 7/8        | row 1 at token 33: served 2598, ref 1602; fp16 logits both 23.34375, top-2 gap 0.0 | 479.79              | 50.11                  |
| 32    | 32/32      | none                                                                               | 1999.62             | 159.89                 |

40 of 41 rows equal. The fp32 run of the batch-8 cell is
[prefix_fp32_check_b8.json](prefix_fp32_check_b8.json).

## (b) Shared-prefix serving against vLLM

`python -m bench.compare --workload shared-prefix --concurrency 8 32 --runs 3`,
128 tokens per request, captured prefill on (`NANOSERVE_GRAPH_PREFILL=1`),
servers in the order listed.

### vLLM first

| concurrency | server                                      | output tok/s mean (min–max) | TTFT p50 ms      | TTFT p99 ms      | TPOT p50 ms      | vs reference       |
| ----------- | ------------------------------------------- | --------------------------- | ---------------- | ---------------- | ---------------- | ------------------ |
| 8           | vllm/cuda                                   | 406.1 (390.3–414.3)         | 121 (77–190)     | 155 (116–215)    | 18.9 (18.7–19.2) | reference          |
| 8           | nanoserve/paged_fused_graph_compiled        | 332.7 (323.7–342.6)         | 548 (506–580)    | 575 (563–598)    | 19.9 (19.4–20.3) | 82%                |
| 8           | nanoserve/paged_fused_graph_compiled+prefix | 387.4 (383.4–391.0)         | 138 (134–145)    | 183 (172–200)    | 19.6 (19.5–20.0) | 95% (within noise) |
| 32          | vllm/cuda                                   | 959.5 (950.2–977.5)         | 201 (189–224)    | 422 (280–671)    | 31.3 (30.6–32.1) | reference          |
| 32          | nanoserve/paged_fused_graph_compiled        | 683.2 (650.8–710.2)         | 2123 (2015–2266) | 2196 (2034–2382) | 30.5 (29.6–31.6) | 71%                |
| 32          | nanoserve/paged_fused_graph_compiled+prefix | 1039.0 (1023.6–1049.5)      | 256 (246–264)    | 324 (285–382)    | 28.9 (28.4–29.5) | 108%               |

- Noise floor: the reference against itself spreads up to 5.9% of its mean tokens/s across 3 runs (worst cell: concurrency 8).
- Machine quiet: every run started with a 1-minute load average at or below 4 (max 1.3), no other process above 50% CPU or holding 1 GB or more, swap 0.0 GB.
- Output agreement (prompts with identical text in every run), the same at concurrency 8 and 32: vllm vs nanoserve 0/32; vllm vs nanoserve+prefix 0/32; nanoserve vs nanoserve+prefix 23/32.
- Token-count check passed: 128 tokens per request on every server.

### nanoserve first

| concurrency | server                                      | output tok/s mean (min–max) | TTFT p50 ms      | TTFT p99 ms      | TPOT p50 ms      | vs reference       |
| ----------- | ------------------------------------------- | --------------------------- | ---------------- | ---------------- | ---------------- | ------------------ |
| 8           | vllm/cuda                                   | 405.7 (389.7–415.3)         | 123 (88–191)     | 150 (119–209)    | 18.9 (18.7–19.3) | reference          |
| 8           | nanoserve/paged_fused_graph_compiled+prefix | 387.6 (379.4–393.0)         | 133 (131–135)    | 195 (178–211)    | 19.6 (19.3–20.1) | 96% (within noise) |
| 8           | nanoserve/paged_fused_graph_compiled        | 333.0 (321.9–343.2)         | 551 (503–599)    | 568 (535–611)    | 19.9 (19.4–20.4) | 82%                |
| 32          | vllm/cuda                                   | 941.9 (917.4–968.3)         | 270 (218–367)    | 420 (288–658)    | 31.7 (31.3–32.3) | reference          |
| 32          | nanoserve/paged_fused_graph_compiled+prefix | 1033.6 (1014.7–1043.9)      | 265 (256–273)    | 341 (306–383)    | 28.9 (28.5–29.6) | 110%               |
| 32          | nanoserve/paged_fused_graph_compiled        | 683.7 (671.9–689.9)         | 2133 (2116–2166) | 2171 (2130–2250) | 30.3 (30.1–30.7) | 73%                |

- Noise floor: up to 6.3% (worst cell: concurrency 8). The other footer lines of this order were not read from the notebook.

## (c) First divergence on the 8 short prompts, greedy, 128 tokens

nanoserve's served engine (paged_fused_graph_compiled, each prompt alone)
against a plain transformers loop on the same GPU, and vLLM offline (plain
greedy, no penalty) against both. The prompt token ids were the same for all
three. "none" means no divergence in 128 tokens.

| prompt | nanoserve vs transformers | vLLM vs transformers | vLLM vs nanoserve |
| ------ | ------------------------- | -------------------- | ----------------- |
| 0      | none                      | 11                   | 11                |
| 1      | none                      | 101                  | 101               |
| 2      | none                      | none                 | none              |
| 3      | none                      | none                 | none              |
| 4      | none                      | none                 | none              |
| 5      | none                      | 0                    | 0                 |
| 6      | none                      | none                 | none              |
| 7      | none                      | none                 | none              |

nanoserve equals the transformers loop on 8 of 8 prompts alone and on 7 of 8
with all 8 in one batch; which prompt left in the batch, and its logit gap,
were in the data that was not retrieved. vLLM leaves the transformers loop on
3 of 8 prompts.
