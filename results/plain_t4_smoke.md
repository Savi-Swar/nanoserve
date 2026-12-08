| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 67.6 | 45 | 49 | 14.5 | reference |
| 1 | nanoserve/paged_fused_graph_compiled | 64.0 | 61 | 64 | 15.2 | 95% |

Noise floor: the reference against itself spreads up to 0.0% of its mean tokens/s across 1 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled / vllm/cuda = 95% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 7/8.
Token-count check passed: every run generated max_tokens=128 per request on every server.
