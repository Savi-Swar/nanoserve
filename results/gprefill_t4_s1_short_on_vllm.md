| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 55.7 (51.9–57.6) | 35 (35–35) | 38 (37–39) | 17.8 (17.0–19.3) | reference |
| 1 | nanoserve/paged_fused_graph_compiled | 58.7 (56.6–60.2) | 31 (30–32) | 35 (34–35) | 16.9 (16.4–17.5) | 105% (within noise) |
| 8 | vllm/cuda | 473.3 (472.6–474.5) | 64 (63–65) | 80 (79–82) | 16.5 (16.5–16.6) | reference |
| 8 | nanoserve/paged_fused_graph_compiled | 427.9 (427.6–428.1) | 93 (92–93) | 124 (120–126) | 18.1 (18.0–18.1) | 90% |
| 32 | vllm/cuda | 1302.9 (1295.6–1312.3) | 133 (125–139) | 188 (182–191) | 23.5 (23.3–23.6) | reference |
| 32 | nanoserve/paged_fused_graph_compiled | 1205.5 (1196.9–1213.7) | 221 (219–226) | 248 (242–256) | 24.9 (24.7–25.1) | 93% |

Noise floor: the reference against itself spreads up to 10.1% of its mean tokens/s across 3 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled / vllm/cuda = 105% (within noise) of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled / vllm/cuda = 90% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled / vllm/cuda = 93% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/8.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
