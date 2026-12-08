| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 59.1 (53.4–63.9) | 35 (35–37) | 38 (38–38) | 16.8 (15.5–18.6) | reference |
| 1 | nanoserve/paged_fused_graph_compiled | 59.1 (58.3–60.4) | 31 (30–31) | 35 (34–35) | 16.8 (16.4–17.0) | 100% (within noise) |
| 8 | vllm/cuda | 475.2 (472.1–478.5) | 67 (65–71) | 89 (82–95) | 16.4 (16.3–16.5) | reference |
| 8 | nanoserve/paged_fused_graph_compiled | 426.8 (425.1–428.9) | 93 (92–94) | 124 (123–125) | 18.1 (18.0–18.1) | 90% |
| 32 | vllm/cuda | 1302.7 (1298.8–1306.6) | 137 (131–142) | 179 (173–189) | 23.5 (23.4–23.6) | reference |
| 32 | nanoserve/paged_fused_graph_compiled | 1201.5 (1194.1–1206.7) | 226 (224–229) | 253 (252–255) | 25.0 (24.9–25.3) | 92% |

Noise floor: the reference against itself spreads up to 17.9% of its mean tokens/s across 3 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled / vllm/cuda = 100% (within noise) of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled / vllm/cuda = 90% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled / vllm/cuda = 92% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/8.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
