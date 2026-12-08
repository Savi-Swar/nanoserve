| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 51.5 (47.3–54.1) | 38 (37–38) | 42 (41–43) | 19.3 (18.3–21.2) | reference |
| 1 | nanoserve/paged_fused_graph_compiled | 55.3 (53.0–56.7) | 30 (30–31) | 34 (34–35) | 17.9 (17.4–18.6) | 107% (within noise) |
| 8 | vllm/cuda | 474.0 (473.2–474.9) | 68 (64–76) | 86 (80–96) | 16.4 (16.4–16.5) | reference |
| 8 | nanoserve/paged_fused_graph_compiled | 429.6 (427.8–431.0) | 85 (85–86) | 116 (113–118) | 18.0 (18.0–18.1) | 91% |
| 32 | vllm/cuda | 1304.8 (1297.2–1310.6) | 137 (132–141) | 188 (173–199) | 23.4 (23.3–23.5) | reference |
| 32 | nanoserve/paged_fused_graph_compiled | 1221.8 (1217.0–1224.9) | 182 (181–182) | 221 (219–225) | 24.9 (24.7–25.0) | 94% |

Noise floor: the reference against itself spreads up to 13.3% of its mean tokens/s across 3 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled / vllm/cuda = 107% (within noise) of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled / vllm/cuda = 91% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled / vllm/cuda = 94% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/8.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
