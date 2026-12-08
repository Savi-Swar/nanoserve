| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 442.1 (432.7–446.9) | 99 (64–161) | 132 (115–165) | 17.4 (17.4–17.4) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 412.2 (411.0–413.4) | 144 (135–148) | 161 (143–172) | 18.3 (18.3–18.4) | 93% |
| 8 | nanoserve/paged_fused_graph_compiled | 363.8 (362.8–364.4) | 428 (427–430) | 496 (473–512) | 18.7 (18.6–18.7) | 82% |
| 32 | vllm/cuda | 1063.2 (1038.3–1077.0) | 162 (157–165) | 358 (248–558) | 28.3 (28.2–28.4) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1115.1 (1107.3–1120.9) | 254 (247–258) | 323 (284–376) | 26.7 (26.6–26.7) | 105% |
| 32 | nanoserve/paged_fused_graph_compiled | 790.7 (789.6–792.2) | 1662 (1657–1669) | 1685 (1679–1690) | 27.6 (27.6–27.6) | 74% |

Noise floor: the reference against itself spreads up to 3.6% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 93% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 105% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled 21/32; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 20/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 22/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled 20/32; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 16/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 19/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
