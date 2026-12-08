| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 441.0 (433.7–445.0) | 115 (87–167) | 142 (126–174) | 17.3 (17.3–17.4) | reference |
| 8 | nanoserve/paged_fused_graph_compiled | 364.8 (362.8–366.2) | 429 (424–436) | 492 (478–517) | 18.6 (18.6–18.6) | 83% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 408.8 (407.9–410.0) | 163 (153–173) | 172 (162–179) | 18.4 (18.4–18.4) | 93% |
| 32 | vllm/cuda | 1061.9 (1036.9–1074.9) | 179 (171–185) | 373 (258–576) | 28.2 (28.1–28.3) | reference |
| 32 | nanoserve/paged_fused_graph_compiled | 794.8 (792.9–796.0) | 1644 (1637–1653) | 1679 (1673–1686) | 27.5 (27.4–27.6) | 75% |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1111.9 (1102.0–1117.2) | 266 (257–279) | 322 (283–388) | 26.7 (26.6–26.7) | 105% |

Noise floor: the reference against itself spreads up to 3.6% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 93% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 105% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 18/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 20/32; nanoserve/paged_fused_graph_compiled vs nanoserve/paged_fused_graph_compiled+prefix 23/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 18/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 16/32; nanoserve/paged_fused_graph_compiled vs nanoserve/paged_fused_graph_compiled+prefix 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
