| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 65.9 (65.8–66.0) | 42 (38–44) | 48 (47–49) | 14.9 (14.9–14.9) | reference |
| 1 | nanoserve/paged_fused_graph_compiled | 63.6 (63.5–63.8) | 56 (54–57) | 59 (56–61) | 15.4 (15.3–15.4) | 96% |
| 1 | vllm/cuda+genconfig | 67.1 (67.0–67.4) | 42 (39–44) | 46 (40–52) | 14.6 (14.6–14.7) | 102% |
| 8 | vllm/cuda | 497.2 (495.6–500.2) | 80 (67–89) | 98 (93–104) | 15.5 (15.4–15.5) | reference |
| 8 | nanoserve/paged_fused_graph_compiled | 440.1 (438.7–441.1) | 136 (132–142) | 144 (140–151) | 17.2 (17.2–17.2) | 89% |
| 8 | vllm/cuda+genconfig | 489.4 (486.6–493.9) | 79 (65–93) | 94 (86–105) | 15.8 (15.7–15.9) | 98% |
| 32 | vllm/cuda | 1413.5 (1410.6–1415.3) | 166 (164–168) | 192 (177–207) | 21.4 (21.4–21.4) | reference |
| 32 | nanoserve/paged_fused_graph_compiled | 1275.5 (1270.4–1278.0) | 222 (221–222) | 272 (253–300) | 23.3 (23.3–23.4) | 90% |
| 32 | vllm/cuda+genconfig | 1321.1 (1307.6–1339.2) | 160 (136–179) | 186 (179–191) | 23.0 (22.8–23.3) | 93% |

Noise floor: the reference against itself spreads up to 0.9% of its mean tokens/s across 3 runs (worst cell: concurrency 8). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled / vllm/cuda = 96% of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled / vllm/cuda = 89% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled / vllm/cuda = 90% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled vs vllm/cuda+genconfig 0/8; nanoserve/paged_fused_graph_compiled vs vllm/cuda 7/8; vllm/cuda+genconfig vs vllm/cuda 0/8.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled vs vllm/cuda+genconfig 0/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 26/32; vllm/cuda+genconfig vs vllm/cuda 0/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled vs vllm/cuda+genconfig 0/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 22/32; vllm/cuda+genconfig vs vllm/cuda 0/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
