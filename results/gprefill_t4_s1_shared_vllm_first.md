| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 58.5 (56.3–60.1) | 35 (34–35) | 40 (40–40) | 16.9 (16.4–17.6) | reference |
| 1 | nanoserve/paged_fused_graph_compiled | 56.3 (55.8–56.7) | 92 (90–93) | 115 (114–115) | 17.1 (17.0–17.3) | 96% (within noise) |
| 1 | nanoserve/paged_fused_graph_compiled+prefix | 57.4 (57.0–57.7) | 53 (53–54) | 58 (56–62) | 17.1 (17.0–17.2) | 98% (within noise) |
| 8 | vllm/cuda | 414.0 (406.1–418.1) | 107 (71–180) | 139 (111–186) | 18.6 (18.6–18.6) | reference |
| 8 | nanoserve/paged_fused_graph_compiled | 313.3 (310.7–315.3) | 750 (744–753) | 862 (810–953) | 19.6 (19.6–19.6) | 76% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 355.4 (354.9–356.1) | 430 (423–435) | 447 (440–457) | 19.3 (19.3–19.3) | 86% |
| 32 | vllm/cuda | 970.8 (950.0–984.5) | 190 (183–196) | 383 (253–612) | 31.1 (31.0–31.2) | reference |
| 32 | nanoserve/paged_fused_graph_compiled | 720.3 (718.0–723.1) | 1909 (1899–1927) | 1935 (1911–1959) | 29.7 (29.6–29.8) | 74% |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 775.4 (770.8–779.6) | 1659 (1643–1674) | 1683 (1676–1687) | 28.5 (28.3–28.7) | 80% |

Noise floor: the reference against itself spreads up to 6.5% of its mean tokens/s across 3 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 98% (within noise) of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 86% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 80% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/8; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 0/8; nanoserve/paged_fused_graph_compiled vs nanoserve/paged_fused_graph_compiled+prefix 7/8.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 0/32; nanoserve/paged_fused_graph_compiled vs nanoserve/paged_fused_graph_compiled+prefix 21/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 0/32; nanoserve/paged_fused_graph_compiled vs nanoserve/paged_fused_graph_compiled+prefix 24/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
