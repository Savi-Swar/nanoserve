| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 51.1 (50.1–52.8) | 34 (33–34) | 37 (37–38) | 19.4 (18.7–19.9) | reference |
| 1 | nanoserve/paged_fused_graph_compiled | 55.3 (52.9–56.7) | 30 (30–31) | 34 (34–34) | 17.9 (17.4–18.6) | 108% |
| 8 | vllm/cuda | 474.0 (472.0–475.5) | 63 (59–67) | 82 (79–84) | 16.5 (16.4–16.5) | reference |
| 8 | nanoserve/paged_fused_graph_compiled | 429.5 (428.7–430.2) | 86 (85–86) | 117 (115–119) | 18.0 (18.0–18.1) | 91% |
| 32 | vllm/cuda | 1299.9 (1296.0–1304.8) | 140 (133–143) | 185 (174–193) | 23.5 (23.5–23.6) | reference |
| 32 | nanoserve/paged_fused_graph_compiled | 1218.8 (1211.0–1225.0) | 188 (184–192) | 223 (212–236) | 24.9 (24.8–25.1) | 94% |

Noise floor: the reference against itself spreads up to 5.3% of its mean tokens/s across 3 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled / vllm/cuda = 108% of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled / vllm/cuda = 91% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled / vllm/cuda = 94% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/8.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
