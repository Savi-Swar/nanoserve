| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 42.4 (37.9–46.8) | 34 (33–35) | 37 (35–44) | 23.5 (21.0–26.5) | reference |
| 1 | nanoserve/paged_fused_graph | 46.6 (45.5–47.2) | 47 (47–48) | 52 (49–60) | 21.2 (20.9–21.8) | 110% (within noise) |
| 8 | vllm/cuda | 456.0 (447.8–463.8) | 60 (59–64) | 82 (78–90) | 17.1 (16.8–17.4) | reference |
| 8 | nanoserve/paged_fused_graph | 339.4 (338.4–340.8) | 110 (108–113) | 152 (140–160) | 22.8 (22.7–22.9) | 74% |
| 32 | vllm/cuda | 1222.7 (1205.8–1236.3) | 152 (139–167) | 181 (172–190) | 25.1 (24.7–25.5) | reference |
| 32 | nanoserve/paged_fused_graph | 644.1 (640.2–647.3) | 248 (232–258) | 331 (321–340) | 48.0 (47.8–48.4) | 53% |

Noise floor: the reference against itself spreads up to 20.9% of its mean tokens/s across 5 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.1) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
