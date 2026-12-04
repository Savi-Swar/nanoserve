| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 60.2 (50.1–66.4) | 36 (35–37) | 40 (37–49) | 16.6 (14.9–19.9) | reference |
| 1 | nanoserve/paged_fused_graph_compiled | 50.1 (46.8–52.5) | 50 (49–50) | 52 (52–53) | 19.6 (18.6–21.1) | 83% (within noise) |
| 8 | vllm/cuda | 476.5 (474.7–479.2) | 64 (61–68) | 84 (81–93) | 16.4 (16.3–16.4) | reference |
| 8 | nanoserve/paged_fused_graph_compiled | 383.3 (381.0–385.3) | 134 (132–136) | 158 (146–173) | 19.9 (19.8–20.0) | 80% |
| 32 | vllm/cuda | 1304.1 (1295.0–1311.4) | 139 (128–150) | 184 (175–195) | 23.4 (23.4–23.5) | reference |
| 32 | nanoserve/paged_fused_graph_compiled | 1104.3 (1099.4–1108.9) | 304 (297–308) | 334 (316–350) | 26.7 (26.6–26.8) | 85% |

Noise floor: the reference against itself spreads up to 27.1% of its mean tokens/s across 5 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.6) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
