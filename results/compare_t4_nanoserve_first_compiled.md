| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 52.5 (49.6–54.7) | 36 (35–36) | 38 (37–39) | 18.8 (17.9–20.0) | reference |
| 1 | nanoserve/paged_fused_graph_compiled | 50.0 (46.2–52.6) | 50 (49–50) | 56 (51–74) | 19.8 (18.6–21.8) | 95% (within noise) |
| 8 | vllm/cuda | 475.9 (473.0–477.8) | 66 (62–71) | 84 (79–93) | 16.4 (16.3–16.5) | reference |
| 8 | nanoserve/paged_fused_graph_compiled | 383.8 (382.2–385.0) | 134 (133–137) | 153 (150–157) | 19.9 (19.8–20.0) | 81% |
| 32 | vllm/cuda | 1305.3 (1292.4–1312.0) | 138 (128–147) | 185 (178–191) | 23.4 (23.3–23.7) | reference |
| 32 | nanoserve/paged_fused_graph_compiled | 1104.2 (1100.0–1107.6) | 306 (301–314) | 337 (328–344) | 26.7 (26.6–26.8) | 85% |

Noise floor: the reference against itself spreads up to 9.8% of its mean tokens/s across 5 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
