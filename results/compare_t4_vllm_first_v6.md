| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 57.0 (47.1–66.5) | 32 (31–32) | 35 (34–35) | 17.7 (14.9–21.3) | reference |
| 1 | nanoserve/paged_fused_graph | 48.3 (48.2–48.3) | 46 (46–46) | 48 (47–49) | 20.5 (20.4–20.5) | 85% (within noise) |
| 8 | vllm/cuda | 476.1 (474.2–478.0) | 56 (54–58) | 78 (74–86) | 16.4 (16.4–16.5) | reference |
| 8 | nanoserve/paged_fused_graph | 346.4 (344.9–347.7) | 106 (104–108) | 143 (134–156) | 22.3 (22.3–22.4) | 73% |
| 32 | vllm/cuda | 1300.3 (1288.5–1312.6) | 136 (119–155) | 182 (171–195) | 23.6 (23.3–23.9) | reference |
| 32 | nanoserve/paged_fused_graph | 948.9 (945.0–951.6) | 262 (256–269) | 319 (308–327) | 31.7 (31.7–31.9) | 73% |

Noise floor: the reference against itself spreads up to 33.9% of its mean tokens/s across 5 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
