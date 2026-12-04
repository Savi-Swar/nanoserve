| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 51.0 (47.0–53.3) | 31 (31–32) | 33 (32–34) | 19.5 (18.6–21.4) | reference |
| 1 | nanoserve/paged_fused_graph | 48.2 (48.0–48.4) | 45 (45–46) | 48 (47–48) | 20.5 (20.5–20.6) | 95% (within noise) |
| 8 | vllm/cuda | 475.8 (473.4–478.9) | 58 (55–64) | 83 (76–91) | 16.5 (16.4–16.5) | reference |
| 8 | nanoserve/paged_fused_graph | 346.7 (345.3–347.9) | 104 (102–106) | 144 (133–149) | 22.4 (22.2–22.4) | 73% |
| 32 | vllm/cuda | 1302.9 (1286.3–1315.6) | 127 (113–143) | 173 (168–180) | 23.6 (23.3–23.9) | reference |
| 32 | nanoserve/paged_fused_graph | 946.5 (940.1–949.5) | 262 (258–270) | 321 (313–328) | 31.8 (31.7–32.1) | 73% |

Noise floor: the reference against itself spreads up to 12.5% of its mean tokens/s across 5 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.8) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
