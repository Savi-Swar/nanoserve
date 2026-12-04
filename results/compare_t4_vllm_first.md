| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 43.3 (38.8–48.3) | 34 (33–34) | 37 (36–38) | 23.0 (20.3–25.9) | reference |
| 1 | nanoserve/paged_fused_graph | 46.9 (46.5–47.1) | 48 (47–49) | 61 (50–74) | 21.1 (21.0–21.3) | 108% (within noise) |
| 8 | vllm/cuda | 456.3 (448.6–463.6) | 63 (59–66) | 83 (80–91) | 17.1 (16.8–17.4) | reference |
| 8 | nanoserve/paged_fused_graph | 339.3 (338.5–340.0) | 111 (109–114) | 151 (142–156) | 22.8 (22.7–22.9) | 74% |
| 32 | vllm/cuda | 1228.1 (1211.4–1250.9) | 154 (129–167) | 184 (176–203) | 25.0 (24.6–25.3) | reference |
| 32 | nanoserve/paged_fused_graph | 644.2 (641.7–647.7) | 248 (227–265) | 331 (316–340) | 47.9 (47.5–48.0) | 52% |

Noise floor: the reference against itself spreads up to 21.9% of its mean tokens/s across 5 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
