| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph_compiled | 384.5 (382.8–386.2) | 124 (121–125) | 144 (133–166) | 19.9 (19.9–20.0) |
| 32 | nanoserve/paged_fused_graph_compiled | 1103.0 (1096.0–1108.3) | 289 (284–296) | 320 (307–335) | 26.9 (26.7–27.0) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.7) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
