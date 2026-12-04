| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph | 363.3 (362.4–364.5) | 126 (124–129) | 145 (135–151) | 21.2 (21.1–21.2) |
| 32 | nanoserve/paged_fused_graph | 1052.3 (1050.6–1054.8) | 292 (288–297) | 326 (311–335) | 28.2 (28.2–28.3) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
