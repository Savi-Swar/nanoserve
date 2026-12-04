| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | nanoserve/paged_fused_graph | 971.1 (969.6–972.5) | 261 (261–262) | 324 (323–325) | 30.9 (30.9–31.0) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.7) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
