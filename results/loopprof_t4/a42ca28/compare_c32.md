| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | nanoserve/paged_fused_graph | 1032.0 (1031.8–1032.2) | 307 (304–311) | 331 (327–335) | 28.8 (28.7–28.8) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.7) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
