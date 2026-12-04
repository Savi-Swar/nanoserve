| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph | 363.2 (361.7–364.5) | 124 (121–128) | 141 (132–146) | 21.2 (21.1–21.2) |
| 32 | nanoserve/paged_fused_graph | 1053.5 (1050.4–1057.7) | 288 (283–293) | 331 (326–334) | 28.2 (28.1–28.3) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
