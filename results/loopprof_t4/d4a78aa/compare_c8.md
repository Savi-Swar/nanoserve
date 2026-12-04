| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph | 354.4 (353.8–354.9) | 106 (106–107) | 143 (135–150) | 21.8 (21.8–21.8) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 2.1) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
