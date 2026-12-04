| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph | 350.1 (349.8–350.3) | 105 (105–105) | 143 (136–150) | 22.1 (22.1–22.2) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.8) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
