| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph_compiled | 384.5 (382.8–386.0) | 126 (124–127) | 136 (130–145) | 19.9 (19.8–20.0) |
| 32 | nanoserve/paged_fused_graph_compiled | 1101.9 (1096.7–1109.4) | 291 (285–297) | 316 (306–327) | 26.9 (26.8–27.1) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
