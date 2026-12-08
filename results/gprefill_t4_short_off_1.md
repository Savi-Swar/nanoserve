| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | nanoserve/paged_fused_graph_compiled | 55.0 (53.2–56.0) | 47 (47–47) | 51 (49–53) | 17.9 (17.5–18.4) |
| 8 | nanoserve/paged_fused_graph_compiled | 425.1 (423.2–426.3) | 115 (114–116) | 141 (133–152) | 18.0 (17.9–18.0) |
| 32 | nanoserve/paged_fused_graph_compiled | 1205.8 (1196.8–1211.5) | 215 (212–220) | 248 (234–257) | 25.0 (24.9–25.1) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
