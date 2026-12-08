| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | nanoserve/paged_fused_graph_compiled | 58.3 (56.3–59.6) | 49 (48–51) | 53 (51–56) | 16.9 (16.4–17.4) |
| 8 | nanoserve/paged_fused_graph_compiled | 423.1 (421.5–424.1) | 118 (117–120) | 136 (131–143) | 18.1 (18.1–18.1) |
| 32 | nanoserve/paged_fused_graph_compiled | 1200.5 (1196.2–1205.9) | 212 (207–217) | 233 (231–238) | 25.2 (25.1–25.2) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.2) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
