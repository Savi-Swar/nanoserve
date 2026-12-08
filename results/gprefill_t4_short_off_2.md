| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | nanoserve/paged_fused_graph_compiled | 54.8 (53.1–56.3) | 48 (47–48) | 50 (50–50) | 17.8 (17.3–18.4) |
| 8 | nanoserve/paged_fused_graph_compiled | 425.2 (424.7–425.9) | 113 (113–113) | 133 (132–134) | 18.0 (18.0–18.0) |
| 32 | nanoserve/paged_fused_graph_compiled | 1202.6 (1199.0–1204.8) | 212 (210–214) | 253 (249–254) | 25.0 (25.0–25.1) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.1) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
