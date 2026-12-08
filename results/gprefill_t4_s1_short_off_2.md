| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | nanoserve/paged_fused_graph_compiled | 58.1 (55.0–60.0) | 48 (48–48) | 51 (50–51) | 17.0 (16.4–18.0) |
| 8 | nanoserve/paged_fused_graph_compiled | 424.0 (422.3–425.9) | 118 (116–120) | 130 (123–136) | 18.1 (18.0–18.1) |
| 32 | nanoserve/paged_fused_graph_compiled | 1196.7 (1191.9–1202.3) | 215 (210–220) | 243 (230–254) | 25.1 (25.1–25.2) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
