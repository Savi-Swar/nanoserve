| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused | 146.2 (145.4–146.7) | 148 (136–153) | 232 (208–255) | 53.9 (53.6–54.1) |
| 8 | nanoserve/paged_fused+tp2 | 109.7 (109.1–110.4) | 166 (160–176) | 242 (232–249) | 72.1 (71.6–72.5) |
| 32 | nanoserve/paged_fused | 515.0 (511.1–517.9) | 467 (447–482) | 537 (516–553) | 58.9 (58.6–59.1) |
| 32 | nanoserve/paged_fused+tp2 | 409.8 (407.3–411.3) | 330 (302–345) | 415 (392–438) | 76.1 (75.5–76.3) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
