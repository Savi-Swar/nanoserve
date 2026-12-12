| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | nanoserve/paged+prefill_first+skip_idle | 24.9 (22.8–27.1) | 65 (59–76) | 449 (184–709) | 39.7 (35.8–42.6) |
| 1 | nanoserve/paged | 23.8 (23.6–23.9) | 66 (62–72) | 321 (187–445) | 41.2 (41.2–41.3) |
| 4 | nanoserve/paged+prefill_first+skip_idle | 66.2 (63.8–67.8) | 349 (169–512) | 651 (258–849) | 58.1 (56.6–59.0) |
| 4 | nanoserve/paged | 64.2 (60.4–66.3) | 237 (215–259) | 448 (370–599) | 60.7 (58.1–64.9) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.8) and no other process above 50% CPU or holding 1 GB or more (swap used at most 7.8 GB).
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged+prefill_first+skip_idle vs nanoserve/paged 8/8.
Output agreement, concurrency 4 (prompts with identical text in every run): nanoserve/paged+prefill_first+skip_idle vs nanoserve/paged 6/8.
Token-count check passed: every run generated max_tokens=128 per request on every server.
