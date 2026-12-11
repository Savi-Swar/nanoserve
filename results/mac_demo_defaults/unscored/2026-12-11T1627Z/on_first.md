| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | nanoserve/paged+prefill_first+skip_idle | 25.0 (23.5–26.2) | 62 (59–64) | 546 (279–712) | 39.2 (37.6–41.7) |
| 1 | nanoserve/paged | 23.6 (23.4–23.8) | 62 (61–64) | 390 (205–719) | 41.9 (41.8–42.0) |
| 4 | nanoserve/paged+prefill_first+skip_idle | 69.2 (66.0–73.3) | 445 (378–551) | 771 (680–911) | 54.8 (50.3–57.9) |
| 4 | nanoserve/paged | 65.7 (63.7–67.3) | 303 (213–467) | 684 (362–1112) | 58.2 (57.2–59.0) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.3) and no other process above 50% CPU or holding 1 GB or more (swap used at most 4.2 GB).
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged+prefill_first+skip_idle vs nanoserve/paged 8/8.
Output agreement, concurrency 4 (prompts with identical text in every run): nanoserve/paged+prefill_first+skip_idle vs nanoserve/paged 6/8.
Token-count check passed: every run generated max_tokens=128 per request on every server.
