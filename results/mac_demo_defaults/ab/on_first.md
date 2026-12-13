| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | nanoserve/paged+prefill_first+skip_idle | 56.2 (56.0–56.4) | 26 (26–26) | 52 (47–57) | 17.7 (17.7–17.8) |
| 1 | nanoserve/paged | 56.4 (56.2–56.6) | 26 (26–26) | 52 (48–56) | 17.7 (17.6–17.7) |
| 4 | nanoserve/paged+prefill_first+skip_idle | 173.0 (171.3–174.0) | 64 (61–66) | 99 (93–109) | 22.7 (22.5–23.0) |
| 4 | nanoserve/paged | 173.2 (172.5–173.5) | 80 (77–84) | 117 (108–124) | 22.6 (22.5–22.7) |

CONTENTION: 1 run(s) started with a 1-minute load average above 4, with another process above 50% CPU, or with another process holding 1 GB or more (worst load 1.6 before nanoserve/paged concurrency 1 run 0). Another process was using the machine; these numbers are not a clean measurement and must not go in the README. Tripped by:
- nanoserve/paged concurrency 1 run 0: Python 85.5% CPU
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged+prefill_first+skip_idle vs nanoserve/paged 8/8.
Output agreement, concurrency 4 (prompts with identical text in every run): nanoserve/paged+prefill_first+skip_idle vs nanoserve/paged 6/8.
Token-count check passed: every run generated max_tokens=128 per request on every server.
