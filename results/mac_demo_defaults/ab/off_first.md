| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | nanoserve/paged | 56.2 (56.1–56.2) | 26 (26–26) | 49 (47–52) | 17.7 (17.7–17.7) |
| 1 | nanoserve/paged+prefill_first+skip_idle | 56.3 (56.3–56.3) | 26 (26–26) | 49 (47–52) | 17.6 (17.6–17.7) |
| 4 | nanoserve/paged | 171.5 (170.5–172.7) | 94 (80–120) | 171 (123–213) | 22.6 (22.5–22.6) |
| 4 | nanoserve/paged+prefill_first+skip_idle | 173.9 (173.7–174.1) | 63 (62–65) | 100 (95–107) | 22.6 (22.5–22.7) |

CONTENTION: 2 run(s) started with a 1-minute load average above 4, with another process above 50% CPU, or with another process holding 1 GB or more (worst load 1.6 before nanoserve/paged concurrency 4 run 0). Another process was using the machine; these numbers are not a clean measurement and must not go in the README. Tripped by:
- nanoserve/paged concurrency 4 run 0: Claude Helper (Renderer) 1177 MB resident
- nanoserve/paged concurrency 4 run 1: Claude Helper (Renderer) 1204 MB resident
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged vs nanoserve/paged+prefill_first+skip_idle 8/8.
Output agreement, concurrency 4 (prompts with identical text in every run): nanoserve/paged vs nanoserve/paged+prefill_first+skip_idle 5/8.
Token-count check passed: every run generated max_tokens=128 per request on every server.
