| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused | 146.7 (146.4–147.1) | 153 (149–158) | 228 (209–245) | 53.7 (53.6–53.9) |
| 8 | nanoserve/paged_fused+tp2 | 109.1 (108.7–109.4) | 165 (157–173) | 245 (239–252) | 72.6 (72.3–72.7) |
| 32 | nanoserve/paged_fused | 510.9 (508.4–513.1) | 475 (461–483) | 538 (510–557) | 59.2 (59.0–59.4) |
| 32 | nanoserve/paged_fused+tp2 | 401.4 (399.5–403.0) | 335 (327–346) | 439 (419–456) | 77.6 (77.1–78.0) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.2) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
