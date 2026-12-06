| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | nanoserve/spec_graph+earliest2-6 | 184.8 (184.3–185.3) | 61 (61–62) | 93 (93–93) | 4.7 (4.7–4.7) |
| 4 | nanoserve/spec_graph+earliest2-6 | 465.6 (464.8–466.5) | 84 (82–86) | 371 (358–383) | 7.2 (7.2–7.3) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Token-count check passed: every run generated max_tokens=256 per request on every server.
