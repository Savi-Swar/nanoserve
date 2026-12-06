| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | nanoserve/spec_graph+earliest2-6 | 224.9 (223.4–226.3) | 69 (68–70) | 93 (93–93) | 3.7 (3.7–3.7) |
| 4 | nanoserve/spec_graph+earliest2-6 | 508.7 (504.0–513.3) | 96 (95–98) | 374 (368–381) | 6.5 (6.3–6.7) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Token-count check passed: every run generated max_tokens=256 per request on every server.
