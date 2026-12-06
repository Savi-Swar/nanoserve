| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | nanoserve/spec_graph+earliest2-6 | 224.9 (223.9–226.0) | 68 (67–69) | 93 (92–93) | 3.7 (3.7–3.7) |
| 4 | nanoserve/spec_graph+earliest2-6 | 509.0 (504.5–513.5) | 96 (94–97) | 353 (349–356) | 6.5 (6.3–6.7) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Token-count check passed: every run generated max_tokens=256 per request on every server.
