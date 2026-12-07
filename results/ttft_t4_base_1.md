| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | nanoserve/spec_graph+earliest2-6 | 219.2 (217.7–220.8) | 73 (71–75) | 94 (94–95) | 3.8 (3.8–3.8) |
| 4 | nanoserve/spec_graph+earliest2-6 | 496.0 (485.9–502.8) | 100 (98–103) | 381 (362–408) | 6.5 (6.5–6.7) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.1) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 19266 of 30312 drafted tokens accepted (63.6%); 78.4% of the 24576 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 19266 of 30312 drafted tokens accepted (63.6%); 78.4% of the 24576 output tokens came from accepted drafts.
Token-count check passed: every run generated max_tokens=256 per request on every server.
