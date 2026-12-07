| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 1 | nanoserve/spec_graph+earliest2-6 | 219.2 (217.2–221.2) | 73 (71–74) | 96 (95–96) | 3.8 (3.8–3.8) |
| 4 | nanoserve/spec_graph+earliest2-6 | 494.8 (491.0–496.9) | 100 (98–102) | 399 (394–401) | 6.6 (6.5–6.6) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 19266 of 30312 drafted tokens accepted (63.6%); 78.4% of the 24576 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 19266 of 30312 drafted tokens accepted (63.6%); 78.4% of the 24576 output tokens came from accepted drafts.
Token-count check passed: every run generated max_tokens=256 per request on every server.
