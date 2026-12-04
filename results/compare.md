| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | llama.cpp/metal | 31.4 (30.8–32.1) | 46 (46–46) | 57 (53–62) | 31.7 (31.1–32.4) | reference |
| 1 | nanoserve/paged | 23.9 (23.7–24.0) | 99 (97–100) | 140 (105–260) | 41.3 (41.1–41.6) | 76% |
| 8 | llama.cpp/metal | 203.0 (199.0–206.7) | 271 (249–293) | 368 (297–459) | 37.3 (36.9–38.0) | reference |
| 8 | nanoserve/paged | 147.1 (140.7–149.5) | 282 (262–295) | 677 (341–1370) | 51.8 (51.1–53.1) | 72% |
| 32 | llama.cpp/metal | 552.6 (522.1–562.4) | 92 (71–170) | 254 (77–947) | 57.1 (56.7–57.8) | reference |
| 32 | nanoserve/paged | 311.8 (308.8–313.2) | 771 (717–836) | 1053 (881–1163) | 97.0 (95.8–99.0) | 56% |

Noise floor: the reference against itself spreads up to 7.3% of its mean tokens/s across 5 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.6) and no other process above 50% CPU or holding 1 GB or more (swap used at most 4.3 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
