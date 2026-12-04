| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 63.2 (62.3–64.5) | 35 (35–36) | 41 (39–48) | 15.6 (15.3–15.8) | reference |
| 1 | nanoserve/paged | 22.8 (22.8–22.9) | 53 (53–54) | 90 (90–91) | 43.8 (43.6–43.9) | 36% |
| 1 | nanoserve/paged+prefix | 22.8 (22.6–22.9) | 56 (55–56) | 58 (56–59) | 43.8 (43.5–44.2) | 36% |
| 8 | vllm/cuda | 422.7 (408.5–427.8) | 91 (67–177) | 127 (110–181) | 18.3 (18.2–18.4) | reference |
| 8 | nanoserve/paged | 145.8 (145.5–146.6) | 496 (486–503) | 605 (583–639) | 51.3 (51.1–51.4) | 34% |
| 8 | nanoserve/paged+prefix | 147.9 (147.3–148.6) | 408 (402–417) | 462 (452–466) | 51.3 (51.0–51.6) | 35% |
| 32 | vllm/cuda | 996.9 (963.5–1011.5) | 179 (162–200) | 329 (244–591) | 30.4 (30.3–30.5) | reference |
| 32 | nanoserve/paged | 382.2 (380.0–386.2) | 2082 (2024–2127) | 2145 (2103–2166) | 67.9 (67.1–68.4) | 38% |
| 32 | nanoserve/paged+prefix | 404.8 (404.0–406.0) | 1629 (1610–1646) | 1706 (1658–1780) | 66.6 (66.4–66.9) | 41% |

Noise floor: the reference against itself spreads up to 4.8% of its mean tokens/s across 5 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.1) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
