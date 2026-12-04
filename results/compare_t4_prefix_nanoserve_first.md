| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 62.3 (60.2–63.1) | 35 (34–35) | 40 (39–41) | 15.8 (15.7–16.3) | reference |
| 1 | nanoserve/paged+prefix | 23.3 (23.1–23.5) | 54 (53–55) | 58 (55–64) | 42.9 (42.4–43.2) | 37% |
| 1 | nanoserve/paged | 22.9 (22.8–23.0) | 54 (53–55) | 90 (90–90) | 43.5 (43.4–43.7) | 37% |
| 8 | vllm/cuda | 422.5 (409.0–428.1) | 92 (68–179) | 129 (114–186) | 18.3 (18.2–18.4) | reference |
| 8 | nanoserve/paged+prefix | 149.9 (149.1–150.4) | 403 (398–410) | 467 (459–492) | 50.6 (50.3–50.9) | 35% |
| 8 | nanoserve/paged | 148.0 (147.0–148.9) | 496 (488–508) | 595 (573–620) | 50.5 (50.1–50.7) | 35% |
| 32 | vllm/cuda | 995.0 (953.7–1012.5) | 166 (152–190) | 336 (245–623) | 30.5 (30.3–30.7) | reference |
| 32 | nanoserve/paged+prefix | 398.8 (397.1–400.9) | 1673 (1658–1683) | 1743 (1708–1779) | 67.6 (67.3–68.0) | 40% |
| 32 | nanoserve/paged | 385.4 (383.3–387.9) | 2080 (2036–2131) | 2139 (2093–2172) | 67.4 (67.2–67.9) | 39% |

Noise floor: the reference against itself spreads up to 5.9% of its mean tokens/s across 5 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.1) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
