| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 58.1 (48.9–65.9) | 32 (32–32) | 36 (34–44) | 17.2 (15.1–20.2) | reference |
| 1 | nanoserve/paged_fused_graph | 46.5 (44.8–47.8) | 46 (45–47) | 50 (47–63) | 21.2 (20.7–22.2) | 80% |
| 8 | vllm/cuda | 477.7 (476.0–480.5) | 60 (56–65) | 79 (75–87) | 16.4 (16.3–16.4) | reference |
| 8 | nanoserve/paged_fused_graph | 354.6 (352.2–356.9) | 129 (128–133) | 147 (138–156) | 21.7 (21.5–21.9) | 74% |
| 32 | vllm/cuda | 1302.3 (1286.9–1313.2) | 140 (122–159) | 180 (172–186) | 23.6 (23.4–23.8) | reference |
| 32 | nanoserve/paged_fused_graph | 1023.6 (1016.0–1030.1) | 304 (300–307) | 331 (327–338) | 29.1 (28.8–29.3) | 79% |

Noise floor: the reference against itself spreads up to 29.2% of its mean tokens/s across 5 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
