| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 37.7 (34.6–44.3) | 32 (31–33) | 38 (35–46) | 25.5 (22.5–27.4) | reference |
| 1 | nanoserve/paged_fused_graph | 45.9 (45.0–47.0) | 45 (45–46) | 47 (46–48) | 21.6 (20.9–22.1) | 122% |
| 8 | vllm/cuda | 441.4 (434.8–449.8) | 60 (57–65) | 82 (76–90) | 17.8 (17.4–18.0) | reference |
| 8 | nanoserve/paged_fused_graph | 354.6 (353.6–355.7) | 126 (123–129) | 145 (135–151) | 21.7 (21.6–21.8) | 80% |
| 32 | vllm/cuda | 1239.3 (1219.6–1255.4) | 145 (132–168) | 181 (177–183) | 24.8 (24.6–25.3) | reference |
| 32 | nanoserve/paged_fused_graph | 1023.6 (1014.6–1028.2) | 305 (297–314) | 331 (322–344) | 29.0 (28.8–29.3) | 83% |

Noise floor: the reference against itself spreads up to 25.7% of its mean tokens/s across 5 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.1) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Token-count check passed: every run generated max_tokens=128 per request on every server.
