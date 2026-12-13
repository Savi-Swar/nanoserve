| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 4 | vllm/cuda+ngram+k12 | 568.0 (535.9–578.7) | 111 (101–149) | 137 (116–204) | 5.8 (5.8–6.0) | reference |
| 4 | nanoserve/spec_graph+k12+earliest2-6 | 534.7 (530.6–538.2) | 95 (94–96) | 345 (327–366) | 6.0 (6.0–6.0) | 94% (within noise) |

Noise floor: the reference against itself spreads up to 7.5% of its mean tokens/s across 5 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.5) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (10 sampled): SM clock 585 to 1290 MHz, at most 80 C; a throttle reason other than idle in 10 run(s): sw_power_cap.
Best against best, concurrency 4: nanoserve/spec_graph+k12+earliest2-6 / vllm/cuda+ngram+k12 = 94% (within noise) of mean tokens/s.
Speculation, vllm/cuda+ngram+k12 concurrency 4: 33725 of 94080 drafted tokens accepted (35.8%); 82.3% of the 40960 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+k12+earliest2-6 concurrency 4: 33310 of 61025 drafted tokens accepted (54.6%); 81.3% of the 40960 output tokens came from accepted drafts.
Output agreement, concurrency 4 (prompts with identical text in every run): vllm/cuda+ngram+k12 vs nanoserve/spec_graph+k12+earliest2-6 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
