| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram+k12 | 247.3 (244.8–250.0) | 55 (47–86) | 64 (53–94) | 3.4 (3.3–3.5) | reference |
| 1 | nanoserve/spec_graph+k12+earliest2-6 | 240.2 (240.0–240.9) | 66 (65–66) | 90 (89–91) | 3.4 (3.4–3.5) | 97% |

Noise floor: the reference against itself spreads up to 2.1% of its mean tokens/s across 5 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (10 sampled): SM clock 585 to 1320 MHz, at most 81 C; a throttle reason other than idle in 10 run(s): sw_power_cap.
Best against best, concurrency 1: nanoserve/spec_graph+k12+earliest2-6 / vllm/cuda+ngram+k12 = 97% of mean tokens/s.
Speculation, vllm/cuda+ngram+k12 concurrency 1: 33725 of 94080 drafted tokens accepted (35.8%); 82.3% of the 40960 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+k12+earliest2-6 concurrency 1: 33310 of 61025 drafted tokens accepted (54.6%); 81.3% of the 40960 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda+ngram+k12 vs nanoserve/spec_graph+k12+earliest2-6 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
