| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram+k12 | 245.2 (238.1–247.3) | 57 (48–92) | 67 (53–103) | 3.5 (3.5–3.5) | reference |
| 1 | nanoserve/spec_graph+k12+earliest2-6 | 240.3 (239.3–241.2) | 66 (65–66) | 88 (87–90) | 3.4 (3.4–3.4) | 98% (within noise) |

Noise floor: the reference against itself spreads up to 3.7% of its mean tokens/s across 5 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.3) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (10 sampled): SM clock 585 to 1245 MHz, at most 81 C; a throttle reason other than idle in 10 run(s): sw_power_cap.
Best against best, concurrency 1: nanoserve/spec_graph+k12+earliest2-6 / vllm/cuda+ngram+k12 = 98% (within noise) of mean tokens/s.
Speculation, nanoserve/spec_graph+k12+earliest2-6 concurrency 1: 33310 of 61025 drafted tokens accepted (54.6%); 81.3% of the 40960 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram+k12 concurrency 1: 33725 of 94080 drafted tokens accepted (35.8%); 82.3% of the 40960 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/spec_graph+k12+earliest2-6 vs vllm/cuda+ngram+k12 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
