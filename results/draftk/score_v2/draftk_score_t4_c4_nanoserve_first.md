| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 4 | vllm/cuda+ngram+k12 | 591.0 (558.0–602.5) | 105 (97–136) | 131 (118–176) | 5.6 (5.5–5.8) | reference |
| 4 | nanoserve/spec_graph+k12+earliest2-6 | 557.1 (553.1–562.3) | 88 (87–90) | 341 (328–359) | 5.8 (5.8–5.8) | 94% (within noise) |

Noise floor: the reference against itself spreads up to 7.5% of its mean tokens/s across 5 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (10 sampled): SM clock 585 to 1365 MHz, at most 77 C; a throttle reason other than idle in 10 run(s): sw_power_cap.
Best against best, concurrency 4: nanoserve/spec_graph+k12+earliest2-6 / vllm/cuda+ngram+k12 = 94% (within noise) of mean tokens/s.
Speculation, nanoserve/spec_graph+k12+earliest2-6 concurrency 4: 33310 of 61025 drafted tokens accepted (54.6%); 81.3% of the 40960 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram+k12 concurrency 4: 33725 of 94080 drafted tokens accepted (35.8%); 82.3% of the 40960 output tokens came from accepted drafts.
Output agreement, concurrency 4 (prompts with identical text in every run): nanoserve/spec_graph+k12+earliest2-6 vs vllm/cuda+ngram+k12 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
