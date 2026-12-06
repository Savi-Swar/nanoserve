| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram | 218.8 (214.6–223.1) | 71 (49–92) | 76 (52–99) | 3.9 (3.9–3.9) | reference |
| 1 | nanoserve/spec_graph+earliest2-6 | 224.3 (223.4–225.3) | 69 (68–71) | 94 (93–95) | 3.7 (3.7–3.7) | 103% |
| 4 | vllm/cuda+ngram | 514.5 (498.3–530.8) | 113 (91–136) | 153 (116–189) | 6.4 (6.3–6.6) | reference |
| 4 | nanoserve/spec_graph+earliest2-6 | 507.1 (507.1–507.1) | 96 (95–96) | 375 (369–381) | 6.4 (6.4–6.4) | 99% (within noise) |

Noise floor: the reference against itself spreads up to 6.3% of its mean tokens/s across 2 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.2) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 103% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 99% (within noise) of mean tokens/s.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 1: 12924 of 28848 drafted tokens accepted (44.8%); 78.9% of the 16384 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 12924 of 28848 drafted tokens accepted (44.8%); 78.9% of the 16384 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/spec_graph+earliest2-6 vs vllm/cuda+ngram 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): nanoserve/spec_graph+earliest2-6 vs vllm/cuda+ngram 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
