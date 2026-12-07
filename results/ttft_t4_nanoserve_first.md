| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram | 215.2 (210.6–217.7) | 63 (49–92) | 71 (54–104) | 4.0 (4.0–4.0) | reference |
| 1 | nanoserve/spec_graph+earliest2-6 | 220.5 (218.8–222.2) | 67 (66–68) | 87 (86–88) | 3.8 (3.7–3.8) | 102% |
| 1 | vllm/cuda+ngram-nopc | 207.9 (206.6–209.4) | 96 (95–97) | 127 (126–129) | 4.0 (4.0–4.1) | 97% |
| 4 | vllm/cuda+ngram | 509.5 (488.0–526.5) | 108 (92–138) | 140 (115–190) | 6.5 (6.4–6.7) | reference |
| 4 | nanoserve/spec_graph+earliest2-6 | 502.6 (498.5–506.7) | 95 (93–97) | 362 (353–369) | 6.5 (6.5–6.5) | 99% (within noise) |
| 4 | vllm/cuda+ngram-nopc | 473.9 (466.8–481.5) | 142 (139–144) | 375 (368–386) | 6.9 (6.8–6.9) | 93% |

Noise floor: the reference against itself spreads up to 7.5% of its mean tokens/s across 3 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.1) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 102% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 99% (within noise) of mean tokens/s.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 19266 of 30312 drafted tokens accepted (63.6%); 78.4% of the 24576 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 19266 of 30312 drafted tokens accepted (63.6%); 78.4% of the 24576 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram-nopc concurrency 1: 19386 of 43272 drafted tokens accepted (44.8%); 78.9% of the 24576 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram-nopc concurrency 4: 19386 of 43272 drafted tokens accepted (44.8%); 78.9% of the 24576 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 1: 19386 of 43272 drafted tokens accepted (44.8%); 78.9% of the 24576 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 19386 of 43272 drafted tokens accepted (44.8%); 78.9% of the 24576 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/spec_graph+earliest2-6 vs vllm/cuda+ngram-nopc 32/32; nanoserve/spec_graph+earliest2-6 vs vllm/cuda+ngram 32/32; vllm/cuda+ngram-nopc vs vllm/cuda+ngram 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): nanoserve/spec_graph+earliest2-6 vs vllm/cuda+ngram-nopc 32/32; nanoserve/spec_graph+earliest2-6 vs vllm/cuda+ngram 32/32; vllm/cuda+ngram-nopc vs vllm/cuda+ngram 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
