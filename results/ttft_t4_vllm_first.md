| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram | 216.9 (215.8–218.8) | 62 (49–88) | 68 (52–99) | 4.0 (3.9–4.0) | reference |
| 1 | vllm/cuda+ngram-nopc | 208.2 (207.7–208.7) | 96 (96–97) | 129 (128–131) | 4.0 (4.0–4.0) | 96% |
| 1 | nanoserve/spec_graph+earliest2-6 | 220.5 (219.0–222.1) | 66 (65–67) | 87 (87–88) | 3.8 (3.8–3.8) | 102% |
| 4 | vllm/cuda+ngram | 509.8 (489.3–526.0) | 108 (92–137) | 139 (114–190) | 6.5 (6.4–6.7) | reference |
| 4 | vllm/cuda+ngram-nopc | 472.2 (464.9–477.5) | 142 (140–145) | 382 (368–390) | 6.9 (6.8–6.9) | 93% |
| 4 | nanoserve/spec_graph+earliest2-6 | 503.9 (493.7–511.3) | 94 (93–98) | 363 (351–382) | 6.5 (6.4–6.6) | 99% (within noise) |

Noise floor: the reference against itself spreads up to 7.2% of its mean tokens/s across 3 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.3) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 102% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 99% (within noise) of mean tokens/s.
Speculation, vllm/cuda+ngram concurrency 1: 19386 of 43272 drafted tokens accepted (44.8%); 78.9% of the 24576 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 19386 of 43272 drafted tokens accepted (44.8%); 78.9% of the 24576 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram-nopc concurrency 1: 19386 of 43272 drafted tokens accepted (44.8%); 78.9% of the 24576 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram-nopc concurrency 4: 19386 of 43272 drafted tokens accepted (44.8%); 78.9% of the 24576 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 19266 of 30312 drafted tokens accepted (63.6%); 78.4% of the 24576 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 19266 of 30312 drafted tokens accepted (63.6%); 78.4% of the 24576 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda+ngram vs vllm/cuda+ngram-nopc 32/32; vllm/cuda+ngram vs nanoserve/spec_graph+earliest2-6 32/32; vllm/cuda+ngram-nopc vs nanoserve/spec_graph+earliest2-6 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): vllm/cuda+ngram vs vllm/cuda+ngram-nopc 32/32; vllm/cuda+ngram vs nanoserve/spec_graph+earliest2-6 32/32; vllm/cuda+ngram-nopc vs nanoserve/spec_graph+earliest2-6 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
