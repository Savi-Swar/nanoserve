| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram | 218.6 (214.2–223.0) | 70 (50–91) | 78 (56–100) | 3.9 (3.9–4.0) | reference |
| 1 | nanoserve/spec_graph+earliest2-6 | 224.5 (223.0–226.0) | 69 (68–70) | 93 (93–94) | 3.7 (3.7–3.7) | 103% (within noise) |
| 4 | vllm/cuda+ngram | 515.3 (497.6–532.9) | 113 (91–135) | 150 (113–188) | 6.4 (6.3–6.6) | reference |
| 4 | nanoserve/spec_graph+earliest2-6 | 507.6 (505.1–510.1) | 97 (96–99) | 375 (366–384) | 6.4 (6.4–6.4) | 99% (within noise) |

Noise floor: the reference against itself spreads up to 6.9% of its mean tokens/s across 2 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.2) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 103% (within noise) of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 99% (within noise) of mean tokens/s.
Speculation, vllm/cuda+ngram concurrency 1: 12924 of 28848 drafted tokens accepted (44.8%); 78.9% of the 16384 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 12924 of 28848 drafted tokens accepted (44.8%); 78.9% of the 16384 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda+ngram vs nanoserve/spec_graph+earliest2-6 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): vllm/cuda+ngram vs nanoserve/spec_graph+earliest2-6 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
