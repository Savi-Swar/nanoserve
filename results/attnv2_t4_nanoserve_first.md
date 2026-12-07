| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram | 219.1 (215.6–222.6) | 68 (47–89) | 77 (56–99) | 3.9 (3.9–3.9) | reference |
| 1 | nanoserve/spec_graph+earliest2-6 | 186.4 (185.5–187.4) | 65 (65–66) | 92 (92–92) | 4.5 (4.5–4.6) | 85% |
| 4 | vllm/cuda+ngram | 519.5 (504.1–534.8) | 113 (91–134) | 148 (115–182) | 6.4 (6.2–6.5) | reference |
| 4 | nanoserve/spec_graph+earliest2-6 | 430.0 (428.5–431.5) | 98 (96–100) | 377 (363–391) | 7.7 (7.7–7.8) | 83% |

Noise floor: the reference against itself spreads up to 5.9% of its mean tokens/s across 2 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.4) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 85% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 83% of mean tokens/s.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 1: 12924 of 28848 drafted tokens accepted (44.8%); 78.9% of the 16384 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 12924 of 28848 drafted tokens accepted (44.8%); 78.9% of the 16384 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/spec_graph+earliest2-6 vs vllm/cuda+ngram 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): nanoserve/spec_graph+earliest2-6 vs vllm/cuda+ngram 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
