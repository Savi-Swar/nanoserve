| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram | 220.4 (219.6–221.2) | 67 (48–87) | 73 (52–94) | 3.9 (3.9–4.0) | reference |
| 1 | nanoserve/spec_graph+earliest2-6 | 186.5 (185.8–187.1) | 65 (65–65) | 92 (92–92) | 4.5 (4.5–4.6) | 85% |
| 4 | vllm/cuda+ngram | 519.4 (504.9–533.9) | 112 (91–132) | 147 (115–180) | 6.4 (6.3–6.5) | reference |
| 4 | nanoserve/spec_graph+earliest2-6 | 428.6 (426.1–431.1) | 99 (98–100) | 381 (368–394) | 7.7 (7.7–7.7) | 83% |

Noise floor: the reference against itself spreads up to 5.6% of its mean tokens/s across 2 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.4) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 85% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 83% of mean tokens/s.
Speculation, vllm/cuda+ngram concurrency 1: 12924 of 28848 drafted tokens accepted (44.8%); 78.9% of the 16384 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 12924 of 28848 drafted tokens accepted (44.8%); 78.9% of the 16384 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 12844 of 20208 drafted tokens accepted (63.6%); 78.4% of the 16384 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda+ngram vs nanoserve/spec_graph+earliest2-6 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): vllm/cuda+ngram vs nanoserve/spec_graph+earliest2-6 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
