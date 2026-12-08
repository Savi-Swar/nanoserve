| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram | 222.3 (221.0–224.4) | 57 (50–85) | 63 (55–93) | 3.9 (3.8–3.9) | reference |
| 1 | nanoserve/spec_graph+earliest2-6 | 231.0 (229.7–233.2) | 59 (58–60) | 87 (85–87) | 3.6 (3.6–3.7) | 104% |
| 4 | vllm/cuda+ngram | 533.9 (503.7–546.2) | 97 (89–136) | 126 (112–185) | 6.3 (6.1–6.5) | reference |
| 4 | nanoserve/spec_graph+earliest2-6 | 531.5 (528.2–536.6) | 86 (85–86) | 346 (331–358) | 6.2 (6.1–6.4) | 100% (within noise) |

Noise floor: the reference against itself spreads up to 8.0% of its mean tokens/s across 6 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 104% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 100% (within noise) of mean tokens/s.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 38532 of 60624 drafted tokens accepted (63.6%); 78.4% of the 49152 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 38532 of 60624 drafted tokens accepted (63.6%); 78.4% of the 49152 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 1: 38772 of 86544 drafted tokens accepted (44.8%); 78.9% of the 49152 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 38772 of 86544 drafted tokens accepted (44.8%); 78.9% of the 49152 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/spec_graph+earliest2-6 vs vllm/cuda+ngram 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): nanoserve/spec_graph+earliest2-6 vs vllm/cuda+ngram 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
