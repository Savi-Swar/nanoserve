| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram | 216.8 (211.1–220.4) | 63 (49–92) | 70 (52–103) | 4.0 (4.0–4.0) | reference |
| 1 | nanoserve/spec_graph+recent3 | 158.0 (157.4–158.7) | 59 (58–60) | 90 (90–90) | 5.8 (5.7–5.8) | 73% |
| 1 | nanoserve/spec_graph+earliest2-6 | 183.3 (182.3–183.9) | 59 (58–60) | 91 (89–92) | 4.8 (4.7–4.8) | 85% |
| 4 | vllm/cuda+ngram | 514.7 (492.9–528.0) | 107 (92–137) | 140 (113–190) | 6.4 (6.3–6.6) | reference |
| 4 | nanoserve/spec_graph+recent3 | 417.1 (413.9–419.2) | 84 (82–86) | 377 (372–385) | 8.3 (8.3–8.3) | 81% |
| 4 | nanoserve/spec_graph+earliest2-6 | 460.8 (457.5–464.5) | 87 (86–90) | 382 (368–390) | 7.2 (7.2–7.2) | 90% |

Noise floor: the reference against itself spreads up to 6.8% of its mean tokens/s across 3 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.4) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 85% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 90% of mean tokens/s.
Speculation, nanoserve/spec_graph+recent3 concurrency 1: 18006 of 27363 drafted tokens accepted (65.8%); 73.3% of the 24576 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+recent3 concurrency 4: 18006 of 27363 drafted tokens accepted (65.8%); 73.3% of the 24576 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 19266 of 30312 drafted tokens accepted (63.6%); 78.4% of the 24576 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 19266 of 30312 drafted tokens accepted (63.6%); 78.4% of the 24576 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 1: 19386 of 43272 drafted tokens accepted (44.8%); 78.9% of the 24576 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 19386 of 43272 drafted tokens accepted (44.8%); 78.9% of the 24576 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/spec_graph+recent3 vs nanoserve/spec_graph+earliest2-6 32/32; nanoserve/spec_graph+recent3 vs vllm/cuda+ngram 32/32; nanoserve/spec_graph+earliest2-6 vs vllm/cuda+ngram 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): nanoserve/spec_graph+recent3 vs nanoserve/spec_graph+earliest2-6 32/32; nanoserve/spec_graph+recent3 vs vllm/cuda+ngram 32/32; nanoserve/spec_graph+earliest2-6 vs vllm/cuda+ngram 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
