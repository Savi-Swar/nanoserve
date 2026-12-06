| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram | 220.0 (219.6–220.4) | 61 (49–86) | 66 (52–94) | 3.9 (3.9–4.0) | reference |
| 1 | nanoserve/spec_graph+earliest2-6 | 183.2 (182.3–183.6) | 59 (59–60) | 91 (90–92) | 4.8 (4.7–4.8) | 83% |
| 1 | nanoserve/spec_graph+recent3 | 157.5 (157.4–157.7) | 60 (60–61) | 91 (90–93) | 5.8 (5.8–5.9) | 72% |
| 4 | vllm/cuda+ngram | 514.4 (491.1–529.5) | 107 (91–138) | 141 (112–195) | 6.5 (6.3–6.7) | reference |
| 4 | nanoserve/spec_graph+earliest2-6 | 461.3 (458.7–465.6) | 85 (83–88) | 371 (351–394) | 7.2 (7.2–7.2) | 90% |
| 4 | nanoserve/spec_graph+recent3 | 414.1 (410.1–417.8) | 85 (82–89) | 383 (371–398) | 8.3 (8.2–8.4) | 80% |

Noise floor: the reference against itself spreads up to 7.5% of its mean tokens/s across 3 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.8) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 83% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 90% of mean tokens/s.
Speculation, vllm/cuda+ngram concurrency 1: 19386 of 43272 drafted tokens accepted (44.8%); 78.9% of the 24576 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 19386 of 43272 drafted tokens accepted (44.8%); 78.9% of the 24576 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 19266 of 30312 drafted tokens accepted (63.6%); 78.4% of the 24576 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 19266 of 30312 drafted tokens accepted (63.6%); 78.4% of the 24576 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+recent3 concurrency 1: 18006 of 27363 drafted tokens accepted (65.8%); 73.3% of the 24576 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+recent3 concurrency 4: 18006 of 27363 drafted tokens accepted (65.8%); 73.3% of the 24576 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda+ngram vs nanoserve/spec_graph+earliest2-6 32/32; vllm/cuda+ngram vs nanoserve/spec_graph+recent3 32/32; nanoserve/spec_graph+earliest2-6 vs nanoserve/spec_graph+recent3 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): vllm/cuda+ngram vs nanoserve/spec_graph+earliest2-6 32/32; vllm/cuda+ngram vs nanoserve/spec_graph+recent3 32/32; nanoserve/spec_graph+earliest2-6 vs nanoserve/spec_graph+recent3 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
