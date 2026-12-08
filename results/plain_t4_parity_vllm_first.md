| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram | 228.3 (226.2–230.7) | 59 (53–84) | 65 (58–91) | 3.8 (3.7–3.8) | reference |
| 1 | nanoserve/spec_graph+earliest2-6 | 226.0 (223.1–228.6) | 61 (59–63) | 89 (87–92) | 3.7 (3.7–3.8) | 99% (within noise) |
| 4 | vllm/cuda+ngram | 559.3 (530.9–567.6) | 92 (85–125) | 126 (116–169) | 6.0 (5.9–6.2) | reference |
| 4 | nanoserve/spec_graph+earliest2-6 | 526.4 (516.7–535.0) | 87 (85–92) | 351 (335–364) | 6.2 (6.2–6.3) | 94% (within noise) |

Noise floor: the reference against itself spreads up to 6.6% of its mean tokens/s across 6 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 0.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 99% (within noise) of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph+earliest2-6 / vllm/cuda+ngram = 94% (within noise) of mean tokens/s.
Speculation, vllm/cuda+ngram concurrency 1: 38772 of 86544 drafted tokens accepted (44.8%); 78.9% of the 49152 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 38772 of 86544 drafted tokens accepted (44.8%); 78.9% of the 49152 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 1: 38532 of 60624 drafted tokens accepted (63.6%); 78.4% of the 49152 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+earliest2-6 concurrency 4: 38532 of 60624 drafted tokens accepted (63.6%); 78.4% of the 49152 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda+ngram vs nanoserve/spec_graph+earliest2-6 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): vllm/cuda+ngram vs nanoserve/spec_graph+earliest2-6 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
