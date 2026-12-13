| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram+k16 | 223.4 | 97 | 106 | 3.6 | reference |
| 1 | nanoserve/spec_graph+k16+earliest2-6 | 236.0 | 67 | 90 | 3.4 | 106% |
| 1 | nanoserve/spec_graph+k12+earliest2-6 | 239.9 | 66 | 90 | 3.4 | 107% |
| 1 | nanoserve/spec_graph+k8+earliest2-6 | 221.6 | 66 | 90 | 3.8 | 99% |
| 1 | vllm/cuda+ngram+k12 | 239.0 | 91 | 101 | 3.4 | 107% |
| 1 | vllm/cuda+ngram+k8 | 214.2 | 91 | 98 | 4.0 | 96% |
| 4 | vllm/cuda+ngram+k16 | 504.5 | 159 | 209 | 6.2 | reference |
| 4 | nanoserve/spec_graph+k16+earliest2-6 | 530.2 | 96 | 354 | 5.9 | 105% |
| 4 | nanoserve/spec_graph+k12+earliest2-6 | 545.1 | 93 | 330 | 5.9 | 108% |
| 4 | nanoserve/spec_graph+k8+earliest2-6 | 514.7 | 90 | 344 | 6.6 | 102% |
| 4 | vllm/cuda+ngram+k12 | 538.8 | 148 | 201 | 5.9 | 107% |
| 4 | vllm/cuda+ngram+k8 | 504.1 | 133 | 185 | 6.5 | 100% |

Noise floor: the reference against itself spreads up to 0.0% of its mean tokens/s across 1 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.2) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (12 sampled): SM clock 585 to 1335 MHz, at most 82 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Best against best, concurrency 1: nanoserve/spec_graph+k12+earliest2-6 / vllm/cuda+ngram+k12 = 100% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph+k12+earliest2-6 / vllm/cuda+ngram+k12 = 101% of mean tokens/s.
Speculation, nanoserve/spec_graph+k16+earliest2-6 concurrency 1: 6780 of 14270 drafted tokens accepted (47.5%); 82.8% of the 8192 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+k16+earliest2-6 concurrency 4: 6780 of 14270 drafted tokens accepted (47.5%); 82.8% of the 8192 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+k12+earliest2-6 concurrency 1: 6662 of 12205 drafted tokens accepted (54.6%); 81.3% of the 8192 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+k12+earliest2-6 concurrency 4: 6662 of 12205 drafted tokens accepted (54.6%); 81.3% of the 8192 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+k8+earliest2-6 concurrency 1: 6422 of 10104 drafted tokens accepted (63.6%); 78.4% of the 8192 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+k8+earliest2-6 concurrency 4: 6422 of 10104 drafted tokens accepted (63.6%); 78.4% of the 8192 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram+k16 concurrency 1: 6930 of 22960 drafted tokens accepted (30.2%); 84.6% of the 8192 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram+k16 concurrency 4: 6930 of 22960 drafted tokens accepted (30.2%); 84.6% of the 8192 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram+k12 concurrency 1: 6745 of 18816 drafted tokens accepted (35.8%); 82.3% of the 8192 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram+k12 concurrency 4: 6745 of 18816 drafted tokens accepted (35.8%); 82.3% of the 8192 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram+k8 concurrency 1: 6462 of 14424 drafted tokens accepted (44.8%); 78.9% of the 8192 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram+k8 concurrency 4: 6462 of 14424 drafted tokens accepted (44.8%); 78.9% of the 8192 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/spec_graph+k16+earliest2-6 vs nanoserve/spec_graph+k12+earliest2-6 32/32; nanoserve/spec_graph+k16+earliest2-6 vs nanoserve/spec_graph+k8+earliest2-6 32/32; nanoserve/spec_graph+k16+earliest2-6 vs vllm/cuda+ngram+k16 32/32; nanoserve/spec_graph+k16+earliest2-6 vs vllm/cuda+ngram+k12 32/32; nanoserve/spec_graph+k16+earliest2-6 vs vllm/cuda+ngram+k8 32/32; nanoserve/spec_graph+k12+earliest2-6 vs nanoserve/spec_graph+k8+earliest2-6 32/32; nanoserve/spec_graph+k12+earliest2-6 vs vllm/cuda+ngram+k16 32/32; nanoserve/spec_graph+k12+earliest2-6 vs vllm/cuda+ngram+k12 32/32; nanoserve/spec_graph+k12+earliest2-6 vs vllm/cuda+ngram+k8 32/32; nanoserve/spec_graph+k8+earliest2-6 vs vllm/cuda+ngram+k16 32/32; nanoserve/spec_graph+k8+earliest2-6 vs vllm/cuda+ngram+k12 32/32; nanoserve/spec_graph+k8+earliest2-6 vs vllm/cuda+ngram+k8 32/32; vllm/cuda+ngram+k16 vs vllm/cuda+ngram+k12 32/32; vllm/cuda+ngram+k16 vs vllm/cuda+ngram+k8 32/32; vllm/cuda+ngram+k12 vs vllm/cuda+ngram+k8 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): nanoserve/spec_graph+k16+earliest2-6 vs nanoserve/spec_graph+k12+earliest2-6 32/32; nanoserve/spec_graph+k16+earliest2-6 vs nanoserve/spec_graph+k8+earliest2-6 32/32; nanoserve/spec_graph+k16+earliest2-6 vs vllm/cuda+ngram+k16 32/32; nanoserve/spec_graph+k16+earliest2-6 vs vllm/cuda+ngram+k12 32/32; nanoserve/spec_graph+k16+earliest2-6 vs vllm/cuda+ngram+k8 32/32; nanoserve/spec_graph+k12+earliest2-6 vs nanoserve/spec_graph+k8+earliest2-6 32/32; nanoserve/spec_graph+k12+earliest2-6 vs vllm/cuda+ngram+k16 32/32; nanoserve/spec_graph+k12+earliest2-6 vs vllm/cuda+ngram+k12 32/32; nanoserve/spec_graph+k12+earliest2-6 vs vllm/cuda+ngram+k8 32/32; nanoserve/spec_graph+k8+earliest2-6 vs vllm/cuda+ngram+k16 32/32; nanoserve/spec_graph+k8+earliest2-6 vs vllm/cuda+ngram+k12 32/32; nanoserve/spec_graph+k8+earliest2-6 vs vllm/cuda+ngram+k8 32/32; vllm/cuda+ngram+k16 vs vllm/cuda+ngram+k12 32/32; vllm/cuda+ngram+k16 vs vllm/cuda+ngram+k8 32/32; vllm/cuda+ngram+k12 vs vllm/cuda+ngram+k8 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
