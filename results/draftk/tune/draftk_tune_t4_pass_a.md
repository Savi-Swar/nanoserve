| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda+ngram+k8 | 222.0 | 85 | 94 | 3.8 | reference |
| 1 | vllm/cuda+ngram+k12 | 238.1 | 92 | 101 | 3.5 | 107% |
| 1 | vllm/cuda+ngram+k16 | 224.8 | 95 | 105 | 3.6 | 101% |
| 1 | nanoserve/spec_graph+k8+earliest2-6 | 223.8 | 64 | 89 | 3.7 | 101% |
| 1 | nanoserve/spec_graph+k12+earliest2-6 | 239.9 | 66 | 89 | 3.4 | 108% |
| 1 | nanoserve/spec_graph+k16+earliest2-6 | 235.5 | 66 | 87 | 3.5 | 106% |
| 4 | vllm/cuda+ngram+k8 | 506.0 | 134 | 184 | 6.5 | reference |
| 4 | vllm/cuda+ngram+k12 | 541.6 | 144 | 187 | 5.9 | 107% |
| 4 | vllm/cuda+ngram+k16 | 507.9 | 158 | 208 | 6.2 | 100% |
| 4 | nanoserve/spec_graph+k8+earliest2-6 | 514.5 | 89 | 350 | 6.4 | 102% |
| 4 | nanoserve/spec_graph+k12+earliest2-6 | 544.2 | 94 | 333 | 5.9 | 108% |
| 4 | nanoserve/spec_graph+k16+earliest2-6 | 529.7 | 96 | 340 | 6.0 | 105% |

Noise floor: the reference against itself spreads up to 0.0% of its mean tokens/s across 1 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (12 sampled): SM clock 585 to 1455 MHz, at most 81 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Best against best, concurrency 1: nanoserve/spec_graph+k12+earliest2-6 / vllm/cuda+ngram+k12 = 101% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph+k12+earliest2-6 / vllm/cuda+ngram+k12 = 100% of mean tokens/s.
Speculation, vllm/cuda+ngram+k8 concurrency 1: 6462 of 14424 drafted tokens accepted (44.8%); 78.9% of the 8192 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram+k8 concurrency 4: 6462 of 14424 drafted tokens accepted (44.8%); 78.9% of the 8192 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram+k12 concurrency 1: 6745 of 18816 drafted tokens accepted (35.8%); 82.3% of the 8192 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram+k12 concurrency 4: 6745 of 18816 drafted tokens accepted (35.8%); 82.3% of the 8192 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram+k16 concurrency 1: 6930 of 22960 drafted tokens accepted (30.2%); 84.6% of the 8192 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram+k16 concurrency 4: 6930 of 22960 drafted tokens accepted (30.2%); 84.6% of the 8192 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+k8+earliest2-6 concurrency 1: 6422 of 10104 drafted tokens accepted (63.6%); 78.4% of the 8192 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+k8+earliest2-6 concurrency 4: 6422 of 10104 drafted tokens accepted (63.6%); 78.4% of the 8192 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+k12+earliest2-6 concurrency 1: 6662 of 12205 drafted tokens accepted (54.6%); 81.3% of the 8192 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+k12+earliest2-6 concurrency 4: 6662 of 12205 drafted tokens accepted (54.6%); 81.3% of the 8192 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+k16+earliest2-6 concurrency 1: 6780 of 14270 drafted tokens accepted (47.5%); 82.8% of the 8192 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph+k16+earliest2-6 concurrency 4: 6780 of 14270 drafted tokens accepted (47.5%); 82.8% of the 8192 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda+ngram+k8 vs vllm/cuda+ngram+k12 32/32; vllm/cuda+ngram+k8 vs vllm/cuda+ngram+k16 32/32; vllm/cuda+ngram+k8 vs nanoserve/spec_graph+k8+earliest2-6 32/32; vllm/cuda+ngram+k8 vs nanoserve/spec_graph+k12+earliest2-6 32/32; vllm/cuda+ngram+k8 vs nanoserve/spec_graph+k16+earliest2-6 32/32; vllm/cuda+ngram+k12 vs vllm/cuda+ngram+k16 32/32; vllm/cuda+ngram+k12 vs nanoserve/spec_graph+k8+earliest2-6 32/32; vllm/cuda+ngram+k12 vs nanoserve/spec_graph+k12+earliest2-6 32/32; vllm/cuda+ngram+k12 vs nanoserve/spec_graph+k16+earliest2-6 32/32; vllm/cuda+ngram+k16 vs nanoserve/spec_graph+k8+earliest2-6 32/32; vllm/cuda+ngram+k16 vs nanoserve/spec_graph+k12+earliest2-6 32/32; vllm/cuda+ngram+k16 vs nanoserve/spec_graph+k16+earliest2-6 32/32; nanoserve/spec_graph+k8+earliest2-6 vs nanoserve/spec_graph+k12+earliest2-6 32/32; nanoserve/spec_graph+k8+earliest2-6 vs nanoserve/spec_graph+k16+earliest2-6 32/32; nanoserve/spec_graph+k12+earliest2-6 vs nanoserve/spec_graph+k16+earliest2-6 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): vllm/cuda+ngram+k8 vs vllm/cuda+ngram+k12 32/32; vllm/cuda+ngram+k8 vs vllm/cuda+ngram+k16 32/32; vllm/cuda+ngram+k8 vs nanoserve/spec_graph+k8+earliest2-6 32/32; vllm/cuda+ngram+k8 vs nanoserve/spec_graph+k12+earliest2-6 32/32; vllm/cuda+ngram+k8 vs nanoserve/spec_graph+k16+earliest2-6 32/32; vllm/cuda+ngram+k12 vs vllm/cuda+ngram+k16 32/32; vllm/cuda+ngram+k12 vs nanoserve/spec_graph+k8+earliest2-6 32/32; vllm/cuda+ngram+k12 vs nanoserve/spec_graph+k12+earliest2-6 32/32; vllm/cuda+ngram+k12 vs nanoserve/spec_graph+k16+earliest2-6 32/32; vllm/cuda+ngram+k16 vs nanoserve/spec_graph+k8+earliest2-6 32/32; vllm/cuda+ngram+k16 vs nanoserve/spec_graph+k12+earliest2-6 32/32; vllm/cuda+ngram+k16 vs nanoserve/spec_graph+k16+earliest2-6 32/32; nanoserve/spec_graph+k8+earliest2-6 vs nanoserve/spec_graph+k12+earliest2-6 32/32; nanoserve/spec_graph+k8+earliest2-6 vs nanoserve/spec_graph+k16+earliest2-6 32/32; nanoserve/spec_graph+k12+earliest2-6 vs nanoserve/spec_graph+k16+earliest2-6 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
