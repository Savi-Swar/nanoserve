| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 44.8 (44.7–45.0) | 51 (39–95) | 62 (47–116) | 22.2 (22.0–22.3) | reference |
| 1 | vllm/cuda+ngram | 214.9 (207.0–217.6) | 58 (48–96) | 64 (53–104) | 4.0 (4.0–4.1) | 480% |
| 1 | nanoserve/paged_fused_graph_compiled | 46.7 (46.6–47.0) | 60 (60–62) | 146 (90–364) | 21.2 (21.2–21.2) | 104% |
| 1 | nanoserve/spec_cont | 76.8 (76.5–77.0) | 56 (55–56) | 87 (85–89) | 12.1 (12.0–12.1) | 172% |
| 4 | vllm/cuda | 222.9 (216.9–224.4) | 109 (67–275) | 148 (105–303) | 17.6 (17.6–17.6) | reference |
| 4 | vllm/cuda+ngram | 510.9 (475.2–522.1) | 103 (93–143) | 132 (112–203) | 6.5 (6.4–6.8) | 229% |
| 4 | nanoserve/paged_fused_graph_compiled | 195.1 (194.8–195.7) | 337 (329–344) | 367 (360–373) | 19.3 (19.3–19.4) | 88% |
| 4 | nanoserve/spec_cont | 232.0 (231.5–232.4) | 77 (75–79) | 383 (352–406) | 15.4 (15.3–15.5) | 104% |

Noise floor: the reference against itself spreads up to 3.4% of its mean tokens/s across 5 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.7) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_cont / vllm/cuda+ngram = 36% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_cont / vllm/cuda+ngram = 45% of mean tokens/s.
Speculation, vllm/cuda+ngram concurrency 1: 32310 of 72120 drafted tokens accepted (44.8%); 78.9% of the 40960 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 32310 of 72120 drafted tokens accepted (44.8%); 78.9% of the 40960 output tokens came from accepted drafts.
Speculation, nanoserve/spec_cont concurrency 1: 30470 of 46480 drafted tokens accepted (65.6%); 74.4% of the 40960 output tokens came from accepted drafts.
Speculation, nanoserve/spec_cont concurrency 4: 30470 of 46480 drafted tokens accepted (65.6%); 74.4% of the 40960 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda vs vllm/cuda+ngram 32/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled 32/32; vllm/cuda vs nanoserve/spec_cont 32/32; vllm/cuda+ngram vs nanoserve/paged_fused_graph_compiled 32/32; vllm/cuda+ngram vs nanoserve/spec_cont 32/32; nanoserve/paged_fused_graph_compiled vs nanoserve/spec_cont 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): vllm/cuda vs vllm/cuda+ngram 32/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled 32/32; vllm/cuda vs nanoserve/spec_cont 32/32; vllm/cuda+ngram vs nanoserve/paged_fused_graph_compiled 32/32; vllm/cuda+ngram vs nanoserve/spec_cont 32/32; nanoserve/paged_fused_graph_compiled vs nanoserve/spec_cont 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
