| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 44.8 (44.6–45.0) | 50 (39–94) | 60 (46–101) | 22.3 (22.1–22.4) | reference |
| 1 | nanoserve/spec_cont | 77.2 (76.9–77.3) | 55 (54–56) | 86 (85–87) | 12.1 (12.0–12.1) | 172% |
| 1 | nanoserve/paged_fused_graph_compiled | 46.6 (46.4–47.0) | 60 (59–61) | 129 (91–272) | 21.2 (21.2–21.3) | 104% |
| 1 | vllm/cuda+ngram | 215.1 (207.9–217.9) | 58 (48–95) | 63 (53–105) | 4.0 (4.0–4.1) | 481% |
| 4 | vllm/cuda | 222.9 (217.2–224.7) | 110 (67–277) | 146 (105–299) | 17.6 (17.6–17.7) | reference |
| 4 | nanoserve/spec_cont | 233.8 (232.7–234.4) | 76 (73–79) | 392 (382–399) | 15.3 (15.3–15.4) | 105% |
| 4 | nanoserve/paged_fused_graph_compiled | 195.0 (194.7–195.7) | 338 (330–343) | 367 (358–381) | 19.3 (19.3–19.3) | 88% |
| 4 | vllm/cuda+ngram | 512.0 (476.6–525.5) | 103 (92–143) | 131 (111–205) | 6.5 (6.4–6.8) | 230% |

Noise floor: the reference against itself spreads up to 3.4% of its mean tokens/s across 5 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 2.1) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_cont / vllm/cuda+ngram = 36% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_cont / vllm/cuda+ngram = 46% of mean tokens/s.
Speculation, nanoserve/spec_cont concurrency 1: 30470 of 46480 drafted tokens accepted (65.6%); 74.4% of the 40960 output tokens came from accepted drafts.
Speculation, nanoserve/spec_cont concurrency 4: 30470 of 46480 drafted tokens accepted (65.6%); 74.4% of the 40960 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 1: 32310 of 72120 drafted tokens accepted (44.8%); 78.9% of the 40960 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 32310 of 72120 drafted tokens accepted (44.8%); 78.9% of the 40960 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/spec_cont vs nanoserve/paged_fused_graph_compiled 32/32; nanoserve/spec_cont vs vllm/cuda+ngram 32/32; nanoserve/spec_cont vs vllm/cuda 32/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda+ngram 32/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 32/32; vllm/cuda+ngram vs vllm/cuda 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): nanoserve/spec_cont vs nanoserve/paged_fused_graph_compiled 32/32; nanoserve/spec_cont vs vllm/cuda+ngram 32/32; nanoserve/spec_cont vs vllm/cuda 32/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda+ngram 32/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 32/32; vllm/cuda+ngram vs vllm/cuda 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
