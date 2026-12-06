| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 43.1 (42.9–43.2) | 51 (39–99) | 60 (46–104) | 22.8 (22.7–23.2) | reference |
| 1 | nanoserve/spec_graph | 153.6 (152.0–155.3) | 61 (60–62) | 91 (90–93) | 6.0 (5.8–6.1) | 356% |
| 1 | nanoserve/paged_fused_graph_compiled | 45.4 (45.1–46.0) | 61 (59–61) | 128 (90–273) | 21.3 (21.3–21.3) | 105% |
| 1 | vllm/cuda+ngram | 213.5 (205.2–216.8) | 58 (48–98) | 65 (54–107) | 4.1 (4.0–4.1) | 496% |
| 4 | vllm/cuda | 221.5 (216.1–223.0) | 111 (68–279) | 150 (104–313) | 17.7 (17.7–17.8) | reference |
| 4 | nanoserve/spec_graph | 401.7 (393.1–408.2) | 90 (83–95) | 386 (374–400) | 8.6 (8.5–8.6) | 181% |
| 4 | nanoserve/paged_fused_graph_compiled | 193.8 (192.7–194.6) | 327 (290–344) | 373 (368–375) | 19.5 (19.3–19.7) | 88% |
| 4 | vllm/cuda+ngram | 506.6 (476.7–517.5) | 104 (94–143) | 132 (113–197) | 6.6 (6.4–6.8) | 229% |

Noise floor: the reference against itself spreads up to 3.1% of its mean tokens/s across 5 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.3) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_graph / vllm/cuda+ngram = 72% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph / vllm/cuda+ngram = 79% of mean tokens/s.
Speculation, nanoserve/spec_graph concurrency 1: 30010 of 45605 drafted tokens accepted (65.8%); 73.3% of the 40960 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph concurrency 4: 30010 of 45605 drafted tokens accepted (65.8%); 73.3% of the 40960 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 1: 32310 of 72120 drafted tokens accepted (44.8%); 78.9% of the 40960 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 32310 of 72120 drafted tokens accepted (44.8%); 78.9% of the 40960 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/spec_graph vs nanoserve/paged_fused_graph_compiled 32/32; nanoserve/spec_graph vs vllm/cuda+ngram 32/32; nanoserve/spec_graph vs vllm/cuda 32/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda+ngram 32/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 32/32; vllm/cuda+ngram vs vllm/cuda 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): nanoserve/spec_graph vs nanoserve/paged_fused_graph_compiled 32/32; nanoserve/spec_graph vs vllm/cuda+ngram 32/32; nanoserve/spec_graph vs vllm/cuda 32/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda+ngram 32/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 32/32; vllm/cuda+ngram vs vllm/cuda 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
