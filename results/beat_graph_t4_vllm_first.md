| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 43.3 (43.2–43.8) | 51 (40–97) | 63 (47–107) | 22.8 (22.4–23.0) | reference |
| 1 | vllm/cuda+ngram | 213.7 (205.1–217.0) | 59 (48–97) | 66 (53–108) | 4.1 (4.0–4.1) | 493% |
| 1 | nanoserve/paged_fused_graph_compiled | 45.4 (45.1–45.9) | 59 (59–59) | 143 (91–346) | 21.4 (21.3–21.5) | 105% |
| 1 | nanoserve/spec_graph | 153.5 (152.2–155.0) | 61 (59–62) | 93 (90–97) | 6.0 (5.8–6.1) | 354% |
| 4 | vllm/cuda | 221.3 (215.8–223.0) | 110 (67–279) | 149 (105–308) | 17.8 (17.7–17.8) | reference |
| 4 | vllm/cuda+ngram | 505.3 (462.6–522.8) | 105 (93–149) | 131 (111–207) | 6.6 (6.4–7.0) | 228% |
| 4 | nanoserve/paged_fused_graph_compiled | 193.8 (192.5–194.6) | 336 (321–352) | 372 (359–386) | 19.5 (19.3–19.6) | 88% |
| 4 | nanoserve/spec_graph | 403.5 (394.9–409.2) | 93 (87–100) | 376 (363–391) | 8.5 (8.4–8.7) | 182% |

Noise floor: the reference against itself spreads up to 3.3% of its mean tokens/s across 5 runs (worst cell: concurrency 4). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.2) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/spec_graph / vllm/cuda+ngram = 72% of mean tokens/s.
Best against best, concurrency 4: nanoserve/spec_graph / vllm/cuda+ngram = 80% of mean tokens/s.
Speculation, vllm/cuda+ngram concurrency 1: 32310 of 72120 drafted tokens accepted (44.8%); 78.9% of the 40960 output tokens came from accepted drafts.
Speculation, vllm/cuda+ngram concurrency 4: 32310 of 72120 drafted tokens accepted (44.8%); 78.9% of the 40960 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph concurrency 1: 30010 of 45605 drafted tokens accepted (65.8%); 73.3% of the 40960 output tokens came from accepted drafts.
Speculation, nanoserve/spec_graph concurrency 4: 30010 of 45605 drafted tokens accepted (65.8%); 73.3% of the 40960 output tokens came from accepted drafts.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda vs vllm/cuda+ngram 32/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled 32/32; vllm/cuda vs nanoserve/spec_graph 32/32; vllm/cuda+ngram vs nanoserve/paged_fused_graph_compiled 32/32; vllm/cuda+ngram vs nanoserve/spec_graph 32/32; nanoserve/paged_fused_graph_compiled vs nanoserve/spec_graph 32/32.
Output agreement, concurrency 4 (prompts with identical text in every run): vllm/cuda vs vllm/cuda+ngram 32/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled 32/32; vllm/cuda vs nanoserve/spec_graph 32/32; vllm/cuda+ngram vs nanoserve/paged_fused_graph_compiled 32/32; vllm/cuda+ngram vs nanoserve/spec_graph 32/32; nanoserve/paged_fused_graph_compiled vs nanoserve/spec_graph 32/32.
Token-count check passed: every run generated max_tokens=256 per request on every server.
