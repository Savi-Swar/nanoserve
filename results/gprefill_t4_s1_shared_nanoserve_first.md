| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 58.3 (56.7–60.0) | 35 (35–35) | 40 (40–41) | 16.9 (16.4–17.4) | reference |
| 1 | nanoserve/paged_fused_graph_compiled+prefix | 57.3 (56.7–57.6) | 54 (53–55) | 57 (55–59) | 17.2 (17.0–17.4) | 98% (within noise) |
| 1 | nanoserve/paged_fused_graph_compiled | 56.2 (55.7–56.6) | 91 (89–93) | 115 (115–116) | 17.2 (17.0–17.3) | 96% |
| 8 | vllm/cuda | 414.2 (406.9–418.1) | 108 (71–178) | 138 (113–187) | 18.6 (18.5–18.6) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 356.3 (355.2–357.1) | 419 (415–426) | 433 (430–436) | 19.3 (19.3–19.3) | 86% |
| 8 | nanoserve/paged_fused_graph_compiled | 310.6 (309.0–312.3) | 773 (754–805) | 881 (843–955) | 19.6 (19.5–19.7) | 75% |
| 32 | vllm/cuda | 970.0 (947.6–982.4) | 191 (190–192) | 383 (251–631) | 31.1 (30.8–31.2) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 776.0 (769.1–780.2) | 1651 (1640–1668) | 1670 (1658–1690) | 28.5 (28.3–28.8) | 80% |
| 32 | nanoserve/paged_fused_graph_compiled | 720.9 (718.0–723.0) | 1913 (1900–1924) | 1926 (1911–1938) | 29.6 (29.5–29.8) | 74% |

Noise floor: the reference against itself spreads up to 5.7% of its mean tokens/s across 3 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.2) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 98% (within noise) of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 86% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 80% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled 7/8; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 0/8; nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/8.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled 20/32; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 0/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled 23/32; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 0/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
