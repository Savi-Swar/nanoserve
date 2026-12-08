| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 56.8 (52.4–58.9) | 36 (36–37) | 40 (38–42) | 17.5 (16.6–19.2) | reference |
| 1 | nanoserve/paged_fused_graph_compiled+prefix | 59.4 (58.2–60.7) | 46 (46–46) | 52 (50–57) | 16.6 (16.2–17.0) | 105% (within noise) |
| 1 | nanoserve/paged_fused_graph_compiled | 59.5 (58.3–60.5) | 46 (46–46) | 50 (48–51) | 16.5 (16.2–16.9) | 105% (within noise) |
| 8 | vllm/cuda | 473.9 (471.6–476.6) | 69 (67–71) | 98 (96–101) | 16.4 (16.3–16.5) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 423.9 (417.3–427.9) | 116 (99–125) | 195 (139–307) | 18.0 (17.9–18.1) | 89% |
| 8 | nanoserve/paged_fused_graph_compiled | 425.8 (424.0–427.4) | 122 (121–124) | 140 (132–145) | 17.9 (17.8–18.0) | 90% |
| 32 | vllm/cuda | 1297.4 (1295.1–1301.8) | 143 (140–147) | 188 (178–195) | 23.5 (23.4–23.6) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1082.4 (1074.3–1098.1) | 593 (445–669) | 684 (681–687) | 24.8 (24.7–24.9) | 83% |
| 32 | nanoserve/paged_fused_graph_compiled | 1188.8 (1180.7–1193.4) | 269 (263–275) | 312 (308–316) | 24.9 (24.8–25.1) | 92% |

Noise floor: the reference against itself spreads up to 11.5% of its mean tokens/s across 3 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.1) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled / vllm/cuda = 105% (within noise) of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled / vllm/cuda = 90% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled / vllm/cuda = 92% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled 8/8; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 0/8; nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/8.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled 25/32; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 0/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled 27/32; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 0/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
