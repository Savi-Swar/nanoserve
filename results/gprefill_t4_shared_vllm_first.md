| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 54.0 (52.7–55.9) | 34 (33–35) | 43 (40–50) | 18.3 (17.7–18.7) | reference |
| 1 | nanoserve/paged_fused_graph_compiled | 56.6 (55.9–57.1) | 69 (68–70) | 90 (90–90) | 17.2 (17.0–17.4) | 105% (within noise) |
| 1 | nanoserve/paged_fused_graph_compiled+prefix | 57.3 (57.0–57.8) | 53 (52–54) | 60 (55–66) | 17.1 (17.0–17.3) | 106% |
| 8 | vllm/cuda | 413.6 (400.9–421.5) | 107 (68–183) | 139 (111–187) | 18.6 (18.5–18.8) | reference |
| 8 | nanoserve/paged_fused_graph_compiled | 341.1 (338.7–342.7) | 500 (494–505) | 550 (536–567) | 19.6 (19.6–19.7) | 82% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 394.8 (393.6–395.9) | 130 (127–132) | 151 (147–154) | 19.3 (19.2–19.4) | 95% |
| 32 | vllm/cuda | 976.6 (944.5–994.3) | 178 (174–182) | 374 (252–619) | 30.9 (30.7–31.1) | reference |
| 32 | nanoserve/paged_fused_graph_compiled | 716.6 (705.8–722.6) | 1953 (1926–2004) | 1971 (1942–2016) | 29.6 (29.4–29.9) | 73% |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1053.0 (1047.5–1060.5) | 252 (251–254) | 311 (282–367) | 28.4 (28.3–28.6) | 108% |

Noise floor: the reference against itself spreads up to 5.9% of its mean tokens/s across 3 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.1) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 106% of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 95% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 108% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/8; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 0/8; nanoserve/paged_fused_graph_compiled vs nanoserve/paged_fused_graph_compiled+prefix 7/8.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 0/32; nanoserve/paged_fused_graph_compiled vs nanoserve/paged_fused_graph_compiled+prefix 23/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled 0/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 0/32; nanoserve/paged_fused_graph_compiled vs nanoserve/paged_fused_graph_compiled+prefix 21/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
