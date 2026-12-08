| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 53.1 (50.2–55.5) | 34 (33–35) | 40 (40–40) | 18.7 (17.9–19.9) | reference |
| 1 | nanoserve/paged_fused_graph_compiled+prefix | 57.2 (56.9–57.8) | 53 (52–53) | 64 (56–80) | 17.1 (17.0–17.2) | 108% |
| 1 | nanoserve/paged_fused_graph_compiled | 56.6 (56.1–57.1) | 69 (68–70) | 90 (90–91) | 17.2 (17.0–17.3) | 107% |
| 8 | vllm/cuda | 413.8 (401.6–421.0) | 108 (70–183) | 139 (114–186) | 18.6 (18.5–18.7) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 395.9 (394.7–397.6) | 129 (126–131) | 144 (138–147) | 19.3 (19.2–19.4) | 96% |
| 8 | nanoserve/paged_fused_graph_compiled | 340.8 (339.8–341.9) | 501 (498–504) | 546 (541–553) | 19.6 (19.6–19.6) | 82% |
| 32 | vllm/cuda | 973.2 (943.5–988.3) | 172 (163–188) | 391 (269–612) | 31.1 (31.0–31.2) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1052.5 (1046.7–1057.2) | 251 (247–253) | 310 (272–363) | 28.5 (28.4–28.6) | 108% |
| 32 | nanoserve/paged_fused_graph_compiled | 716.1 (708.9–722.0) | 1952 (1927–1988) | 1969 (1940–2008) | 29.6 (29.4–29.8) | 74% |

Noise floor: the reference against itself spreads up to 9.9% of its mean tokens/s across 3 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine was quiet: every run started with a 1-minute load average at or below 4 (max 1.0) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 108% of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 96% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 108% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled 7/8; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 0/8; nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/8.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled 23/32; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 0/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled 22/32; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 0/32; nanoserve/paged_fused_graph_compiled vs vllm/cuda 0/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
