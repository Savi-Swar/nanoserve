| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 445.5 (437.0–450.5) | 92 (58–156) | 128 (110–164) | 17.3 (17.2–17.3) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 419.8 (419.2–420.7) | 113 (111–116) | 147 (135–159) | 18.2 (18.2–18.2) | 94% |
| 32 | vllm/cuda | 1075.3 (1046.5–1090.1) | 148 (135–155) | 364 (255–576) | 28.0 (27.9–28.0) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1132.7 (1125.8–1142.7) | 218 (212–229) | 350 (270–401) | 26.3 (26.2–26.3) | 105% |

Noise floor: the reference against itself spreads up to 4.1% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 585 to 1530 MHz, at most 46 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 94% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 105% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 19/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 18/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
