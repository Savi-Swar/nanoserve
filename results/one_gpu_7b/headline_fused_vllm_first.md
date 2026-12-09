| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 135.1 (134.5–135.5) | 210 (181–268) | 216 (189–271) | 58.1 (58.1–58.2) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 130.4 (130.2–130.5) | 245 (236–261) | 256 (249–269) | 59.9 (59.9–59.9) | 96% |
| 32 | vllm/cuda | 479.8 (472.5–483.7) | 270 (237–301) | 432 (302–686) | 64.4 (64.4–64.5) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 442.1 (441.0–442.9) | 426 (414–444) | 465 (426–534) | 69.5 (69.3–69.5) | 92% |

Noise floor: the reference against itself spreads up to 2.3% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 810 to 2040 MHz, at most 80 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 96% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 92% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 25/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
