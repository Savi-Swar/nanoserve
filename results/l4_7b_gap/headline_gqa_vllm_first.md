| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 134.7 (133.6–135.2) | 205 (181–254) | 229 (188–308) | 58.3 (58.2–58.3) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 112.0 (111.9–112.2) | 252 (243–269) | 269 (250–300) | 70.0 (69.9–70.1) | 83% |
| 32 | vllm/cuda | 475.9 (469.7–481.4) | 289 (275–304) | 525 (327–718) | 64.6 (64.5–64.6) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 318.0 (317.2–318.4) | 429 (420–439) | 472 (435–543) | 98.0 (97.7–98.4) | 67% |

Noise floor: the reference against itself spreads up to 2.5% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 795 to 2040 MHz, at most 81 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 83% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 67% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 25/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 25/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
