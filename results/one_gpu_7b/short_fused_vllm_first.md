| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 136.2 (136.1–136.3) | 181 (180–181) | 188 (187–189) | 57.8 (57.8–57.8) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 133.7 (133.6–133.7) | 217 (216–218) | 227 (224–229) | 58.6 (58.6–58.6) | 98% |
| 32 | vllm/cuda | 492.1 (491.6–492.6) | 276 (254–293) | 328 (320–335) | 63.1 (63.1–63.1) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 477.5 (477.2–478.0) | 350 (344–354) | 363 (359–366) | 64.7 (64.7–64.7) | 97% |

Noise floor: the reference against itself spreads up to 0.2% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 750 to 2040 MHz, at most 80 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 98% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 97% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 31/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 21/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
