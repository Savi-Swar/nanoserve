| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 453.4 (444.3–458.3) | 87 (55–150) | 124 (108–153) | 17.0 (17.0–17.0) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 454.2 (448.3–457.4) | 113 (110–117) | 182 (132–278) | 16.7 (16.7–16.7) | 100% (within noise) |
| 32 | vllm/cuda | 1100.7 (1073.7–1116.2) | 153 (147–164) | 351 (252–538) | 27.3 (27.3–27.4) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1221.4 (1202.5–1231.5) | 210 (207–215) | 307 (251–417) | 24.4 (24.4–24.4) | 111% |

Noise floor: the reference against itself spreads up to 3.9% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 585 to 1575 MHz, at most 39 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 100% (within noise) of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 111% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 20/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 17/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
