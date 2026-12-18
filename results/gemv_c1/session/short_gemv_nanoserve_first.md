| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 68.7 (68.7–68.7) | 27 (26–28) | 31 (31–32) | 14.4 (14.4–14.4) | reference |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv | 72.5 (72.5–72.5) | 26 (26–26) | 32 (32–33) | 13.7 (13.7–13.7) | 106% |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 67.2 (67.2–67.2) | 27 (27–27) | 34 (33–34) | 14.7 (14.7–14.7) | 98% |
| 8 | vllm/cuda | 509.0 (508.6–509.4) | 48 (45–50) | 76 (71–83) | 15.4 (15.4–15.4) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv | 497.0 (496.6–497.4) | 63 (63–64) | 92 (90–94) | 15.6 (15.6–15.6) | 98% |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 496.4 (496.0–496.9) | 64 (63–65) | 95 (94–96) | 15.6 (15.6–15.6) | 98% |

Noise floor: the reference against itself spreads up to 0.2% of its mean tokens/s across 3 runs (worst cell: concurrency 8). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 585 to 1365 MHz, at most 48 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv / vllm/cuda = 106% of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv / vllm/cuda = 98% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 7/8; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv vs vllm/cuda 7/8; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs vllm/cuda 6/8.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 31/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv vs vllm/cuda 27/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs vllm/cuda 27/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
