| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 68.7 (68.5–68.8) | 28 (27–29) | 32 (31–32) | 14.4 (14.4–14.4) | reference |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 67.2 (67.2–67.3) | 27 (27–27) | 35 (33–38) | 14.7 (14.7–14.7) | 98% |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv | 72.5 (72.5–72.5) | 26 (26–26) | 32 (32–33) | 13.7 (13.7–13.7) | 106% |
| 8 | vllm/cuda | 508.2 (507.9–508.7) | 48 (47–49) | 83 (71–94) | 15.4 (15.4–15.4) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 496.4 (495.4–497.1) | 62 (62–63) | 95 (94–96) | 15.6 (15.6–15.6) | 98% |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv | 496.5 (496.3–496.7) | 62 (61–63) | 96 (91–102) | 15.6 (15.6–15.6) | 98% |

Noise floor: the reference against itself spreads up to 0.4% of its mean tokens/s across 3 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 585 to 1425 MHz, at most 48 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv / vllm/cuda = 106% of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv / vllm/cuda = 98% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 6/8; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv 7/8; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv 7/8.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 26/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv 27/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+gemv 29/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
