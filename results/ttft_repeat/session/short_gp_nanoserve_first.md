| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 68.9 (68.9–69.0) | 27 (27–27) | 31 (31–31) | 14.4 (14.3–14.4) | reference |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill | 67.0 (66.9–67.1) | 40 (40–41) | 46 (43–50) | 14.7 (14.7–14.7) | 97% |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 67.5 (67.4–67.5) | 26 (26–27) | 33 (33–33) | 14.7 (14.7–14.7) | 98% |
| 8 | vllm/cuda | 509.7 (508.0–510.7) | 51 (47–59) | 76 (71–83) | 15.3 (15.3–15.3) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill | 494.3 (494.0–494.5) | 81 (81–81) | 99 (97–102) | 15.6 (15.6–15.6) | 97% |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 497.8 (497.6–498.1) | 62 (62–63) | 94 (94–95) | 15.6 (15.6–15.6) | 98% |
| 32 | vllm/cuda | 1463.3 (1461.1–1464.6) | 103 (96–106) | 167 (160–178) | 21.0 (20.9–21.0) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill | 1381.5 (1327.3–1413.5) | 202 (155–287) | 317 (180–546) | 21.5 (21.4–21.6) | 94% |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 1412.7 (1409.7–1415.9) | 135 (129–140) | 203 (180–220) | 21.5 (21.5–21.5) | 97% |

Noise floor: the reference against itself spreads up to 0.5% of its mean tokens/s across 3 runs (worst cell: concurrency 8). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (27 sampled): SM clock 585 to 1515 MHz, at most 42 C; a throttle reason other than idle in 27 run(s): sw_power_cap.
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 98% of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 98% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 97% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 7/8; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill vs vllm/cuda 7/8; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs vllm/cuda 6/8.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 25/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill vs vllm/cuda 24/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs vllm/cuda 26/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 23/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill vs vllm/cuda 22/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs vllm/cuda 22/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
