| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 494.9 (494.6–495.5) | 305 (287–318) | 322 (316–331) | 62.7 (62.6–62.7) |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 708.5 (706.8–711.3) | 208 (204–214) | 219 (215–224) | 43.9 (43.7–44.0) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (6 sampled): SM clock 810 to 2040 MHz, at most 80 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 26/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
