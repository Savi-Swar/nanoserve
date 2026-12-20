| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 710.9 (710.1–711.6) | 208 (206–210) | 217 (215–220) | 43.7 (43.6–43.8) |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 494.9 (494.3–495.4) | 305 (297–310) | 317 (306–329) | 62.7 (62.7–62.7) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (6 sampled): SM clock 795 to 2040 MHz, at most 81 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 26/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
