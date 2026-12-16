| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph_compiled | 134.5 (134.4–134.6) | 221 (218–224) | 226 (224–228) | 58.2 (58.2–58.2) |
| 32 | nanoserve/paged_fused_graph_compiled | 492.4 (491.7–492.9) | 356 (339–365) | 388 (383–398) | 62.6 (62.5–62.6) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (6 sampled): SM clock 675 to 2040 MHz, at most 80 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Token-count check passed: every run generated max_tokens=128 per request on every server.
