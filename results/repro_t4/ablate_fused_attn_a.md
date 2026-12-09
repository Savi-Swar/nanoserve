| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 450.5 (450.2–450.8) | 116 (115–118) | 133 (129–136) | 16.9 (16.9–16.9) |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1187.1 (1166.8–1197.9) | 222 (213–235) | 326 (258–451) | 25.0 (25.0–25.0) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (6 sampled): SM clock 585 to 1515 MHz, at most 46 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Token-count check passed: every run generated max_tokens=128 per request on every server.
