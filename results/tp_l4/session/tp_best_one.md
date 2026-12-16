| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph_compiled | 134.4 (134.3–134.4) | 220 (218–222) | 226 (224–229) | 58.3 (58.2–58.3) |
| 32 | nanoserve/paged_fused_graph_compiled | 492.4 (492.2–492.8) | 359 (353–364) | 373 (368–379) | 62.6 (62.6–62.6) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (6 sampled): SM clock 660 to 2040 MHz, at most 70 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Token-count check passed: every run generated max_tokens=128 per request on every server.
