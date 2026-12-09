| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph+prefix | 394.4 (392.0–395.8) | 118 (117–121) | 160 (141–198) | 19.4 (19.4–19.4) |
| 32 | nanoserve/paged_fused_graph+prefix | 1087.1 (1067.8–1096.9) | 218 (217–219) | 334 (258–471) | 27.5 (27.5–27.5) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (6 sampled): SM clock 585 to 1545 MHz, at most 47 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Token-count check passed: every run generated max_tokens=128 per request on every server.
