| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 420.3 (419.7–421.2) | 111 (109–115) | 134 (133–135) | 18.2 (18.2–18.2) |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1143.4 (1134.6–1148.5) | 210 (209–211) | 289 (253–354) | 26.2 (26.2–26.3) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (6 sampled): SM clock 585 to 1530 MHz, at most 46 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Token-count check passed: every run generated max_tokens=128 per request on every server.
