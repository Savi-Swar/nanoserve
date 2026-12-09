| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 416.3 (411.5–420.4) | 115 (109–119) | 213 (134–321) | 18.2 (18.2–18.2) |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1140.5 (1137.2–1143.7) | 231 (211–256) | 290 (262–335) | 26.2 (26.2–26.2) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (6 sampled): SM clock 585 to 1575 MHz, at most 47 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Token-count check passed: every run generated max_tokens=128 per request on every server.
