| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 419.3 (417.6–420.5) | 116 (110–127) | 137 (132–144) | 18.2 (18.2–18.2) |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1138.0 (1119.8–1148.6) | 210 (208–210) | 322 (258–448) | 26.3 (26.2–26.3) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (6 sampled): SM clock 585 to 1545 MHz, at most 46 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Token-count check passed: every run generated max_tokens=128 per request on every server.
