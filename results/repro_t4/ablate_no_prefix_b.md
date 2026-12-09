| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph_compiled | 368.8 (368.6–369.1) | 411 (410–412) | 485 (471–494) | 18.5 (18.4–18.5) |
| 32 | nanoserve/paged_fused_graph_compiled | 814.4 (814.3–814.5) | 1550 (1539–1558) | 1623 (1612–1635) | 27.1 (27.1–27.1) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (6 sampled): SM clock 585 to 1455 MHz, at most 47 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Token-count check passed: every run generated max_tokens=128 per request on every server.
