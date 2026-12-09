| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused_graph+prefix | 393.0 (388.4–395.8) | 116 (114–118) | 200 (140–321) | 19.4 (19.4–19.4) |
| 32 | nanoserve/paged_fused_graph+prefix | 1085.9 (1075.3–1095.3) | 217 (215–221) | 335 (277–405) | 27.5 (27.5–27.6) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (6 sampled): SM clock 585 to 1530 MHz, at most 47 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Token-count check passed: every run generated max_tokens=128 per request on every server.
