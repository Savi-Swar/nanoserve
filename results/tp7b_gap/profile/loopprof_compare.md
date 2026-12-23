| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 527.5 (524.0–531.0) | 357 (352–362) | 371 (364–378) | 58.4 (57.9–58.9) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.7) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (2 sampled): SM clock 840 to 1395 MHz, at most 81 C; a throttle reason other than idle in 2 run(s): sw_power_cap.
Token-count check passed: every run generated max_tokens=128 per request on every server.
