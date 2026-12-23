| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2+local_argmax | 562.6 (560.0–566.8) | 359 (351–363) | 374 (372–377) | 54.5 (54.1–54.8) |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 552.5 (550.9–554.5) | 349 (346–351) | 363 (361–367) | 55.7 (55.4–55.8) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.8) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (6 sampled): SM clock 660 to 1440 MHz, at most 81 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2+local_argmax vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 25/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
