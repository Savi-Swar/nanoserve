| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 553.9 (551.0–557.3) | 355 (352–359) | 369 (362–377) | 55.4 (55.1–55.7) |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2+local_argmax | 561.4 (559.3–563.7) | 355 (354–356) | 365 (365–366) | 54.7 (54.4–54.9) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.7) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (6 sampled): SM clock 690 to 1560 MHz, at most 81 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2+local_argmax 28/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
