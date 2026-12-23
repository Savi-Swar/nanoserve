| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | vllm/cuda+tp2+kv576-nopc | 560.1 (547.0–579.8) | 341 (310–360) | 410 (360–438) | 55.1 (53.2–56.3) |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 533.9 (527.1–538.3) | 382 (370–406) | 407 (388–435) | 57.4 (56.9–58.2) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.8) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (6 sampled): SM clock 480 to 1560 MHz, at most 81 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 / vllm/cuda+tp2+kv576-nopc = 95% of mean tokens/s.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda+tp2+kv576-nopc vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
