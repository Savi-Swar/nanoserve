| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | vllm/cuda+tp2+kv576-nopc | 588.1 (555.9–620.4) | 297 (286–308) | 1148 (371–1926) | 49.5 (49.5–49.5) |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 530.4 (530.0–530.8) | 358 (354–363) | 371 (367–375) | 58.0 (58.0–58.0) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.2) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (4 sampled): SM clock 795 to 1545 MHz, at most 75 C; a throttle reason other than idle in 4 run(s): sw_power_cap.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 / vllm/cuda+tp2+kv576-nopc = 90% of mean tokens/s.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda+tp2+kv576-nopc vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
