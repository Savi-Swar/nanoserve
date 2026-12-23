| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 525.3 (516.4–534.0) | 373 (367–385) | 396 (378–406) | 58.6 (57.7–59.6) |
| 32 | vllm/cuda+tp2+kv576-nopc | 568.9 (557.7–589.0) | 334 (311–352) | 439 (412–459) | 54.1 (52.2–55.1) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.2) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (6 sampled): SM clock 945 to 1590 MHz, at most 80 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 / vllm/cuda+tp2+kv576-nopc = 92% of mean tokens/s.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 vs vllm/cuda+tp2+kv576-nopc 22/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
