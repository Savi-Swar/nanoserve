| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 557.1 (553.2–560.2) | 338 (321–355) | 353 (338–371) | 55.2 (55.0–55.5) |
| 32 | vllm/cuda+tp2+kv576-nopc | 628.9 (625.7–632.4) | 260 (253–268) | 358 (348–378) | 49.0 (48.7–49.2) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (6 sampled): SM clock 915 to 1575 MHz, at most 75 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 / vllm/cuda+tp2+kv576-nopc = 89% of mean tokens/s.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 vs vllm/cuda+tp2+kv576-nopc 22/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
