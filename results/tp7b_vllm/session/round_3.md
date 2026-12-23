| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 504.8 (499.4–512.1) | 399 (385–419) | 420 (402–430) | 60.8 (60.0–61.4) |
| 32 | vllm/cuda+tp2+kv576-nopc | 577.2 (550.8–600.8) | 354 (335–364) | 410 (394–424) | 53.2 (50.9–55.7) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.5) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (6 sampled): SM clock 960 to 1575 MHz, at most 80 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 / vllm/cuda+tp2+kv576-nopc = 87% of mean tokens/s.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 vs vllm/cuda+tp2+kv576-nopc 22/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
