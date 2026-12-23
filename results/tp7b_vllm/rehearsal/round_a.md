| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 525.9 (520.6–531.3) | 375 (364–386) | 384 (372–396) | 58.5 (57.9–59.1) |
| 32 | vllm/cuda+tp2+kv576-nopc | 583.7 (550.5–617.0) | 318 (275–360) | 1168 (364–1971) | 49.7 (49.5–49.9) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 2.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (4 sampled): SM clock 750 to 1575 MHz, at most 82 C; a throttle reason other than idle in 4 run(s): sw_power_cap.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 / vllm/cuda+tp2+kv576-nopc = 90% of mean tokens/s.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 vs vllm/cuda+tp2+kv576-nopc 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
