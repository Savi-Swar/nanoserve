| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 531.9 (526.2–535.8) | 389 (380–404) | 399 (391–414) | 57.6 (57.2–58.3) |
| 32 | vllm/cuda+tp2+kv576-nopc | 556.2 (546.8–574.7) | 359 (312–422) | 430 (405–478) | 55.4 (53.6–56.4) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.9) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (6 sampled): SM clock 480 to 1575 MHz, at most 82 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 / vllm/cuda+tp2+kv576-nopc = 96% of mean tokens/s.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 vs vllm/cuda+tp2+kv576-nopc 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
