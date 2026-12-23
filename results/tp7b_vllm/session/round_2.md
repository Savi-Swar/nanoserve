| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | vllm/cuda+tp2+kv576-nopc | 566.0 (554.1–586.1) | 354 (314–376) | 424 (383–449) | 54.4 (52.4–55.6) |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 504.2 (500.2–512.1) | 400 (375–412) | 417 (405–425) | 60.9 (60.1–61.3) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.2) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (6 sampled): SM clock 1005 to 1575 MHz, at most 79 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 / vllm/cuda+tp2+kv576-nopc = 89% of mean tokens/s.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda+tp2+kv576-nopc vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 19/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
