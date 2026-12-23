| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | vllm/cuda+tp2+kv576-nopc | 624.9 (620.3–629.8) | 307 (303–315) | 357 (353–361) | 49.0 (48.7–49.4) |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 544.3 (542.3–546.0) | 361 (356–368) | 373 (368–381) | 56.4 (56.2–56.6) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.8) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (6 sampled): SM clock 825 to 1575 MHz, at most 80 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 / vllm/cuda+tp2+kv576-nopc = 87% of mean tokens/s.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda+tp2+kv576-nopc vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
