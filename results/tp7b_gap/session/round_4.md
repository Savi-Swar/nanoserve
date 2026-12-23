| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | vllm/cuda+tp2+kv576-nopc | 557.1 (541.1–567.7) | 333 (289–388) | 426 (422–428) | 55.2 (54.3–56.6) |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 530.7 (523.5–535.3) | 391 (379–414) | 418 (405–442) | 57.7 (57.2–58.6) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.4) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (6 sampled): SM clock 480 to 1425 MHz, at most 82 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 / vllm/cuda+tp2+kv576-nopc = 95% of mean tokens/s.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda+tp2+kv576-nopc vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
