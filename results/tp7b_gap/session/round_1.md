| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 529.5 (524.3–535.3) | 403 (396–410) | 418 (408–434) | 57.9 (57.3–58.4) |
| 32 | vllm/cuda+tp2+kv576-nopc | 559.4 (546.1–569.2) | 318 (298–344) | 438 (399–475) | 54.9 (54.3–55.8) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.5) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (6 sampled): SM clock 510 to 1575 MHz, at most 81 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 / vllm/cuda+tp2+kv576-nopc = 95% of mean tokens/s.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 vs vllm/cuda+tp2+kv576-nopc 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
