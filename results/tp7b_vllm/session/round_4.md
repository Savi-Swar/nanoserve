| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 32 | vllm/cuda+tp2+kv576-nopc | 579.0 (554.4–602.9) | 348 (308–389) | 425 (371–494) | 53.0 (50.9–54.9) |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 | 505.2 (500.6–513.3) | 397 (379–425) | 423 (396–436) | 60.7 (59.8–61.3) |

Machine was quiet: every run started with a 1-minute load average at or below 4 (max 3.7) and no other process above 50% CPU or holding 1 GB or more (swap used at most 0.0 GB).
GPU during the runs (6 sampled): SM clock 990 to 1575 MHz, at most 79 C; a throttle reason other than idle in 6 run(s): sw_power_cap.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 / vllm/cuda+tp2+kv576-nopc = 87% of mean tokens/s.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda+tp2+kv576-nopc vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+tp2 20/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
