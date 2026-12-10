| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 135.6 (135.0–135.9) | 204 (180–253) | 209 (186–255) | 58.0 (57.9–58.0) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 133.8 (133.6–133.9) | 232 (224–245) | 236 (229–251) | 58.4 (58.4–58.5) | 99% |
| 32 | vllm/cuda | 483.2 (476.4–486.7) | 284 (259–333) | 429 (332–619) | 64.0 (64.0–64.0) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 488.0 (485.5–489.7) | 381 (375–387) | 425 (385–498) | 62.9 (62.9–62.9) | 101% (within noise) |

Noise floor: the reference against itself spreads up to 2.1% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 810 to 2040 MHz, at most 69 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 99% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 101% (within noise) of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 26/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 24/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
