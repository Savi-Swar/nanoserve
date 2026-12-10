| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 135.6 (135.1–136.0) | 203 (180–250) | 211 (188–255) | 57.9 (57.9–58.0) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 133.7 (133.5–133.8) | 232 (226–244) | 238 (230–249) | 58.5 (58.5–58.5) | 99% |
| 32 | vllm/cuda | 484.1 (476.2–488.6) | 276 (248–329) | 387 (261–624) | 64.0 (64.0–64.0) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 487.4 (484.6–488.8) | 384 (380–391) | 435 (389–525) | 62.9 (62.9–62.9) | 101% (within noise) |

Noise floor: the reference against itself spreads up to 2.6% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 855 to 2040 MHz, at most 67 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 99% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 101% (within noise) of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 25/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
