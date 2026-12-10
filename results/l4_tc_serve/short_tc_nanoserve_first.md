| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 136.6 (136.6–136.6) | 180 (180–181) | 186 (185–186) | 57.7 (57.7–57.7) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 135.0 (134.9–135.0) | 211 (211–212) | 217 (215–218) | 58.1 (58.1–58.1) | 99% |
| 32 | vllm/cuda | 495.2 (494.4–495.7) | 270 (269–272) | 287 (281–299) | 62.9 (62.9–62.9) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 495.6 (495.2–495.8) | 330 (325–336) | 345 (339–350) | 62.4 (62.4–62.4) | 100% (within noise) |

Noise floor: the reference against itself spreads up to 0.3% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 1215 to 2040 MHz, at most 66 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 99% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 100% (within noise) of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 27/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 24/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
