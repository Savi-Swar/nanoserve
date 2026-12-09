| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 452.2 (443.7–457.2) | 93 (58–149) | 123 (109–152) | 17.0 (17.0–17.0) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 455.1 (450.7–457.8) | 115 (108–130) | 164 (133–209) | 16.7 (16.7–16.7) | 101% (within noise) |
| 32 | vllm/cuda | 1098.4 (1071.3–1113.0) | 146 (136–159) | 368 (265–570) | 27.5 (27.4–27.6) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1217.9 (1200.3–1227.7) | 212 (211–214) | 326 (270–432) | 24.4 (24.3–24.4) | 111% |

Noise floor: the reference against itself spreads up to 3.8% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 585 to 1575 MHz, at most 39 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 101% (within noise) of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 111% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 20/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 14/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
