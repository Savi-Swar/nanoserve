| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 445.5 (437.5–450.0) | 93 (60–155) | 123 (104–157) | 17.3 (17.3–17.3) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 418.4 (416.0–421.0) | 119 (110–129) | 162 (134–210) | 18.2 (18.2–18.2) | 94% |
| 32 | vllm/cuda | 1076.5 (1050.4–1092.5) | 151 (135–163) | 351 (232–546) | 28.0 (27.9–28.0) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 1131.5 (1100.2–1147.2) | 231 (213–264) | 350 (265–514) | 26.2 (26.2–26.3) | 105% |

Noise floor: the reference against itself spreads up to 3.9% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 585 to 1590 MHz, at most 46 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 94% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 105% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 21/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 19/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
