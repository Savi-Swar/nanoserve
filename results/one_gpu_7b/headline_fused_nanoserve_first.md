| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 135.1 (134.3–135.5) | 211 (180–272) | 221 (189–278) | 58.1 (58.1–58.1) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 130.4 (130.3–130.5) | 244 (237–257) | 251 (239–264) | 59.9 (59.9–59.9) | 97% |
| 32 | vllm/cuda | 479.7 (472.6–483.3) | 288 (270–317) | 437 (308–681) | 64.4 (64.3–64.4) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 442.4 (441.6–443.1) | 416 (409–423) | 461 (421–534) | 69.5 (69.3–69.6) | 92% |

Noise floor: the reference against itself spreads up to 2.2% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 765 to 2040 MHz, at most 80 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 97% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 92% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 25/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
