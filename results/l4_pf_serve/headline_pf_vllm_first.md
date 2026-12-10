| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 135.1 (134.5–135.5) | 207 (179–259) | 216 (189–263) | 58.1 (58.1–58.2) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 133.1 (132.9–133.2) | 247 (238–262) | 255 (246–268) | 58.6 (58.6–58.7) | 98% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 133.1 (132.9–133.3) | 184 (178–197) | 193 (186–208) | 59.1 (59.1–59.1) | 99% |
| 32 | vllm/cuda | 479.2 (471.9–483.6) | 279 (241–321) | 438 (309–690) | 64.4 (64.4–64.5) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 483.4 (481.2–484.7) | 425 (418–433) | 474 (430–560) | 63.2 (63.1–63.2) | 101% (within noise) |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 483.3 (481.5–484.2) | 362 (359–365) | 414 (375–488) | 63.7 (63.6–63.7) | 101% (within noise) |

Noise floor: the reference against itself spreads up to 2.4% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 810 to 2040 MHz, at most 80 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix+prefill_first / vllm/cuda = 99% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 101% (within noise) of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 26/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 27/32; nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 26/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 23/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 24/32; nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 27/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
