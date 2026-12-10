| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 136.1 (136.1–136.2) | 181 (181–182) | 188 (187–189) | 57.8 (57.8–57.9) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 134.4 (134.3–134.5) | 162 (162–163) | 169 (166–173) | 58.7 (58.7–58.7) | 99% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 134.4 (134.3–134.4) | 223 (220–224) | 231 (229–233) | 58.2 (58.2–58.3) | 99% |
| 32 | vllm/cuda | 492.4 (491.4–493.4) | 281 (277–288) | 321 (290–365) | 63.2 (63.1–63.2) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 492.0 (491.4–492.7) | 304 (302–306) | 321 (315–329) | 63.1 (63.0–63.1) | 100% (within noise) |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 493.7 (493.6–493.8) | 349 (347–350) | 362 (357–369) | 62.5 (62.5–62.5) | 100% |

Noise floor: the reference against itself spreads up to 0.4% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 840 to 2040 MHz, at most 81 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix+prefill_first / vllm/cuda = 99% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 100% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs nanoserve/paged_fused_graph_compiled+prefix 31/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs vllm/cuda 27/32; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 26/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs nanoserve/paged_fused_graph_compiled+prefix 25/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs vllm/cuda 22/32; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 22/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
