| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 136.1 (136.1–136.2) | 181 (180–182) | 188 (187–188) | 57.8 (57.8–57.9) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle | 135.6 (135.5–135.6) | 162 (161–162) | 169 (166–175) | 58.2 (58.2–58.2) | 100% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 134.5 (134.5–134.6) | 161 (161–162) | 172 (165–179) | 58.6 (58.6–58.6) | 99% |
| 32 | vllm/cuda | 490.7 (489.8–491.4) | 277 (262–288) | 342 (326–353) | 63.3 (63.2–63.3) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle | 498.2 (496.9–499.1) | 268 (260–276) | 291 (275–323) | 62.5 (62.5–62.5) | 102% |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 493.0 (492.9–493.0) | 298 (295–300) | 313 (311–315) | 63.0 (63.0–63.0) | 100% |

Noise floor: the reference against itself spreads up to 0.3% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 675 to 2040 MHz, at most 78 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle / vllm/cuda = 100% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle / vllm/cuda = 102% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 31/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle vs vllm/cuda 26/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs vllm/cuda 26/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 26/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle vs vllm/cuda 24/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs vllm/cuda 24/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
