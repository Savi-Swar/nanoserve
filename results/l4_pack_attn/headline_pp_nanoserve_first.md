| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 135.1 (134.4–135.5) | 209 (180–267) | 218 (189–270) | 58.1 (58.1–58.1) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle | 134.1 (133.6–134.4) | 180 (173–194) | 227 (179–308) | 58.6 (58.6–58.6) | 99% (within noise) |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle | 134.1 (133.9–134.4) | 186 (178–200) | 196 (180–216) | 58.6 (58.6–58.6) | 99% |
| 32 | vllm/cuda | 480.7 (473.8–484.5) | 286 (273–296) | 430 (298–676) | 64.2 (64.2–64.3) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle | 489.5 (482.9–492.8) | 297 (279–329) | 396 (290–599) | 63.2 (63.1–63.2) | 102% (within noise) |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle | 487.1 (484.7–488.5) | 359 (350–371) | 414 (370–497) | 63.2 (63.1–63.2) | 101% |

Noise floor: the reference against itself spreads up to 2.2% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 840 to 2040 MHz, at most 80 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle / vllm/cuda = 99% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle / vllm/cuda = 102% (within noise) of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle 23/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle vs vllm/cuda 23/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle vs vllm/cuda 25/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle 24/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle vs vllm/cuda 24/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle vs vllm/cuda 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
