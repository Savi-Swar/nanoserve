| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 136.1 (136.0–136.1) | 181 (181–182) | 188 (188–189) | 57.9 (57.8–57.9) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 134.4 (134.4–134.5) | 163 (161–164) | 166 (165–168) | 58.7 (58.7–58.7) | 99% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle | 135.4 (135.4–135.5) | 162 (161–165) | 171 (168–174) | 58.2 (58.2–58.2) | 100% |
| 32 | vllm/cuda | 492.1 (491.1–492.8) | 287 (284–289) | 333 (313–370) | 63.1 (63.0–63.1) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 491.9 (491.2–492.3) | 297 (292–301) | 333 (318–349) | 63.1 (63.1–63.1) | 100% (within noise) |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle | 497.7 (495.8–498.9) | 268 (257–278) | 304 (280–351) | 62.5 (62.5–62.6) | 101% |

Noise floor: the reference against itself spreads up to 0.3% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 645 to 2040 MHz, at most 75 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle / vllm/cuda = 100% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle / vllm/cuda = 101% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 27/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle 27/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle 31/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 24/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle 23/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle 25/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
