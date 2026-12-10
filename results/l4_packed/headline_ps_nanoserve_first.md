| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 134.9 (134.2–135.3) | 210 (181–267) | 217 (190–270) | 58.2 (58.2–58.2) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle | 134.0 (133.8–134.2) | 188 (181–197) | 210 (186–244) | 58.6 (58.6–58.7) | 99% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 133.0 (132.8–133.1) | 188 (181–202) | 205 (187–217) | 59.1 (59.1–59.1) | 99% |
| 32 | vllm/cuda | 481.0 (474.1–484.5) | 280 (271–297) | 436 (317–671) | 64.2 (64.2–64.2) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle | 486.4 (483.3–488.3) | 371 (355–394) | 412 (365–496) | 63.2 (63.2–63.2) | 101% (within noise) |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 482.3 (479.0–484.2) | 370 (359–381) | 433 (376–536) | 63.7 (63.7–63.7) | 100% (within noise) |

Noise floor: the reference against itself spreads up to 2.2% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 690 to 2040 MHz, at most 76 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle / vllm/cuda = 99% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle / vllm/cuda = 101% (within noise) of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 20/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle vs vllm/cuda 22/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs vllm/cuda 26/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 21/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle vs vllm/cuda 22/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs vllm/cuda 24/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
