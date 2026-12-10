| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 135.0 (134.4–135.3) | 205 (173–261) | 216 (191–264) | 58.2 (58.1–58.2) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 133.1 (132.9–133.2) | 189 (182–203) | 194 (185–206) | 59.1 (59.1–59.1) | 99% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle | 134.0 (133.8–134.2) | 185 (181–194) | 206 (187–244) | 58.6 (58.6–58.6) | 99% |
| 32 | vllm/cuda | 481.0 (473.9–484.5) | 280 (258–311) | 427 (302–665) | 64.2 (64.2–64.3) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 483.3 (480.4–484.8) | 365 (354–383) | 409 (368–489) | 63.7 (63.7–63.7) | 100% (within noise) |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle | 486.8 (483.9–488.3) | 363 (353–379) | 408 (363–497) | 63.2 (63.2–63.2) | 101% (within noise) |

Noise floor: the reference against itself spreads up to 2.2% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 705 to 2040 MHz, at most 75 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle / vllm/cuda = 99% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle / vllm/cuda = 101% (within noise) of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 23/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle 23/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle 23/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 23/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle 22/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed+skip_idle 21/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
