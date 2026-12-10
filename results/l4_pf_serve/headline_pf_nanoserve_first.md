| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 134.8 (134.1–135.2) | 212 (182–272) | 218 (190–275) | 58.3 (58.2–58.3) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 133.1 (132.9–133.2) | 189 (180–204) | 196 (184–211) | 59.1 (59.1–59.1) | 99% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 133.0 (132.6–133.2) | 246 (239–261) | 263 (242–304) | 58.6 (58.6–58.7) | 99% |
| 32 | vllm/cuda | 479.0 (472.4–483.0) | 276 (242–315) | 440 (314–684) | 64.4 (64.3–64.6) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 483.2 (481.0–484.6) | 362 (358–364) | 423 (370–513) | 63.7 (63.6–63.7) | 101% (within noise) |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 482.7 (481.0–484.7) | 424 (416–440) | 503 (440–562) | 63.2 (63.1–63.2) | 101% (within noise) |

Noise floor: the reference against itself spreads up to 2.2% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 810 to 2040 MHz, at most 82 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix+prefill_first / vllm/cuda = 99% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix+prefill_first / vllm/cuda = 101% (within noise) of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs nanoserve/paged_fused_graph_compiled+prefix 23/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs vllm/cuda 25/32; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 24/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs nanoserve/paged_fused_graph_compiled+prefix 23/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first vs vllm/cuda 23/32; nanoserve/paged_fused_graph_compiled+prefix vs vllm/cuda 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
