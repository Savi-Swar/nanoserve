| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 135.1 (134.3–135.6) | 210 (179–270) | 220 (190–276) | 58.1 (58.1–58.1) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle | 134.1 (133.8–134.3) | 187 (180–199) | 205 (185–244) | 58.6 (58.6–58.6) | 99% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle | 133.9 (133.0–134.4) | 182 (174–194) | 238 (181–349) | 58.6 (58.6–58.6) | 99% (within noise) |
| 32 | vllm/cuda | 480.3 (473.7–483.9) | 267 (231–300) | 441 (305–674) | 64.3 (64.2–64.4) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle | 487.6 (485.7–488.9) | 355 (347–363) | 400 (359–473) | 63.2 (63.1–63.2) | 102% |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle | 491.1 (488.2–492.9) | 288 (274–301) | 344 (285–446) | 63.2 (63.1–63.2) | 102% |

Noise floor: the reference against itself spreads up to 2.1% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 780 to 2040 MHz, at most 82 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle / vllm/cuda = 99% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle / vllm/cuda = 102% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle 26/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle 24/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle 24/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle 23/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle 23/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
