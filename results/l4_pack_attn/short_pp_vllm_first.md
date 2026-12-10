| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 136.2 (136.1–136.2) | 181 (181–182) | 187 (187–187) | 57.8 (57.8–57.8) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle | 135.5 (135.5–135.6) | 162 (161–163) | 169 (167–170) | 58.2 (58.2–58.2) | 99% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle | 135.5 (135.4–135.6) | 163 (161–164) | 169 (168–170) | 58.2 (58.2–58.2) | 99% |
| 32 | vllm/cuda | 490.9 (490.1–491.8) | 291 (273–304) | 359 (337–369) | 63.1 (63.1–63.1) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle | 496.4 (495.9–496.9) | 293 (292–295) | 320 (307–337) | 62.6 (62.5–62.6) | 101% |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle | 497.3 (495.4–498.3) | 269 (264–277) | 311 (277–374) | 62.6 (62.5–62.6) | 101% |

Noise floor: the reference against itself spreads up to 0.3% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 675 to 2040 MHz, at most 81 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle / vllm/cuda = 99% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle / vllm/cuda = 101% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle 26/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle 27/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle 30/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle 24/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle 25/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle 27/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
