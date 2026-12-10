| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 136.2 (136.2–136.3) | 181 (180–181) | 188 (187–189) | 57.8 (57.8–57.8) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle | 135.5 (135.5–135.6) | 160 (160–161) | 166 (163–167) | 58.2 (58.2–58.2) | 100% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle | 135.5 (135.5–135.6) | 162 (161–164) | 169 (166–173) | 58.2 (58.2–58.2) | 99% |
| 32 | vllm/cuda | 491.8 (490.9–493.1) | 283 (281–285) | 327 (296–366) | 63.1 (63.1–63.2) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle | 497.1 (494.6–498.6) | 266 (258–276) | 322 (282–399) | 62.6 (62.5–62.6) | 101% |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle | 496.2 (495.5–496.8) | 301 (291–308) | 315 (304–320) | 62.6 (62.5–62.6) | 101% |

Noise floor: the reference against itself spreads up to 0.5% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 585 to 2040 MHz, at most 81 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle / vllm/cuda = 100% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle / vllm/cuda = 101% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle 32/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle vs vllm/cuda 26/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle vs vllm/cuda 26/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle 27/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+packed_per_prompt+skip_idle vs vllm/cuda 22/32; nanoserve/paged_fused_graph_compiled+prefix+prefill_first+skip_idle vs vllm/cuda 22/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
