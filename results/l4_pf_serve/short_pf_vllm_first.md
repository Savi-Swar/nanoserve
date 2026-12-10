| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 8 | vllm/cuda | 136.2 (136.1–136.2) | 181 (180–181) | 187 (187–187) | 57.8 (57.8–57.8) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefix | 134.4 (134.3–134.5) | 221 (218–222) | 226 (225–230) | 58.2 (58.2–58.3) | 99% |
| 8 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 134.4 (134.3–134.5) | 161 (158–163) | 168 (167–170) | 58.7 (58.7–58.7) | 99% |
| 32 | vllm/cuda | 491.0 (490.3–492.0) | 270 (250–283) | 321 (295–343) | 63.3 (63.2–63.5) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefix | 492.3 (492.1–492.4) | 363 (361–365) | 379 (378–381) | 62.6 (62.6–62.6) | 100% |
| 32 | nanoserve/paged_fused_graph_compiled+prefix+prefill_first | 492.2 (491.1–492.8) | 303 (287–315) | 323 (315–337) | 63.1 (63.0–63.1) | 100% (within noise) |

Noise floor: the reference against itself spreads up to 0.3% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (18 sampled): SM clock 825 to 2040 MHz, at most 81 C; a throttle reason other than idle in 18 run(s): sw_power_cap.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 99% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefix / vllm/cuda = 100% of mean tokens/s.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 26/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 28/32; nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 28/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix 21/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 21/32; nanoserve/paged_fused_graph_compiled+prefix vs nanoserve/paged_fused_graph_compiled+prefix+prefill_first 25/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
