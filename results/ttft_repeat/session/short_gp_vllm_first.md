| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 68.9 (68.6–69.0) | 27 (27–28) | 32 (31–33) | 14.4 (14.3–14.4) | reference |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 67.5 (67.5–67.5) | 26 (26–26) | 33 (33–33) | 14.7 (14.7–14.7) | 98% |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill | 67.0 (67.0–67.1) | 40 (39–40) | 44 (41–46) | 14.7 (14.7–14.7) | 97% |
| 8 | vllm/cuda | 510.6 (510.4–510.7) | 47 (47–47) | 73 (70–78) | 15.3 (15.3–15.3) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 497.2 (496.8–498.0) | 64 (63–64) | 99 (95–105) | 15.6 (15.6–15.6) | 97% |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill | 494.8 (494.4–495.0) | 81 (81–82) | 92 (88–99) | 15.6 (15.6–15.6) | 97% |
| 32 | vllm/cuda | 1459.2 (1450.5–1464.6) | 120 (105–129) | 183 (160–214) | 20.9 (20.9–21.0) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 1415.5 (1413.0–1418.1) | 135 (131–139) | 196 (192–202) | 21.5 (21.5–21.5) | 97% |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill | 1389.7 (1352.4–1409.7) | 181 (156–221) | 277 (192–436) | 21.5 (21.5–21.5) | 95% |

Noise floor: the reference against itself spreads up to 1.0% of its mean tokens/s across 3 runs (worst cell: concurrency 32). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (27 sampled): SM clock 585 to 1515 MHz, at most 42 C; a throttle reason other than idle in 27 run(s): sw_power_cap.
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 98% of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 97% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 97% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 6/8; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill 7/8; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill 7/8.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 27/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill 26/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill 27/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 24/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill 21/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
