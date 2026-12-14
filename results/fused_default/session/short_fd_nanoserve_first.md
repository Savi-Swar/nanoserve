| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 68.2 (68.1–68.2) | 26 (26–26) | 36 (31–42) | 14.5 (14.5–14.5) | reference |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused | 65.4 (65.4–65.4) | 39 (39–39) | 41 (41–42) | 15.0 (15.0–15.1) | 96% |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 66.3 (66.3–66.4) | 39 (39–39) | 41 (41–41) | 14.9 (14.9–14.9) | 97% |
| 8 | vllm/cuda | 504.7 (503.8–506.0) | 54 (47–58) | 84 (83–84) | 15.5 (15.5–15.5) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused | 453.5 (453.2–454.0) | 81 (81–81) | 101 (94–107) | 17.0 (17.0–17.1) | 90% |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 491.7 (491.1–492.3) | 80 (79–80) | 93 (88–101) | 15.7 (15.7–15.7) | 97% |
| 32 | vllm/cuda | 1443.0 (1439.8–1446.0) | 126 (119–131) | 165 (161–170) | 21.2 (21.2–21.3) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused | 1312.2 (1310.5–1315.2) | 160 (153–166) | 200 (191–213) | 23.2 (23.1–23.2) | 91% |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 1374.1 (1344.3–1389.6) | 176 (159–209) | 272 (201–409) | 21.8 (21.7–21.8) | 95% |

Noise floor: the reference against itself spreads up to 0.4% of its mean tokens/s across 3 runs (worst cell: concurrency 8). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (27 sampled): SM clock 585 to 1500 MHz, at most 39 C; a throttle reason other than idle in 27 run(s): sw_power_cap.
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 97% of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 97% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 95% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 8/8; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused vs vllm/cuda 7/8; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs vllm/cuda 7/8.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 27/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused vs vllm/cuda 27/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs vllm/cuda 27/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 22/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused vs vllm/cuda 23/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs vllm/cuda 21/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
