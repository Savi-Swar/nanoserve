| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 68.2 (68.1–68.3) | 27 (26–28) | 33 (31–35) | 14.5 (14.5–14.5) | reference |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 66.2 (66.1–66.3) | 40 (40–40) | 43 (42–45) | 14.9 (14.9–14.9) | 97% |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused | 65.4 (65.3–65.4) | 40 (39–40) | 41 (41–42) | 15.1 (15.1–15.1) | 96% |
| 8 | vllm/cuda | 506.1 (505.3–507.0) | 50 (48–53) | 77 (70–84) | 15.5 (15.5–15.5) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 490.6 (489.8–491.2) | 81 (80–82) | 108 (99–119) | 15.7 (15.7–15.7) | 97% |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused | 452.8 (452.4–453.4) | 83 (83–83) | 98 (87–105) | 17.1 (17.0–17.1) | 89% |
| 32 | vllm/cuda | 1442.3 (1442.0–1442.7) | 113 (94–134) | 160 (156–162) | 21.3 (21.2–21.3) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 1389.0 (1388.6–1389.3) | 160 (154–163) | 215 (211–222) | 21.7 (21.7–21.7) | 96% |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused | 1309.5 (1307.9–1311.1) | 162 (159–163) | 208 (205–214) | 23.2 (23.1–23.2) | 91% |

Noise floor: the reference against itself spreads up to 0.3% of its mean tokens/s across 3 runs (worst cell: concurrency 8). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (27 sampled): SM clock 585 to 1560 MHz, at most 40 C; a throttle reason other than idle in 27 run(s): sw_power_cap.
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 97% of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 97% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 96% of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 7/8; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused 7/8; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused 8/8.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 24/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused 26/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused 25/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 20/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused 24/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+unfused 22/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
