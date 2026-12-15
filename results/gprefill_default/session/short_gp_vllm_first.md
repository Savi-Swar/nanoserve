| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 49.6 (44.3–53.7) | 39 (38–40) | 42 (41–43) | 20.1 (18.3–22.7) | reference |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 49.6 (44.7–55.8) | 33 (31–34) | 36 (35–36) | 20.2 (17.5–22.5) | 100% (within noise) |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill | 50.9 (49.3–52.1) | 52 (51–53) | 58 (56–59) | 19.3 (18.7–19.9) | 103% (within noise) |
| 8 | vllm/cuda | 473.6 (472.0–475.3) | 67 (64–70) | 96 (86–105) | 16.4 (16.4–16.5) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 465.7 (462.7–470.3) | 72 (71–72) | 100 (99–101) | 16.7 (16.5–16.8) | 98% |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill | 459.2 (451.7–465.9) | 110 (109–112) | 117 (115–119) | 16.7 (16.4–16.9) | 97% |
| 32 | vllm/cuda | 1294.4 (1284.4–1311.2) | 155 (153–157) | 191 (173–204) | 23.6 (23.3–23.9) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 1301.1 (1290.9–1307.6) | 168 (167–170) | 206 (197–222) | 23.3 (23.2–23.7) | 101% (within noise) |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill | 1265.0 (1235.0–1290.5) | 217 (181–270) | 325 (219–520) | 23.5 (23.3–23.9) | 98% (within noise) |

Noise floor: the reference against itself spreads up to 18.8% of its mean tokens/s across 3 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (27 sampled): SM clock 435 to 1515 MHz, at most 84 C; a throttle reason other than idle in 27 run(s): sw_power_cap.
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill / vllm/cuda = 103% (within noise) of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 98% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 101% (within noise) of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 6/8; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill 7/8; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill 7/8.
Output agreement, concurrency 8 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 27/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill 25/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill 27/32.
Output agreement, concurrency 32 (prompts with identical text in every run): vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 24/32; vllm/cuda vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill 22/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill 25/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
