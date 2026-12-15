| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | vs reference |
|---|---|---|---|---|---|---|
| 1 | vllm/cuda | 46.8 (42.9–54.4) | 40 (39–41) | 42 (40–46) | 21.6 (18.0–23.6) | reference |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill | 48.7 (44.5–55.1) | 52 (51–52) | 56 (54–58) | 20.5 (17.7–22.5) | 104% (within noise) |
| 1 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 49.9 (45.9–54.0) | 33 (32–34) | 35 (35–36) | 19.9 (18.1–21.7) | 107% (within noise) |
| 8 | vllm/cuda | 475.4 (470.3–480.9) | 65 (64–67) | 97 (82–112) | 16.4 (16.2–16.6) | reference |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill | 459.7 (456.9–462.7) | 108 (106–109) | 115 (113–118) | 16.7 (16.5–16.8) | 97% |
| 8 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 465.8 (462.9–468.7) | 71 (69–72) | 99 (90–106) | 16.7 (16.5–16.8) | 98% |
| 32 | vllm/cuda | 1303.7 (1280.4–1326.7) | 159 (156–162) | 181 (172–191) | 23.4 (23.0–23.9) | reference |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill | 1255.8 (1214.4–1284.6) | 235 (208–286) | 320 (226–498) | 23.6 (23.4–23.8) | 96% (within noise) |
| 32 | nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle | 1291.7 (1281.0–1301.4) | 175 (168–183) | 209 (197–223) | 23.5 (23.3–23.6) | 99% (within noise) |

Noise floor: the reference against itself spreads up to 24.4% of its mean tokens/s across 3 runs (worst cell: concurrency 1). A ratio is marked "within noise" when the two servers' min–max ranges overlap.
Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (27 sampled): SM clock 405 to 1470 MHz, at most 84 C; a throttle reason other than idle in 27 run(s): sw_power_cap.
Best against best, concurrency 1: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 107% (within noise) of mean tokens/s.
Best against best, concurrency 8: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 98% of mean tokens/s.
Best against best, concurrency 32: nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle / vllm/cuda = 99% (within noise) of mean tokens/s.
Output agreement, concurrency 1 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 7/8; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill vs vllm/cuda 7/8; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs vllm/cuda 6/8.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 26/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill vs vllm/cuda 26/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs vllm/cuda 27/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill vs nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle 23/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle+eagerprefill vs vllm/cuda 22/32; nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle vs vllm/cuda 22/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
