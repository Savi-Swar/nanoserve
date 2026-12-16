| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused+tp2 | 129.0 (127.8–130.8) | 195 (194–197) | 209 (198–222) | 61.0 (60.0–61.6) |
| 8 | nanoserve/paged_fused | 122.9 (122.7–123.0) | 224 (223–226) | 230 (227–232) | 63.9 (63.7–64.0) |
| 32 | nanoserve/paged_fused+tp2 | 485.2 (477.8–493.4) | 293 (291–296) | 304 (301–306) | 64.4 (63.0–65.6) |
| 32 | nanoserve/paged_fused | 436.2 (435.4–436.7) | 373 (367–378) | 391 (387–395) | 70.9 (70.8–71.1) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 780 to 2040 MHz, at most 70 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused+tp2 vs nanoserve/paged_fused 27/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused+tp2 vs nanoserve/paged_fused 23/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
