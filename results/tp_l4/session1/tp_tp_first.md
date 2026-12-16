| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused+tp2 | 129.8 (128.8–130.7) | 195 (194–195) | 225 (205–257) | 60.6 (60.3–61.0) |
| 8 | nanoserve/paged_fused | 122.9 (122.3–123.2) | 223 (222–225) | 232 (225–244) | 63.7 (63.7–63.9) |
| 32 | nanoserve/paged_fused+tp2 | 484.9 (461.6–500.2) | 287 (286–289) | 297 (295–299) | 64.5 (62.2–68.1) |
| 32 | nanoserve/paged_fused | 437.5 (437.1–438.1) | 376 (372–382) | 391 (387–394) | 70.7 (70.6–70.8) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 945 to 2040 MHz, at most 82 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused+tp2 vs nanoserve/paged_fused 24/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused+tp2 vs nanoserve/paged_fused 25/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
