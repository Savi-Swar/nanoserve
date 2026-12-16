| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused | 123.4 (123.4–123.5) | 223 (222–224) | 231 (225–238) | 63.6 (63.5–63.6) |
| 8 | nanoserve/paged_fused+tp2 | 132.5 (131.2–133.5) | 193 (188–203) | 202 (193–210) | 59.5 (59.1–60.0) |
| 32 | nanoserve/paged_fused | 437.7 (437.2–438.1) | 385 (380–391) | 400 (393–410) | 70.6 (70.5–70.6) |
| 32 | nanoserve/paged_fused+tp2 | 481.8 (479.1–484.3) | 293 (288–299) | 308 (298–326) | 64.8 (64.6–65.4) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 1005 to 2040 MHz, at most 82 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused vs nanoserve/paged_fused+tp2 25/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused vs nanoserve/paged_fused+tp2 25/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
