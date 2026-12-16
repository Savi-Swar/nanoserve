| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms |
|---|---|---|---|---|---|
| 8 | nanoserve/paged_fused | 123.0 (122.8–123.1) | 223 (222–225) | 229 (229–230) | 63.8 (63.7–63.9) |
| 8 | nanoserve/paged_fused+tp2 | 129.0 (126.1–131.2) | 197 (193–204) | 208 (202–212) | 60.9 (60.0–62.3) |
| 32 | nanoserve/paged_fused | 435.6 (434.9–436.4) | 374 (371–377) | 386 (385–389) | 71.0 (70.9–71.2) |
| 32 | nanoserve/paged_fused+tp2 | 475.0 (468.1–479.6) | 298 (296–302) | 309 (305–315) | 65.8 (65.3–66.6) |

Machine state unknown: every run read a 1-minute load average of 0 and 0 MB available, which is what a sandbox that hides them reports, so these files do not show the machine was quiet.
GPU during the runs (12 sampled): SM clock 1395 to 2040 MHz, at most 70 C; a throttle reason other than idle in 12 run(s): sw_power_cap.
Output agreement, concurrency 8 (prompts with identical text in every run): nanoserve/paged_fused vs nanoserve/paged_fused+tp2 24/32.
Output agreement, concurrency 32 (prompts with identical text in every run): nanoserve/paged_fused vs nanoserve/paged_fused+tp2 27/32.
Token-count check passed: every run generated max_tokens=128 per request on every server.
