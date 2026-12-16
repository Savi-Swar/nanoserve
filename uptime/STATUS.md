# nanoserve public endpoint status

Endpoint: `https://nanoserve.tail0904da.ts.net`. Probed from a GitHub runner every 15 minutes (`.github/workflows/uptime.yml`); a probe is up when `/healthz` answers 200 within 20 s. Skipped schedules count as neither up nor down.

The endpoint runs on a laptop (a MacBook), not always-on hardware, and is down while the laptop sleeps. No availability is claimed beyond the measured figures below.

**Current: DOWN at 2026-12-16 18:44 UTC**

![90-day uptime](status.svg)

| window | probes | uptime | outages | longest outage | largest probe gap |
|---|---|---|---|---|---|
| 24 hours | 102 | 76.471% | 7 | 137 min | 15 min |
| 7 days | 708 | 56.356% | 50 | 350 min | 15 min |
| 30 days | 1221 | 61.916% | 81 | 545 min | 907 min |
| 90 days | 1221 | 61.916% | 81 | 545 min | 907 min |

## By the host's state

| window | host awake: probes | up | awake-only uptime | host asleep: probes | up | host state unknown |
|---|---|---|---|---|---|---|
| 24 hours | 0 | 0 | - | 0 | 0 | 102 |
| 7 days | 161 | 152 | 94.410% | 181 | 20 | 366 |
| 30 days | 391 | 382 | 97.698% | 321 | 70 | 509 |
| 90 days | 391 | 382 | 97.698% | 321 | 70 | 509 |

Host state comes from the Mac's `pmset -g log`, exported 2026-12-13 03:54 UTC and covering 2026-12-06 04:04 UTC onward. A probe within 90 s of a sleep interval counts as host-asleep; probes outside the record are unknown, not awake.

Record: 1221 probes over 12.8 days since 2026-12-03 22:46 UTC.
