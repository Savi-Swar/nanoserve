# nanoserve public endpoint status

Endpoint: `https://nanoserve.tail0904da.ts.net`. Probed from a GitHub runner every 15 minutes (`.github/workflows/uptime.yml`); a probe is up when `/healthz` answers 200 within 20 s. Skipped schedules count as neither up nor down.

The endpoint runs on a laptop (a MacBook), not always-on hardware, and is down while the laptop sleeps. No availability is claimed beyond the measured figures below.

**Current: DOWN at 2026-12-13 19:27 UTC**

![90-day uptime](status.svg)

| window | probes | uptime | outages | longest outage | largest probe gap |
|---|---|---|---|---|---|
| 24 hours | 103 | 66.990% | 6 | 197 min | 15 min |
| 7 days | 712 | 63.483% | 47 | 350 min | 15 min |
| 30 days | 921 | 63.952% | 59 | 545 min | 907 min |
| 90 days | 921 | 63.952% | 59 | 545 min | 907 min |

## By the host's state

| window | host awake: probes | up | awake-only uptime | host asleep: probes | up | host state unknown |
|---|---|---|---|---|---|---|
| 24 hours | 11 | 9 | 81.818% | 26 | 0 | 66 |
| 7 days | 365 | 356 | 97.534% | 281 | 36 | 66 |
| 30 days | 391 | 382 | 97.698% | 321 | 70 | 209 |
| 90 days | 391 | 382 | 97.698% | 321 | 70 | 209 |

Host state comes from the Mac's `pmset -g log`, exported 2026-12-13 03:54 UTC and covering 2026-12-06 04:04 UTC onward. A probe within 90 s of a sleep interval counts as host-asleep; probes outside the record are unknown, not awake.

Record: 921 probes over 9.9 days since 2026-12-03 22:46 UTC.
