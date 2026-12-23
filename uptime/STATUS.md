# nanoserve public endpoint status

Endpoint: `https://nanoserve.tail0904da.ts.net`. Probed from a GitHub runner every 15 minutes (`.github/workflows/uptime.yml`); a probe is up when `/healthz` answers 200 within 20 s. Skipped schedules count as neither up nor down.

The endpoint runs on a laptop (a MacBook), not always-on hardware, and is down while the laptop sleeps. No availability is claimed beyond the measured figures below.

**Current: up at 2026-12-23 05:18 UTC**

![90-day uptime](status.svg)

| window | probes | uptime | outages | longest outage | largest probe gap |
|---|---|---|---|---|---|
| 24 hours | 103 | 33.010% | 5 | 650 min | 15 min |
| 7 days | 728 | 52.885% | 26 | 764 min | 30 min |
| 30 days | 1891 | 57.906% | 105 | 764 min | 907 min |
| 90 days | 1891 | 57.906% | 105 | 764 min | 907 min |

## By the host's state

| window | host awake: probes | up | awake-only uptime | host asleep: probes | up | host state unknown |
|---|---|---|---|---|---|---|
| 24 hours | 0 | 0 | - | 0 | 0 | 103 |
| 7 days | 0 | 0 | - | 0 | 0 | 728 |
| 30 days | 391 | 382 | 97.698% | 321 | 70 | 1179 |
| 90 days | 391 | 382 | 97.698% | 321 | 70 | 1179 |

Host state comes from the Mac's `pmset -g log`, exported 2026-12-13 03:54 UTC and covering 2026-12-06 04:04 UTC onward. A probe within 90 s of a sleep interval counts as host-asleep; probes outside the record are unknown, not awake.

Record: 1891 probes over 19.3 days since 2026-12-03 22:46 UTC.
