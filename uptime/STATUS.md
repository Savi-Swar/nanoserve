# nanoserve public endpoint status

Endpoint: `https://nanoserve.tail0904da.ts.net`. Probed from a GitHub runner every 15 minutes (`.github/workflows/uptime.yml`); a probe is up when `/healthz` answers 200 within 20 s. Skipped schedules count as neither up nor down.

The endpoint runs on a laptop (a MacBook), not always-on hardware, and is down while the laptop sleeps. No availability is claimed beyond the measured figures below.

**Current: DOWN at 2026-12-18 00:38 UTC**

![90-day uptime](status.svg)

| window | probes | uptime | outages | longest outage | largest probe gap |
|---|---|---|---|---|---|
| 24 hours | 105 | 60.000% | 5 | 242 min | 15 min |
| 7 days | 714 | 53.641% | 48 | 350 min | 15 min |
| 30 days | 1351 | 62.102% | 86 | 545 min | 907 min |
| 90 days | 1351 | 62.102% | 86 | 545 min | 907 min |

## By the host's state

| window | host awake: probes | up | awake-only uptime | host asleep: probes | up | host state unknown |
|---|---|---|---|---|---|---|
| 24 hours | 0 | 0 | - | 0 | 0 | 105 |
| 7 days | 58 | 56 | 96.552% | 160 | 17 | 496 |
| 30 days | 391 | 382 | 97.698% | 321 | 70 | 639 |
| 90 days | 391 | 382 | 97.698% | 321 | 70 | 639 |

Host state comes from the Mac's `pmset -g log`, exported 2026-12-13 03:54 UTC and covering 2026-12-06 04:04 UTC onward. A probe within 90 s of a sleep interval counts as host-asleep; probes outside the record are unknown, not awake.

Record: 1351 probes over 14.1 days since 2026-12-03 22:46 UTC.
