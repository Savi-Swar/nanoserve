# nanoserve public endpoint status

Endpoint: `https://nanoserve.tail0904da.ts.net`. Probed from a GitHub runner every 15 minutes (`.github/workflows/uptime.yml`); a probe is up when `/healthz` answers 200 within 20 s. Skipped schedules count as neither up nor down.

The endpoint runs on a laptop (a MacBook), not always-on hardware, and is down while the laptop sleeps. No availability is claimed beyond the measured figures below.

**Current: up at 2026-12-18 13:52 UTC**

![90-day uptime](status.svg)

| window | probes | uptime | outages | longest outage | largest probe gap |
|---|---|---|---|---|---|
| 24 hours | 104 | 34.615% | 4 | 433 min | 15 min |
| 7 days | 714 | 51.401% | 46 | 433 min | 15 min |
| 30 days | 1408 | 59.872% | 88 | 545 min | 907 min |
| 90 days | 1408 | 59.872% | 88 | 545 min | 907 min |

## By the host's state

| window | host awake: probes | up | awake-only uptime | host asleep: probes | up | host state unknown |
|---|---|---|---|---|---|---|
| 24 hours | 0 | 0 | - | 0 | 0 | 104 |
| 7 days | 43 | 41 | 95.349% | 118 | 12 | 553 |
| 30 days | 391 | 382 | 97.698% | 321 | 70 | 696 |
| 90 days | 391 | 382 | 97.698% | 321 | 70 | 696 |

Host state comes from the Mac's `pmset -g log`, exported 2026-12-13 03:54 UTC and covering 2026-12-06 04:04 UTC onward. A probe within 90 s of a sleep interval counts as host-asleep; probes outside the record are unknown, not awake.

Record: 1408 probes over 14.6 days since 2026-12-03 22:46 UTC.
