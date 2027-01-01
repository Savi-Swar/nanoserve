# nanoserve public endpoint status

Endpoint: `https://nanoserve.tail0904da.ts.net`. Probed from a GitHub runner every 15 minutes (`.github/workflows/uptime.yml`); a probe is up when `/healthz` answers 200 within 20 s. Skipped schedules count as neither up nor down.

The endpoint runs on a laptop (a MacBook), not always-on hardware, and is down while the laptop sleeps. No availability is claimed beyond the measured figures below.

**Current: DOWN at 2027-01-01 09:11 UTC**

![90-day uptime](status.svg)

| window | probes | uptime | outages | longest outage | largest probe gap |
|---|---|---|---|---|---|
| 24 hours | 103 | 58.252% | 4 | 302 min | 15 min |
| 7 days | 726 | 77.410% | 12 | 798 min | 31 min |
| 30 days | 2842 | 66.221% | 117 | 798 min | 907 min |
| 90 days | 2842 | 66.221% | 117 | 798 min | 907 min |

## By the host's state

| window | host awake: probes | up | awake-only uptime | host asleep: probes | up | host state unknown |
|---|---|---|---|---|---|---|
| 24 hours | 0 | 0 | - | 0 | 0 | 103 |
| 7 days | 0 | 0 | - | 0 | 0 | 726 |
| 30 days | 391 | 382 | 97.698% | 321 | 70 | 2130 |
| 90 days | 391 | 382 | 97.698% | 321 | 70 | 2130 |

Host state comes from the Mac's `pmset -g log`, exported 2026-12-13 03:54 UTC and covering 2026-12-06 04:04 UTC onward. A probe within 90 s of a sleep interval counts as host-asleep; probes outside the record are unknown, not awake.

Record: 2842 probes over 28.4 days since 2026-12-03 22:46 UTC.
