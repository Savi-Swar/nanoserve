# nanoserve public endpoint status

Endpoint: `https://nanoserve.tail0904da.ts.net`. Probed from a GitHub runner every 15 minutes (`.github/workflows/uptime.yml`); a probe is up when `/healthz` answers 200 within 20 s. Skipped schedules count as neither up nor down.

The endpoint runs on a laptop (a MacBook), not always-on hardware, and is down while the laptop sleeps. No availability is claimed beyond the measured figures below.

**Current: DOWN at 2026-12-28 12:17 UTC**

![90-day uptime](status.svg)

| window | probes | uptime | outages | longest outage | largest probe gap |
|---|---|---|---|---|---|
| 24 hours | 105 | 18.095% | 3 | 798 min | 15 min |
| 7 days | 729 | 75.171% | 13 | 798 min | 15 min |
| 30 days | 2443 | 63.856% | 109 | 798 min | 907 min |
| 90 days | 2443 | 63.856% | 109 | 798 min | 907 min |

## By the host's state

| window | host awake: probes | up | awake-only uptime | host asleep: probes | up | host state unknown |
|---|---|---|---|---|---|---|
| 24 hours | 0 | 0 | - | 0 | 0 | 105 |
| 7 days | 0 | 0 | - | 0 | 0 | 729 |
| 30 days | 391 | 382 | 97.698% | 321 | 70 | 1731 |
| 90 days | 391 | 382 | 97.698% | 321 | 70 | 1731 |

Host state comes from the Mac's `pmset -g log`, exported 2026-12-13 03:54 UTC and covering 2026-12-06 04:04 UTC onward. A probe within 90 s of a sleep interval counts as host-asleep; probes outside the record are unknown, not awake.

Record: 2443 probes over 24.6 days since 2026-12-03 22:46 UTC.
