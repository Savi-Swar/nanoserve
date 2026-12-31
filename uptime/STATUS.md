# nanoserve public endpoint status

Endpoint: `https://nanoserve.tail0904da.ts.net`. Probed from a GitHub runner every 15 minutes (`.github/workflows/uptime.yml`); a probe is up when `/healthz` answers 200 within 20 s. Skipped schedules count as neither up nor down.

The endpoint runs on a laptop (a MacBook), not always-on hardware, and is down while the laptop sleeps. No availability is claimed beyond the measured figures below.

**Current: up at 2026-12-31 23:38 UTC**

![90-day uptime](status.svg)

| window | probes | uptime | outages | longest outage | largest probe gap |
|---|---|---|---|---|---|
| 24 hours | 104 | 80.769% | 2 | 211 min | 15 min |
| 7 days | 727 | 80.605% | 10 | 798 min | 31 min |
| 30 days | 2801 | 66.548% | 115 | 798 min | 907 min |
| 90 days | 2801 | 66.548% | 115 | 798 min | 907 min |

## By the host's state

| window | host awake: probes | up | awake-only uptime | host asleep: probes | up | host state unknown |
|---|---|---|---|---|---|---|
| 24 hours | 0 | 0 | - | 0 | 0 | 104 |
| 7 days | 0 | 0 | - | 0 | 0 | 727 |
| 30 days | 391 | 382 | 97.698% | 321 | 70 | 2089 |
| 90 days | 391 | 382 | 97.698% | 321 | 70 | 2089 |

Host state comes from the Mac's `pmset -g log`, exported 2026-12-13 03:54 UTC and covering 2026-12-06 04:04 UTC onward. A probe within 90 s of a sleep interval counts as host-asleep; probes outside the record are unknown, not awake.

Record: 2801 probes over 28.0 days since 2026-12-03 22:46 UTC.
