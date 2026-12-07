# nanoserve public endpoint: soak status

Endpoint: https://nanoserve.tail0904da.ts.net. Scripted load from GitHub Actions runners (`.github/workflows/soak.yml`, `bench/soak.py`). Generated from the leg CSVs in this directory; regenerated at the end of every leg.

- Window: 2026-12-04T18:34:58Z to 2026-12-07T09:20:53Z, 11 legs.
- Covered: 62.77 h of the 72 h target (0 gaps longer than 5 min, unmeasured).

| | requests | ok | availability | p50 | p99 |
|---|---|---|---|---|---|
| chat (time to first token) | 10573 | 7724 | 73.054% | 0.27 s | 9.57 s |
| chat (total) | | | | 1.02 s | 11.87 s |
| health | 3642 | 2553 | 70.099% | 0.14 s | 5.40 s |

Rate-limit bursts: 33, 20 drew a 429, 33 saw a 5xx or a connection error. Codes: {'0': 390, '200': 165, '429': 201, '502': 2, '503': 232}.

## Failures (3938, last 20 shown)

| utc | leg | kind | code | error |
|---|---|---|---|---|
| 2026-12-07T03:52:55Z | 11 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T03:53:13Z | 11 | health | 0 | URLError |
| 2026-12-07T03:53:25Z | 11 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T03:53:33Z | 11 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T03:53:41Z | 11 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T06:10:39Z | 11 | health | 0 | URLError |
| 2026-12-07T06:11:09Z | 11 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T06:11:39Z | 11 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T06:11:59Z | 11 | health | 0 | URLError |
| 2026-12-07T06:12:29Z | 11 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T06:12:59Z | 11 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T06:13:19Z | 11 | health | 0 | URLError |
| 2026-12-07T06:13:58Z | 11 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T06:15:13Z | 11 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T06:15:33Z | 11 | health | 0 | URLError |
| 2026-12-07T06:16:03Z | 11 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T06:16:33Z | 11 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T06:16:53Z | 11 | health | 0 | URLError |
| 2026-12-07T06:17:23Z | 11 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T06:17:53Z | 11 | health | 0 | URLError |
