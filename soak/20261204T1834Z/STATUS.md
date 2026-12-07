# nanoserve public endpoint: soak status

Endpoint: https://nanoserve.tail0904da.ts.net. Scripted load from GitHub Actions runners (`.github/workflows/soak.yml`, `bench/soak.py`). Generated from the leg CSVs in this directory; regenerated at the end of every leg.

- Window: 2026-12-04T18:34:58Z to 2026-12-07T20:45:15Z, 13 legs.
- Covered: 74.17 h of the 72 h target (0 gaps longer than 5 min, unmeasured).

| | requests | ok | availability | p50 | p99 |
|---|---|---|---|---|---|
| chat (time to first token) | 12587 | 9508 | 75.538% | 0.27 s | 7.81 s |
| chat (total) | | | | 1.02 s | 10.46 s |
| health | 4314 | 3134 | 72.647% | 0.13 s | 2.56 s |

Rate-limit bursts: 39, 24 drew a 429, 39 saw a 5xx or a connection error. Codes: {'0': 450, '200': 197, '429': 241, '502': 2, '503': 280}.

## Failures (4259, last 20 shown)

| utc | leg | kind | code | error |
|---|---|---|---|---|
| 2026-12-07T19:52:55Z | 13 | health | 0 | URLError |
| 2026-12-07T19:53:26Z | 13 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T19:53:56Z | 13 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T19:54:16Z | 13 | health | 0 | URLError |
| 2026-12-07T19:54:46Z | 13 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T19:55:16Z | 13 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T19:55:36Z | 13 | health | 0 | URLError |
| 2026-12-07T19:56:06Z | 13 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T19:58:13Z | 13 | chat | 200 | TimeoutError: The read operation timed out |
| 2026-12-07T19:58:33Z | 13 | health | 0 | URLError |
| 2026-12-07T19:59:03Z | 13 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T19:59:33Z | 13 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T19:59:53Z | 13 | health | 0 | URLError |
| 2026-12-07T20:00:23Z | 13 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T20:00:53Z | 13 | health | 0 | URLError |
| 2026-12-07T20:01:23Z | 13 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T20:01:53Z | 13 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T20:02:13Z | 13 | health | 0 | URLError |
| 2026-12-07T20:02:43Z | 13 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T20:03:13Z | 13 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
