# nanoserve public endpoint: soak status

Endpoint: https://nanoserve.tail0904da.ts.net. Scripted load from GitHub Actions runners (`.github/workflows/soak.yml`, `bench/soak.py`). Generated from the leg CSVs in this directory; regenerated at the end of every leg.

- Window: 2026-12-04T18:34:58Z to 2026-12-06T04:48:20Z, 6 legs.
- Covered: 34.22 h of the 72 h target (0 gaps longer than 5 min, unmeasured).

| | requests | ok | availability | p50 | p99 |
|---|---|---|---|---|---|
| chat (time to first token) | 5588 | 3561 | 63.726% | 0.24 s | 11.21 s |
| chat (total) | | | | 0.97 s | 16.25 s |
| health | 1963 | 1184 | 60.316% | 0.13 s | 14.36 s |

Rate-limit bursts: 18, 10 drew a 429, 18 saw a 5xx or a connection error. Codes: {'0': 240, '200': 82, '429': 101, '502': 1, '503': 116}.

## Failures (2806, last 20 shown)

| utc | leg | kind | code | error |
|---|---|---|---|---|
| 2026-12-05T19:14:45Z | 5 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T19:15:15Z | 5 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T19:15:35Z | 5 | health | 0 | URLError |
| 2026-12-05T19:16:05Z | 5 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T19:16:35Z | 5 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T19:16:55Z | 5 | health | 0 | URLError |
| 2026-12-05T19:17:25Z | 5 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T19:17:55Z | 5 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T19:18:15Z | 5 | health | 0 | URLError |
| 2026-12-05T19:18:45Z | 5 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T19:19:15Z | 5 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T19:19:35Z | 5 | health | 0 | URLError |
| 2026-12-05T19:20:05Z | 5 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T19:21:41Z | 5 | health | 0 | URLError |
| 2026-12-05T19:22:11Z | 5 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T19:22:41Z | 5 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T19:23:02Z | 5 | health | 0 | URLError |
| 2026-12-05T19:23:32Z | 5 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T19:24:02Z | 5 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T19:24:22Z | 5 | health | 0 | URLError |
