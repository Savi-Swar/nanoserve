# nanoserve public endpoint: soak status

Endpoint: https://nanoserve.tail0904da.ts.net. Scripted load from GitHub Actions runners (`.github/workflows/soak.yml`, `bench/soak.py`). Generated from the leg CSVs in this directory; regenerated at the end of every leg.

- Window: 2026-12-04T18:34:58Z to 2026-12-06T10:31:04Z, 7 legs.
- Covered: 39.94 h of the 72 h target (0 gaps longer than 5 min, unmeasured).

| | requests | ok | availability | p50 | p99 |
|---|---|---|---|---|---|
| chat (time to first token) | 6624 | 4595 | 69.369% | 0.23 s | 7.26 s |
| chat (total) | | | | 0.97 s | 12.34 s |
| health | 2305 | 1526 | 66.204% | 0.12 s | 8.04 s |

Rate-limit bursts: 21, 13 drew a 429, 21 saw a 5xx or a connection error. Codes: {'0': 240, '200': 106, '429': 131, '502': 1, '503': 152}.

## Failures (2808, last 20 shown)

| utc | leg | kind | code | error |
|---|---|---|---|---|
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
| 2026-12-06T04:59:29Z | 7 | chat | 429 | retry-after=1 |
| 2026-12-06T08:59:38Z | 7 | chat | 429 | retry-after=1 |
