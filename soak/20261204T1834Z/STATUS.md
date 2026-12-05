# nanoserve public endpoint: soak status

Endpoint: https://nanoserve.tail0904da.ts.net. Scripted load from GitHub Actions runners (`.github/workflows/soak.yml`, `bench/soak.py`). Generated from the leg CSVs in this directory; regenerated at the end of every leg.

- Window: 2026-12-04T18:34:58Z to 2026-12-05T11:41:55Z, 3 legs.
- Covered: 17.12 h of the 72 h target (0 gaps longer than 5 min, unmeasured).

| | requests | ok | availability | p50 | p99 |
|---|---|---|---|---|---|
| chat (time to first token) | 2701 | 1110 | 41.096% | 0.30 s | 19.21 s |
| chat (total) | | | | 1.02 s | 26.84 s |
| health | 964 | 363 | 37.656% | 0.18 s | 15.14 s |

Rate-limit bursts: 9, 3 drew a 429, 9 saw a 5xx or a connection error. Codes: {'0': 180, '200': 25, '429': 31, '503': 34}.

## Failures (2192, last 20 shown)

| utc | leg | kind | code | error |
|---|---|---|---|---|
| 2026-12-05T11:32:50Z | 3 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T11:33:09Z | 3 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T11:33:16Z | 3 | health | 0 | URLError |
| 2026-12-05T11:34:02Z | 3 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T11:34:16Z | 3 | health | 0 | URLError |
| 2026-12-05T11:34:18Z | 3 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T11:35:16Z | 3 | health | 0 | URLError |
| 2026-12-05T11:35:18Z | 3 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T11:35:34Z | 3 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T11:36:36Z | 3 | health | 0 | URLError |
| 2026-12-05T11:37:45Z | 3 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T11:38:05Z | 3 | health | 0 | URLError |
| 2026-12-05T11:38:36Z | 3 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T11:39:14Z | 3 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T11:39:34Z | 3 | health | 0 | URLError |
| 2026-12-05T11:40:04Z | 3 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T11:40:34Z | 3 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T11:40:54Z | 3 | health | 0 | URLError |
| 2026-12-05T11:41:25Z | 3 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T11:41:55Z | 3 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
