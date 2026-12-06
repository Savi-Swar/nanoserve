# nanoserve public endpoint: soak status

Endpoint: https://nanoserve.tail0904da.ts.net. Scripted load from GitHub Actions runners (`.github/workflows/soak.yml`, `bench/soak.py`). Generated from the leg CSVs in this directory; regenerated at the end of every leg.

- Window: 2026-12-04T18:34:58Z to 2026-12-06T16:13:41Z, 8 legs.
- Covered: 45.65 h of the 72 h target (0 gaps longer than 5 min, unmeasured).

| | requests | ok | availability | p50 | p99 |
|---|---|---|---|---|---|
| chat (time to first token) | 7707 | 5677 | 73.66% | 0.26 s | 5.40 s |
| chat (total) | | | | 1.00 s | 8.34 s |
| health | 2647 | 1868 | 70.57% | 0.14 s | 5.40 s |

Rate-limit bursts: 24, 16 drew a 429, 24 saw a 5xx or a connection error. Codes: {'0': 240, '200': 133, '429': 161, '502': 2, '503': 184}.

## Failures (2809, last 20 shown)

| utc | leg | kind | code | error |
|---|---|---|---|---|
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
| 2026-12-06T12:41:50Z | 8 | chat | 429 | retry-after=1 |
