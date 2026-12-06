# nanoserve public endpoint: soak status

Endpoint: https://nanoserve.tail0904da.ts.net. Scripted load from GitHub Actions runners (`.github/workflows/soak.yml`, `bench/soak.py`). Generated from the leg CSVs in this directory; regenerated at the end of every leg.

- Window: 2026-12-04T18:34:58Z to 2026-12-06T21:56:35Z, 9 legs.
- Covered: 51.36 h of the 72 h target (0 gaps longer than 5 min, unmeasured).

| | requests | ok | availability | p50 | p99 |
|---|---|---|---|---|---|
| chat (time to first token) | 8669 | 6428 | 74.149% | 0.26 s | 3.28 s |
| chat (total) | | | | 1.00 s | 7.95 s |
| health | 2978 | 2112 | 70.92% | 0.14 s | 5.40 s |

Rate-limit bursts: 27, 18 drew a 429, 27 saw a 5xx or a connection error. Codes: {'0': 270, '200': 149, '429': 181, '502': 2, '503': 208}.

## Failures (3107, last 20 shown)

| utc | leg | kind | code | error |
|---|---|---|---|---|
| 2026-12-06T19:50:53Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-06T19:51:22Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-06T19:51:24Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-06T19:51:34Z | 9 | health | 0 | URLError |
| 2026-12-06T19:51:58Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-06T19:52:34Z | 9 | health | 0 | URLError |
| 2026-12-06T19:52:41Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-06T19:52:43Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-06T19:52:55Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-06T19:52:56Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-06T19:53:34Z | 9 | health | 0 | URLError |
| 2026-12-06T19:54:00Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-06T19:54:17Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-06T19:54:20Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-06T19:54:21Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-06T19:54:34Z | 9 | health | 0 | URLError |
| 2026-12-06T21:55:15Z | 9 | chat | 200 | TimeoutError: The read operation timed out |
| 2026-12-06T21:55:35Z | 9 | health | 0 | URLError |
| 2026-12-06T21:56:05Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-06T21:56:35Z | 9 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
