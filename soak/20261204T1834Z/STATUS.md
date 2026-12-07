# nanoserve public endpoint: soak status

Endpoint: https://nanoserve.tail0904da.ts.net. Scripted load from GitHub Actions runners (`.github/workflows/soak.yml`, `bench/soak.py`). Generated from the leg CSVs in this directory; regenerated at the end of every leg.

- Window: 2026-12-04T18:34:58Z to 2026-12-07T03:38:30Z, 10 legs.
- Covered: 57.06 h of the 72 h target (0 gaps longer than 5 min, unmeasured).

| | requests | ok | availability | p50 | p99 |
|---|---|---|---|---|---|
| chat (time to first token) | 9571 | 6746 | 70.484% | 0.27 s | 3.83 s |
| chat (total) | | | | 1.00 s | 8.12 s |
| health | 3304 | 2228 | 67.433% | 0.14 s | 7.14 s |

Rate-limit bursts: 30, 18 drew a 429, 30 saw a 5xx or a connection error. Codes: {'0': 360, '200': 149, '429': 181, '502': 2, '503': 208}.

## Failures (3901, last 20 shown)

| utc | leg | kind | code | error |
|---|---|---|---|---|
| 2026-12-07T02:33:00Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T02:33:30Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T02:33:50Z | 10 | health | 0 | URLError |
| 2026-12-07T02:34:20Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T02:34:50Z | 10 | health | 0 | URLError |
| 2026-12-07T02:35:37Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T02:35:57Z | 10 | health | 0 | URLError |
| 2026-12-07T02:36:28Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T02:36:58Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T02:37:56Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T02:38:26Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T02:38:47Z | 10 | health | 0 | URLError |
| 2026-12-07T02:39:17Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T02:39:47Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T02:40:07Z | 10 | health | 0 | URLError |
| 2026-12-07T02:40:37Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T02:41:07Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T02:41:27Z | 10 | health | 0 | URLError |
| 2026-12-07T02:41:58Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-07T02:42:28Z | 10 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
