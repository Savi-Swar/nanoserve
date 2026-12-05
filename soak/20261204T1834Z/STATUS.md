# nanoserve public endpoint: soak status

Endpoint: https://nanoserve.tail0904da.ts.net. Scripted load from GitHub Actions runners (`.github/workflows/soak.yml`, `bench/soak.py`). Generated from the leg CSVs in this directory; regenerated at the end of every leg.

- Window: 2026-12-04T18:34:58Z to 2026-12-05T17:24:08Z, 4 legs.
- Covered: 22.82 h of the 72 h target (0 gaps longer than 5 min, unmeasured).

| | requests | ok | availability | p50 | p99 |
|---|---|---|---|---|---|
| chat (time to first token) | 3555 | 1624 | 45.682% | 0.27 s | 20.87 s |
| chat (total) | | | | 0.99 s | 26.70 s |
| health | 1286 | 545 | 42.379% | 0.15 s | 15.21 s |

Rate-limit bursts: 12, 4 drew a 429, 12 saw a 5xx or a connection error. Codes: {'0': 240, '200': 33, '429': 41, '503': 46}.

## Failures (2672, last 20 shown)

| utc | leg | kind | code | error |
|---|---|---|---|---|
| 2026-12-05T16:20:39Z | 4 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T16:21:23Z | 4 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T16:21:43Z | 4 | health | 0 | URLError |
| 2026-12-05T16:22:13Z | 4 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T16:22:43Z | 4 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T16:23:03Z | 4 | health | 0 | URLError |
| 2026-12-05T16:23:33Z | 4 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T16:24:04Z | 4 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T16:24:24Z | 4 | health | 0 | URLError |
| 2026-12-05T16:24:54Z | 4 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T16:25:24Z | 4 | health | 0 | URLError |
| 2026-12-05T16:25:59Z | 4 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T16:26:29Z | 4 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T16:26:49Z | 4 | health | 0 | URLError |
| 2026-12-05T17:05:51Z | 4 | health | 0 | URLError |
| 2026-12-05T17:06:38Z | 4 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T17:06:58Z | 4 | health | 0 | URLError |
| 2026-12-05T17:07:28Z | 4 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T17:07:58Z | 4 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T17:08:18Z | 4 | health | 0 | URLError |
