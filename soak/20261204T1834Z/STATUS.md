# nanoserve public endpoint: soak status

Endpoint: https://nanoserve.tail0904da.ts.net. Scripted load from GitHub Actions runners (`.github/workflows/soak.yml`, `bench/soak.py`). Generated from the leg CSVs in this directory; regenerated at the end of every leg.

- Window: 2026-12-04T18:34:58Z to 2026-12-05T05:59:11Z, 2 legs.
- Covered: 11.40 h of the 72 h target (0 gaps longer than 5 min, unmeasured).

| | requests | ok | availability | p50 | p99 |
|---|---|---|---|---|---|
| chat (time to first token) | 1770 | 1083 | 61.186% | 0.30 s | 15.28 s |
| chat (total) | | | | 1.01 s | 21.91 s |
| health | 644 | 354 | 54.969% | 0.18 s | 8.04 s |

Rate-limit bursts: 6, 3 drew a 429, 6 saw a 5xx or a connection error. Codes: {'0': 90, '200': 25, '429': 31, '503': 34}.

## Failures (977, last 20 shown)

| utc | leg | kind | code | error |
|---|---|---|---|---|
| 2026-12-05T05:51:12Z | 2 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T05:51:41Z | 2 | health | 0 | URLError |
| 2026-12-05T05:51:49Z | 2 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T05:52:23Z | 2 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T05:52:41Z | 2 | health | 0 | URLError |
| 2026-12-05T05:52:46Z | 2 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T05:53:30Z | 2 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T05:53:41Z | 2 | health | 0 | URLError |
| 2026-12-05T05:54:01Z | 2 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T05:54:04Z | 2 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T05:54:06Z | 2 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T05:55:01Z | 2 | health | 0 | URLError |
| 2026-12-05T05:55:31Z | 2 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T05:56:01Z | 2 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T05:56:21Z | 2 | health | 0 | URLError |
| 2026-12-05T05:56:51Z | 2 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T05:57:21Z | 2 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
| 2026-12-05T05:57:41Z | 2 | health | 0 | URLError |
| 2026-12-05T05:58:41Z | 2 | health | 0 | URLError |
| 2026-12-05T05:59:11Z | 2 | chat | 0 | URLError: <urlopen error [SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in vio |
