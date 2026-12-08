# Notes on the soak record (20261204T1834Z)

Events that touched the public endpoint outside the scripted load, recorded so the window's numbers can be read against them.

- 2026-12-06, about 14:39 to 14:40Z (leg 8): 4 warmup requests from a local CPU benchmark (`bench/hostprof.py`, nanoserve branch `claude/step-breakdown`) reached the endpoint's server process directly on 127.0.0.1:8790, not through the tailnet. The benchmark defaulted to port 8790, found the soak target listening there, and sent its warmup (one closed-loop client, 4 grounded-edit prompts, max_tokens 256) before failing on its own endpoint. They were not part of the soak's load and are not in its CSVs. Any latency they caused falls inside leg 8. The benchmark now picks a free port and refuses a busy one.
- 2026-12-07, about 01:58:13Z to 02:03:40Z (leg 10): a manual stop ordered by control (memory triage), not a fault. The endpoint's server process (pid 85531) was sent SIGTERM at about 01:58:13Z; it drained cleanly and exited. launchd's KeepAlive started a new process at 02:02:16Z, which loaded the model and served its first request at about 02:03:40Z (`~/.local/share/nanoserve/serve.log`, outside the repo). Failures in leg 10 inside that window are excluded from leg 10's fault count. The leg's CSV keeps every row, and `STATUS.md`, which the renderer regenerates from the CSVs, still counts them. Leg 10's CSV has 28 rows in that window, all failures (23 chat, 5 health, all connection errors); those 28 are the ones excluded. An earlier message put this gap at about 1.5 min at 02:02Z; the times above come from the server log and replace that.

## Final reading: why availability is 75.7% chat and 72.7% health

The soak ended at 2026-12-07T20:45:15Z after 13 legs and 74.17 h covered. `STATUS.md` reports chat availability 75.538% and health 72.647% over every row. The 72 h target is covered; no availability target is claimed.

The failures are the Mac sleeping, not the server. `causes.json` joins the leg CSVs with the Mac's sleep intervals (`mac_sleep.csv`, from `pmset -g log`, made with `bench/soak_causes.py` on nanoserve branch `claude/soak-causes`). The 28 rows of the manual stop above are left out.

- The Mac was asleep 30.55 h of the 74.17 h. It entered sleep 529 times: 463 maintenance sleeps on battery, 31 sleep-service returns on battery, 29 clamshell sleeps on battery, 5 clamshell sleeps on AC, and 1 notification-wake return on AC. `caffeinate` was running, but its sleep assertion does not hold with the lid closed on battery.
- Chat: 3,056 failures. 3,055 fall within 90 s of a sleep interval (2,948 inside one, 3,050 within 30 s). Their codes are 3,045 connection errors (the TLS handshake through Tailscale Funnel ends early when nothing answers), 8 HTTP 200 streams whose read timed out partway (`TimeoutError`), and 3 rate-limit 429s.
- Health: 1,175 failures, all connection errors. All fall within 90 s of a sleep interval (1,136 inside one).
- Awake (more than 90 s from any sleep interval), chat succeeded on 7,568 of 7,569 requests (99.987%). The one awake failure was a 429 at 2026-12-06T04:59:29Z, right after a burst from the same runner. Health succeeded on 2,496 of 2,496 (100%).
- Bursts are reported apart, as in `STATUS.md`. Each burst sends 30 concurrent one-token requests. The public config's queue holds 8 (`--max-queue 8`), so past the per-client rate limit (429) the server sheds the overflow with "overloaded" 503s: 280 of the 1,170 burst rows, 236 of them while awake. That is load shedding working, but it does not match `bench/soak.py`'s stated expectation of "no 5xx" for bursts, which assumed the queue would absorb what the limiter admits. Two burst rows got a 502 Bad Gateway from the tunnel: one while the Mac was awake (2026-12-06T03:17:16Z, cause unknown) and one while it was asleep.

What this measures: the server process served every request that reached it while the host was up, except one rate-limited request. What it does not measure is a server on always-on hardware. A laptop on battery with the lid closed cannot host a 24/7 endpoint, and this soak's availability is mostly the host's.

