# Notes on the soak record (20261204T1834Z)

Events that touched the public endpoint outside the scripted load, recorded so the window's numbers can be read against them.

- 2026-12-06, about 14:39 to 14:40Z (leg 8): 4 warmup requests from a local CPU benchmark (`bench/hostprof.py`, nanoserve branch `claude/step-breakdown`) reached the endpoint's server process directly on 127.0.0.1:8790, not through the tailnet. The benchmark defaulted to port 8790, found the soak target listening there, and sent its warmup (one closed-loop client, 4 grounded-edit prompts, max_tokens 256) before failing on its own endpoint. They were not part of the soak's load and are not in its CSVs. Any latency they caused falls inside leg 8. The benchmark now picks a free port and refuses a busy one.
