# ruff: noqa
# fmt: off
# Kept as run on 2026-12-13 (the record behind timer_20261213.jsonl); only these three lines were added.
"""5 ms sleep wake lateness at this process's priority. Prints one JSON line."""
import json, os, subprocess, sys, time
n = int(sys.argv[2]); arm = sys.argv[1]
pri, nice = subprocess.run(["ps", "-o", "pri=,nice=", "-p", str(os.getpid())], capture_output=True, text=True).stdout.split()
late = []
for _ in range(n):
    t = time.perf_counter_ns(); time.sleep(0.005); late.append((time.perf_counter_ns() - t) / 1e6)
late.sort()
q = lambda p: late[min(len(late) - 1, int(p * len(late)))]
print(json.dumps({"arm": arm, "pri": int(pri), "nice": int(nice), "n": n, "load1": os.getloadavg()[0],
                  "wake_ms_p50": round(q(0.5), 3), "wake_ms_p99": round(q(0.99), 3), "wake_ms_max": round(late[-1], 3)}))
