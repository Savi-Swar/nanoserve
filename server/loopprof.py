"""Opt-in split of the paged engine loop, for finding serving overhead that
sits outside the decode step (NANOSERVE_LOOP_PROF=<path>).

Per loop pass that ran a decode step it records, by batch size: admission
(queue drain, budget check, batched prefill, first-token callbacks),
eviction of dead rows, step (issuing the forward and sampling, then waiting
for the tokens on the host), and deliver (the per-row on_token callbacks,
which detokenize and push to streams in the service, plus eviction and
finish callbacks for rows that are done). With overlap on, step is the
wait for a step issued one pass earlier. The totals are written as JSON to the
path (pid appended) every `every` steps and at shutdown, atomically, so a
server killed by its harness still leaves its last snapshot.

Off by default: the loop then pays one attribute check per pass.
"""

from __future__ import annotations

import json
import os
import time

KEYS = ("admit", "evict", "step", "deliver")


class LoopProf:
    def __init__(self, path: str, every: int = 200):
        root, ext = os.path.splitext(path)
        self.path = f"{root}.{os.getpid()}{ext or '.json'}"
        self.every = every
        self.steps = 0
        self.by_batch: dict[int, dict[str, float]] = {}
        self.t0 = time.perf_counter()

    @classmethod
    def from_env(cls) -> LoopProf | None:
        path = os.environ.get("NANOSERVE_LOOP_PROF")
        return cls(path) if path else None

    def record(self, batch: int, **ms: float) -> None:
        row = self.by_batch.setdefault(batch, {"steps": 0, **{k: 0.0 for k in KEYS}})
        row["steps"] += 1
        for k, v in ms.items():
            row[k] += v
        self.steps += 1
        if self.steps % self.every == 0:
            self.dump()

    def summary(self) -> dict:
        out = {}
        for b, row in sorted(self.by_batch.items()):
            n = row["steps"]
            per = {f"{k}_ms": row[k] / n * 1e3 for k in KEYS}
            per["loop_ms"] = sum(per.values())
            out[str(b)] = {"steps": n, **{k: round(v, 3) for k, v in per.items()}}
        return {
            "pid": os.getpid(),
            "steps": self.steps,
            "wall_s": round(time.perf_counter() - self.t0, 1),
            "by_batch": out,
        }

    def dump(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.summary(), f, indent=1)
        os.replace(tmp, self.path)
