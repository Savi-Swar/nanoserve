"""Cancellation soak over HTTP: clients hang up mid-stream, the pool must not leak.

`bench/cancel_chaos.py` cancels through `engine.cancel()` for a few hundred
cycles. This drives a running server the way clients do, for as many requests
as asked: streamed `/v1/completions` calls from a pool of threads, a seeded
share of which reset their connection after reading a few tokens.

Each request is one of three kinds, drawn from (seed, index) so any request
can be replayed alone:

- `full`: reads to `[DONE]`. Its text must equal the reference for its prompt,
  taken before the soak by sending each prompt alone, twice.
- `cancel`: asks for a long completion, reads 1 to `--cancel-read` pieces and
  resets the connection (SO_LINGER 0, so the server's next write fails).
- `oversize`: a prompt longer than the server can hold. It must get a 400,
  before any stream starts.

The requests run in rounds. After each round the client waits for the server
to go quiet (`nanoserve_queue_depth` and `nanoserve_running_requests` at 0),
then compares `/metrics` with the same read taken before the soak:

- KV blocks: as many free as before (a graphed engine keeps one for itself);
- slots: every accepted request finished, no cancel is left to act on, and
  the server's tables of requests are empty;
- with `--server-pid`, the server's threads, open files and resident memory
  from /proc; and, on a CUDA server, the bytes torch has allocated, read
  after the canary so the last batch is the same one every round.

The counters give how many requests the server itself cancelled mid-stream.
The canary, prompt 0 alone, checks the engine still answers with the reference
text. Mismatches are counted strictly here; bench/cancel_soak_explain.py says
which are near ties. The output file is rewritten after every round, so a
killed run keeps its rounds.

    python -m bench.cancel_soak --url http://127.0.0.1:8000 \
        --requests 1000000 --concurrency 32 --round 20000 --out soak.json

Stdlib only. Exit code 1 on any leak of blocks or slots, any mismatch,
stuck round or failed canary. Memory, threads and files are recorded, not judged.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import http.client
import json
import os
import random
import socket
import struct
import sys
import time
import urllib.parse
import urllib.request

KINDS = ("full", "cancel", "oversize")
WORDS = (
    "river stone lantern orbit velvet copper meadow signal harbor winter "
    "thread compass garden marble echo falcon ember willow circuit anchor"
).split()


def prompts(n: int, seed: int) -> list[str]:
    """`n` distinct short prompts, the same for a given seed."""
    rng = random.Random(f"prompts:{seed}")
    out, seen = [], set()
    while len(out) < n:
        p = "The " + " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 7)))
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def spec(seed: int, i: int, cfg: dict) -> dict:
    """Request `i` of the soak: its kind, prompt and where a cancel hangs up."""
    rng = random.Random(f"{seed}:{i}")
    u = rng.random()
    p = rng.randrange(cfg["prompts"])
    if u < cfg["cancel_frac"]:
        return {
            "i": i,
            "kind": "cancel",
            "prompt": p,
            "max_tokens": cfg["cancel_tokens"],
            "read": rng.randint(1, cfg["cancel_read"]),
        }
    if u < cfg["cancel_frac"] + cfg["oversize_frac"]:
        return {"i": i, "kind": "oversize", "prompt": p, "max_tokens": 4}
    return {"i": i, "kind": "full", "prompt": p, "max_tokens": cfg["full_tokens"]}


def _reset(conn: http.client.HTTPConnection) -> None:
    """Close with a TCP reset instead of a FIN, as a killed client does."""
    sock = conn.sock
    if sock is not None:
        try:
            sock.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
        except OSError:
            pass
    conn.close()


def call(
    host: str, port: int, text: str, max_tokens: int, read: int | None, timeout: float
):
    """One streamed completion. Returns (code, pieces, done, error).

    `read` set: reset the connection after that many pieces (done is False).
    """
    body = json.dumps(
        {
            "prompt": text,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "ignore_eos": True,
        }
    )
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    pieces: list[str] = []
    try:
        conn.request(
            "POST", "/v1/completions", body, {"Content-Type": "application/json"}
        )
        r = conn.getresponse()
        if r.status != 200:
            r.read()
            return r.status, pieces, False, None
        while True:
            line = r.readline()
            if not line:
                return 200, pieces, False, "stream ended without [DONE]"
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                return 200, pieces, True, None
            choice = json.loads(payload)["choices"][0]
            if choice["finish_reason"] is None:
                pieces.append(choice["text"])
                if read is not None and len(pieces) >= read:
                    _reset(conn)
                    return 200, pieces, False, None
    except (OSError, http.client.HTTPException, ValueError) as e:
        return 0, pieces, False, f"{type(e).__name__}: {e}"
    finally:
        conn.close()


def metrics(base: str, timeout: float = 20.0) -> dict[str, float]:
    with urllib.request.urlopen(base + "/metrics", timeout=timeout) as r:  # noqa: S310
        text = r.read().decode()
    out = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            k, _, v = line.rpartition(" ")
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def quiesce(base: str, wait_s: float) -> tuple[dict[str, float], bool]:
    """Poll /metrics until nothing is queued or running. (metrics, went_quiet)"""
    end = time.monotonic() + wait_s
    while True:
        m = metrics(base)
        if (
            m.get("nanoserve_queue_depth", 0) == 0
            and m.get("nanoserve_running_requests", 0) == 0
        ):
            return m, True
        if time.monotonic() >= end:
            return m, False
        time.sleep(0.05)


def process(pid: int | None, root: str = "/proc") -> dict:
    """The server's resident memory (KiB), threads and open files, from
    /proc; None for each where there is no pid or no /proc."""
    out: dict = {"rss_kib": None, "threads": None, "fds": None}
    if pid is None:
        return out
    try:
        with open(f"{root}/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    out["rss_kib"] = int(line.split()[1])
                elif line.startswith("Threads:"):
                    out["threads"] = int(line.split()[1])
        out["fds"] = len(os.listdir(f"{root}/{pid}/fd"))
    except OSError:
        pass
    return out


def settled(pid: int | None, reads: int = 10, gap_s: float = 0.1) -> dict:
    """The lowest of several reads of each: a handler thread can still be on
    its way out when its client has its answer. What leaked stays in all."""
    rows = [process(pid)]
    for _ in range(reads - 1 if pid is not None else 0):
        time.sleep(gap_s)
        rows.append(process(pid))
    return {
        k: None if any(r[k] is None for r in rows) else min(r[k] for r in rows)
        for k in rows[0]
    }


# what a round must leave at 0, beside the KV blocks
SLOTS = ("unfinished", "cancels_pending", "request_entries")
COUNTERS = {
    "accepted": "nanoserve_requests_accepted_total",
    "completed": "nanoserve_requests_completed_total",
    "cancelled": "nanoserve_requests_cancelled_total",
    "shed": "nanoserve_requests_shed_total",
    "timed_out": "nanoserve_requests_timed_out_total",
}


class Soak:
    def __init__(self, url: str, cfg: dict, out: str | None, log=print):
        u = urllib.parse.urlparse(url)
        self.base = f"{u.scheme}://{u.netloc}"
        self.host, self.port = u.hostname, u.port or 80
        self.cfg = cfg
        self.out = out
        self.log = log
        self.prompts = prompts(cfg["prompts"], cfg["seed"])
        self.big = " ".join(WORDS) * cfg["oversize_repeat"]
        self.ref: list[str] = []
        self.base_state: dict = {}
        self.rounds: list[dict] = []
        self.mismatch: dict[str, dict] = {}
        self.anomalies: list[dict] = []
        self.n_anomalies = 0
        self.doc: dict = {}

    # --- reference -----------------------------------------------------
    def reference(self) -> None:
        """Each prompt alone, twice; the two must agree."""
        t = self.cfg["timeout_s"]
        for p in self.prompts:
            a = call(self.host, self.port, p, self.cfg["full_tokens"], None, t)
            b = call(self.host, self.port, p, self.cfg["full_tokens"], None, t)
            if not (a[0] == b[0] == 200 and a[2] and b[2]):
                raise RuntimeError(
                    f"reference request failed: {a[0]} {a[3]} / {b[0]} {b[3]}"
                )
            if a[1] != b[1]:
                raise RuntimeError(
                    f"single-request decoding is not repeatable for {p!r}"
                )
            self.ref.append("".join(a[1]))

    # --- one request ---------------------------------------------------
    def one(self, sp: dict) -> dict:
        t = self.cfg["timeout_s"]
        if sp["kind"] == "oversize":
            code, pieces, done, err = call(
                self.host, self.port, self.big, sp["max_tokens"], None, t
            )
            return {
                "kind": "oversize",
                "ok": err is None and code == 400 and not pieces,
                "code": code,
                "err": err,
                "i": sp["i"],
            }
        text = self.prompts[sp["prompt"]]
        code, pieces, done, err = call(
            self.host, self.port, text, sp["max_tokens"], sp.get("read"), t
        )
        r = {
            "kind": sp["kind"],
            "code": code,
            "err": err,
            "i": sp["i"],
            "n": len(pieces),
        }
        if sp["kind"] == "cancel":
            # refused under load (503) is a clean outcome too; it is counted apart
            r["ok"] = err is None and (code == 503 or (code == 200 and not done))
            r["hung_up"] = code == 200 and not done and err is None
            return r
        got = "".join(pieces)
        r["ok"] = err is None and code == 200 and done
        r["match"] = r["ok"] and got == self.ref[sp["prompt"]]
        if r["ok"] and not r["match"]:
            r["got"], r["prompt"] = got, sp["prompt"]
        return r

    # --- what must not grow ----------------------------------------------
    def canary(self) -> bool:
        """Prompt 0 alone still gets its reference text."""
        code, pieces, done, _ = call(
            self.host,
            self.port,
            self.prompts[0],
            self.cfg["full_tokens"],
            None,
            self.cfg["timeout_s"],
        )
        return code == 200 and done and "".join(pieces) == self.ref[0]

    def state(self) -> tuple[dict, dict, bool]:
        """(held, metrics, went quiet) once nothing runs. `held` is what a
        leak would change: block and slot counts, read at once, then memory,
        read after the canary."""
        m, quiet = quiesce(self.base, self.cfg["quiesce_s"])
        ok = self.canary()
        after, quiet2 = quiesce(self.base, self.cfg["quiesce_s"])
        entries = after.get("nanoserve_request_entries")
        for _ in range(10):  # a handler can still be leaving its stream
            if not entries:
                break
            time.sleep(0.1)
            entries = metrics(self.base).get("nanoserve_request_entries")
        acc, comp = (m.get(COUNTERS[x]) for x in ("accepted", "completed"))
        held = {
            "kv_blocks_free": m.get("nanoserve_kv_blocks_free"),
            "kv_blocks_total": m.get("nanoserve_kv_blocks_total"),
            "unfinished": None if acc is None or comp is None else int(acc - comp),
            "cancels_pending": m.get("nanoserve_cancels_pending"),
            "request_entries": entries,
            "cuda_allocated": after.get("nanoserve_cuda_memory_allocated_bytes"),
            **settled(self.cfg["server_pid"]),
            "canary_ok": ok,
        }
        return held, m, quiet and quiet2

    # --- a round ---------------------------------------------------------
    def round(self, k: int, start: int, n: int, pool: cf.ThreadPoolExecutor) -> dict:
        before = metrics(self.base)
        t0 = time.monotonic()
        c = {
            "full": 0,
            "full_ok": 0,
            "full_match": 0,
            "full_refused": 0,
            "cancel": 0,
            "cancel_hung_up": 0,
            "cancel_refused": 0,
            "oversize": 0,
            "oversize_refused": 0,
            "errors": 0,
        }
        specs = (spec(self.cfg["seed"], i, self.cfg) for i in range(start, start + n))
        for r in pool.map(self.one, specs, chunksize=1):
            kind = r["kind"]
            c[kind] += 1
            if kind == "full":
                c["full_ok"] += r["ok"]
                c["full_match"] += r["match"]
                if r["code"] == 503:
                    c["full_refused"] += 1
                elif not r["ok"]:
                    self._anomaly(k, r)
                elif not r["match"]:
                    self._mismatch(k, r)
            elif kind == "cancel":
                c["cancel_hung_up"] += r["hung_up"]
                c["cancel_refused"] += r["code"] == 503
                if not r["ok"]:
                    self._anomaly(k, r)
            else:
                c["oversize_refused"] += r["ok"]
                if not r["ok"]:
                    self._anomaly(k, r)
            c["errors"] += r["err"] is not None
        secs = time.monotonic() - t0
        held, after, quiet = self.state()
        free, free0 = held["kv_blocks_free"], self.base_state["kv_blocks_free"]
        row = {
            "round": k,
            "first": start,
            "requests": n,
            "seconds": round(secs, 3),
            "client": c,
            "server": {
                name: int(after.get(key, 0) - before.get(key, 0))
                for name, key in COUNTERS.items()
            },
            "went_quiet": quiet,
            "leaked_blocks": None
            if free is None or free0 is None
            else int(free0 - free),
            **held,
        }
        return row

    def _anomaly(self, k: int, r: dict) -> None:
        # every one is counted; the first 200 are kept with their detail
        self.n_anomalies += 1
        if len(self.anomalies) < 200:
            self.anomalies.append(
                {"round": k, **{x: r[x] for x in ("i", "kind", "code", "err")}}
            )

    def _mismatch(self, k: int, r: dict) -> None:
        key = hashlib.sha256(f"{r['prompt']}\0{r['got']}".encode()).hexdigest()[:16]
        m = self.mismatch.setdefault(
            key,
            {
                "prompt": r["prompt"],
                "got": r["got"],
                "want": self.ref[r["prompt"]],
                "count": 0,
                "first_request": r["i"],
                "first_round": k,
            },
        )
        m["count"] += 1

    # --- the run ---------------------------------------------------------
    def totals(self) -> dict:
        t: dict = {"requests": 0, "seconds": 0.0, "client": {}, "server": {}}
        for row in self.rounds:
            t["requests"] += row["requests"]
            t["seconds"] += row["seconds"]
            for side in ("client", "server"):
                for name, v in row[side].items():
                    t[side][name] = t[side].get(name, 0) + v
        t["seconds"] = round(t["seconds"], 3)
        t["rounds"] = len(self.rounds)
        t["rounds_not_quiet"] = sum(not r["went_quiet"] for r in self.rounds)
        t["rounds_with_leak"] = sum(bool(r["leaked_blocks"]) for r in self.rounds)
        t["max_leaked_blocks"] = max(
            (r["leaked_blocks"] or 0 for r in self.rounds), key=abs, default=0
        )
        t["rounds_with_slots_held"] = sum(any(r[k] for k in SLOTS) for r in self.rounds)
        t["canary_failures"] = sum(not r["canary_ok"] for r in self.rounds)
        t["mismatched_requests"] = sum(m["count"] for m in self.mismatch.values())
        t["mismatch_classes"] = len(self.mismatch)
        t["anomalies"] = self.n_anomalies
        t["pool_metric_seen"] = all(r["leaked_blocks"] is not None for r in self.rounds)
        t["slot_metrics_seen"] = all(
            r[k] is not None for r in self.rounds for k in SLOTS
        )
        return t

    def write(self, complete: bool, stopped: str | None = None) -> None:
        self.doc = {
            "bench": "bench.cancel_soak",
            "config": self.cfg,
            "url": self.base,
            "complete": complete,
            "stopped": stopped,
            "reference": list(self.ref),
            "reference_sha256": hashlib.sha256(
                "\0".join(self.ref).encode()
            ).hexdigest(),
            "baseline": self.base_state,
            "totals": self.totals(),
            "rounds": self.rounds,
            "mismatches": sorted(
                self.mismatch.values(), key=lambda m: m["first_request"]
            ),
            "anomalies": self.anomalies,
        }
        if self.out:
            with open(self.out + ".tmp", "w") as f:
                json.dump(self.doc, f, indent=1)
                f.write("\n")
            os.replace(self.out + ".tmp", self.out)

    def run(self) -> dict:
        cfg = self.cfg
        self.reference()
        self.base_state, _, quiet = self.state()
        if not quiet:
            raise RuntimeError("the server did not go quiet before the soak")
        deadline = time.monotonic() + cfg["time_cap_s"] if cfg["time_cap_s"] else None
        stopped = None
        with cf.ThreadPoolExecutor(cfg["concurrency"]) as pool:
            start, k = 0, 0
            while start < cfg["requests"]:
                if deadline is not None and time.monotonic() >= deadline:
                    stopped = "time cap"
                    break
                n = min(cfg["round"], cfg["requests"] - start)
                row = self.round(k, start, n, pool)
                self.rounds.append(row)
                start += n
                k += 1
                self.write(complete=False)
                self.log(
                    f"round {k}: {start}/{cfg['requests']} requests, "
                    f"{row['requests'] / max(row['seconds'], 1e-9):.0f} req/s, "
                    f"server cancelled {row['server']['cancelled']}, "
                    f"leaked {row['leaked_blocks']}, quiet {row['went_quiet']}, "
                    f"mismatched {row['client']['full_ok'] - row['client']['full_match']}"
                )
                if not row["went_quiet"] and cfg["stop_on_stuck"]:
                    stopped = "a round did not go quiet"
                    break
        self.write(complete=stopped is None, stopped=stopped)
        return self.doc


def failed(doc: dict) -> list[str]:
    """Why a run's own invariants do not hold (empty when they all do)."""
    t = doc["totals"]
    why = []
    if not doc["complete"]:
        why.append(f"incomplete: {doc['stopped']}")
    if not t["pool_metric_seen"]:
        why.append("the server reports no KV pool metric")
    if not t["slot_metrics_seen"]:
        why.append("the server reports no slot metrics")
    if t["rounds_with_leak"]:
        why.append(
            f"{t['rounds_with_leak']} round(s) ended with other than the free KV"
            f" blocks it started with (worst {t['max_leaked_blocks']:+d})"
        )
    if t["rounds_with_slots_held"]:
        why.append(f"{t['rounds_with_slots_held']} round(s) ended with a slot held")
    if t["rounds_not_quiet"]:
        why.append(f"{t['rounds_not_quiet']} round(s) never went quiet")
    if t["canary_failures"]:
        why.append(f"{t['canary_failures']} canary request(s) failed")
    if t["mismatched_requests"]:
        why.append(
            f"{t['mismatched_requests']} full request(s) differ from the reference"
        )
    if t["anomalies"]:
        why.append(f"{t['anomalies']} request(s) ended in an unexpected way")
    return why


def config(a: argparse.Namespace) -> dict:
    return {
        "seed": a.seed,
        "requests": a.requests,
        "round": a.round,
        "concurrency": a.concurrency,
        "prompts": a.prompts,
        "full_tokens": a.full_tokens,
        "cancel_frac": a.cancel_frac,
        "cancel_tokens": a.cancel_tokens,
        "cancel_read": a.cancel_read,
        "oversize_frac": a.oversize_frac,
        "oversize_repeat": a.oversize_repeat,
        "timeout_s": a.timeout_s,
        "quiesce_s": a.quiesce_s,
        "time_cap_s": a.time_cap_s,
        "stop_on_stuck": not a.keep_going,
        "server_pid": a.server_pid,
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--requests", type=int, default=2000)
    p.add_argument(
        "--round", type=int, default=500, help="requests between pool checks"
    )
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--prompts", type=int, default=64)
    p.add_argument("--full-tokens", type=int, default=12)
    p.add_argument("--cancel-frac", type=float, default=0.12)
    p.add_argument("--cancel-tokens", type=int, default=64)
    p.add_argument("--cancel-read", type=int, default=4)
    p.add_argument("--oversize-frac", type=float, default=0.005)
    p.add_argument("--oversize-repeat", type=int, default=4000)
    p.add_argument("--timeout-s", type=float, default=120.0)
    p.add_argument("--quiesce-s", type=float, default=120.0)
    p.add_argument("--time-cap-s", type=float, default=0.0, help="0: no cap")
    p.add_argument(
        "--keep-going", action="store_true", help="go on after a stuck round"
    )
    p.add_argument(
        "--server-pid", type=int, default=None, help="read its memory from /proc"
    )
    return p


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    doc = Soak(a.url, config(a), a.out).run()
    why = failed(doc)
    t = doc["totals"]
    print(
        f"{t['requests']} requests in {t['seconds']:.0f} s; server cancelled "
        f"{t['server'].get('cancelled', 0)} mid-stream; "
        + ("; ".join(why) if why else "no leak, no mismatch")
    )
    return 1 if why else 0


if __name__ == "__main__":
    sys.exit(main())
