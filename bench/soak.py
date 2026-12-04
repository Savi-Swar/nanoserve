"""Soak of the public endpoint under scripted load, from an outside client.

.github/workflows/soak.yml runs `run` on a GitHub runner for one leg of
just under six hours (a job's limit), commits the leg's CSV to the `soak`
branch under soak/<soak_id>/, renders the status page, and dispatches the
next leg until the legs cover the target hours (72 by default). The client
lives outside the Mac, so it sees what a user sees: the tunnel, the rate
limits and the server.

Three kinds of request, one CSV row each:

- `chat`: a streamed /v1/chat/completions at a steady rate (default 3 a
  minute, well under the public per-client limit of 20), short prompts,
  `max_tokens` 32. It succeeds on HTTP 200 with a `[DONE]` line. Time to
  first token and total time are recorded.
- `health`: GET /healthz once a minute.
- `burst`: every `burst_every_min` minutes, `burst` concurrent one-token
  requests, more than the per-client bucket holds, to check the limiter
  under load: the expected outcome is some 200s, some 429s with
  Retry-After, and no 5xx.

`report` and `render` read every leg of a soak: availability of chat and
health (a 429 on a chat request counts as a failure, because the steady
load stays under the limit), latency percentiles, burst outcomes, the time
the legs cover and the gaps between them (time no leg was running is
unmeasured, not up). Stdlib only, so the runner needs no install.

    python -m bench.soak run --url https://host --hours 5.8 --leg 1 --out leg-01.csv
    python -m bench.soak report soak/<id>
    python -m bench.soak render soak/<id> --out soak/<id>
    python -m bench.soak covered soak/<id>     # prints covered hours
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import glob
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

FIELDS = ["utc_iso", "leg", "kind", "code", "ttft_s", "total_s", "tokens", "error"]
PROMPTS = [
    "Name three prime numbers.",
    "What is the capital of France?",
    "Write one sentence about the sea.",
    "Give a synonym for quick.",
    "What is 12 times 12?",
    "Say hello in Spanish.",
]
TIMEOUT_S = 60.0


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def chat(url: str, prompt: str, max_tokens: int, timeout: float = TIMEOUT_S) -> dict:
    """One streamed chat request. Returns code, ttft_s, total_s, tokens, error."""
    body = json.dumps(
        {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        }
    ).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    out = {"code": 0, "ttft_s": "", "total_s": "", "tokens": 0, "error": ""}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out["code"] = r.status
            done = False
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                try:
                    delta = json.loads(data)["choices"][0].get("delta", {})
                except (ValueError, KeyError, IndexError):
                    continue
                if delta.get("content"):
                    if out["ttft_s"] == "":
                        out["ttft_s"] = round(time.monotonic() - t0, 3)
                    out["tokens"] += 1
            if not done:
                out["error"] = "stream ended without [DONE]"
    except urllib.error.HTTPError as e:
        out["code"] = e.code
        ra = e.headers.get("Retry-After")
        out["error"] = f"retry-after={ra}" if ra else e.reason
    except Exception as e:  # timeout, reset, DNS: the endpoint failed this request
        out["error"] = type(e).__name__ + (f": {e}" if str(e) else "")
    out["total_s"] = round(time.monotonic() - t0, 3)
    return out


def health(url: str, timeout: float = 20.0) -> dict:
    t0 = time.monotonic()
    out = {"code": 0, "ttft_s": "", "tokens": 0, "error": ""}
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/healthz", timeout=timeout) as r:
            out["code"] = r.status
    except urllib.error.HTTPError as e:
        out["code"], out["error"] = e.code, e.reason
    except Exception as e:
        out["error"] = type(e).__name__
    out["total_s"] = round(time.monotonic() - t0, 3)
    return out


def run(
    url: str,
    hours: float,
    out_path: str,
    leg: int = 1,
    rate_per_min: float = 3.0,
    max_tokens: int = 32,
    burst: int = 30,
    burst_every_min: float = 120.0,
    health_every_s: float = 60.0,
    seed: int = 0,
    clock=time.monotonic,
    sleep=time.sleep,
) -> int:
    """Drive the endpoint for `hours`, one CSV row per request. Returns rows."""
    rng = random.Random(seed or leg)
    new = not os.path.exists(out_path) or os.path.getsize(out_path) == 0
    f = open(out_path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()

    def write(kind: str, r: dict) -> None:
        w.writerow({"utc_iso": _now(), "leg": leg, "kind": kind, **r})
        f.flush()

    end = clock() + hours * 3600.0
    next_chat = clock()
    next_health = clock()
    next_burst = clock() + 60.0 * min(burst_every_min, 10.0)  # first one early
    rows = 0
    try:
        while clock() < end:
            now = clock()
            if burst and now >= next_burst:
                with cf.ThreadPoolExecutor(max_workers=burst) as ex:
                    futs = [ex.submit(chat, url, "Hi.", 1) for _ in range(burst)]
                    for fu in futs:
                        write("burst", fu.result())
                        rows += 1
                next_burst = clock() + 60.0 * burst_every_min
            elif now >= next_health:
                write("health", health(url))
                rows += 1
                next_health = now + health_every_s
            elif now >= next_chat:
                write("chat", chat(url, rng.choice(PROMPTS), max_tokens))
                rows += 1
                # Poisson arrivals at the mean rate, not a fixed beat
                next_chat = now + rng.expovariate(rate_per_min / 60.0)
            else:
                sleep(max(0.05, min(next_chat, next_health, next_burst) - now))
    finally:
        f.close()
    return rows


# ---- reading a soak back ----------------------------------------------------


def _ts(s: str) -> dt.datetime:
    return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)


def load(soak_dir: str) -> list[dict]:
    rows = []
    for p in sorted(glob.glob(os.path.join(soak_dir, "leg-*.csv"))):
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                r["t"] = _ts(r["utc_iso"])
                r["code"] = int(r["code"] or 0)
                rows.append(r)
    rows.sort(key=lambda r: r["t"])
    return rows


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100.0 * (len(xs) - 1))))]


def _ok(r: dict) -> bool:
    return r["code"] == 200 and not r["error"]


def report(rows: list[dict], gap_s: float = 300.0) -> dict:
    """Coverage counts time between consecutive rows up to `gap_s`; a longer
    silence (a leg boundary, a stalled runner) is a gap, not covered time."""
    out: dict = {"rows": len(rows)}
    if not rows:
        return {**out, "covered_h": 0.0, "legs": 0}
    covered = 0.0
    gaps = []
    for a, b in zip(rows, rows[1:]):
        d = (b["t"] - a["t"]).total_seconds()
        if d <= gap_s:
            covered += d
        else:
            gaps.append(
                {"from": a["utc_iso"], "to": b["utc_iso"], "min": round(d / 60, 1)}
            )
    out.update(
        first=rows[0]["utc_iso"],
        last=rows[-1]["utc_iso"],
        legs=len({r["leg"] for r in rows}),
        covered_h=round(covered / 3600.0, 2),
        gaps=gaps,
    )
    for kind in ("chat", "health"):
        rs = [r for r in rows if r["kind"] == kind]
        ok = [r for r in rs if _ok(r)]
        k = {
            "n": len(rs),
            "ok": len(ok),
            "availability_pct": round(100.0 * len(ok) / len(rs), 3) if rs else None,
            "codes": dict(sorted(_count(str(r["code"]) for r in rs).items())),
        }
        tot = [float(r["total_s"]) for r in ok if r["total_s"] != ""]
        k["total_p50_s"], k["total_p99_s"] = _pct(tot, 50), _pct(tot, 99)
        if kind == "chat":
            ttft = [float(r["ttft_s"]) for r in ok if r["ttft_s"] != ""]
            k["ttft_p50_s"], k["ttft_p99_s"] = _pct(ttft, 50), _pct(ttft, 99)
        out[kind] = k
    bursts = _group_bursts([r for r in rows if r["kind"] == "burst"])
    out["burst"] = {
        "bursts": len(bursts),
        "with_429": sum(1 for b in bursts if any(r["code"] == 429 for r in b)),
        "with_5xx_or_error": sum(
            1 for b in bursts if any(r["code"] >= 500 or r["code"] == 0 for r in b)
        ),
        "codes": dict(
            sorted(_count(str(r["code"]) for b in bursts for r in b).items())
        ),
    }
    fails = [r for r in rows if r["kind"] != "burst" and not _ok(r)]
    out["failures"] = [
        {k: r[k] for k in ("utc_iso", "leg", "kind", "code", "error")}
        for r in fails[-20:]
    ]
    out["failure_count"] = len(fails)
    return out


def _count(xs) -> dict:
    d: dict = {}
    for x in xs:
        d[x] = d.get(x, 0) + 1
    return d


def _group_bursts(rows: list[dict], within_s: float = 120.0) -> list[list[dict]]:
    groups: list[list[dict]] = []
    for r in rows:
        if groups and (r["t"] - groups[-1][0]["t"]).total_seconds() <= within_s:
            groups[-1].append(r)
        else:
            groups.append([r])
    return groups


def status_md(rep: dict, url: str, target_h: float) -> str:
    def f(x, unit="s"):
        return "n/a" if x is None else f"{x:.2f} {unit}"

    lines = [
        "# nanoserve public endpoint: soak status",
        "",
        f"Endpoint: {url}. Scripted load from GitHub Actions runners "
        "(`.github/workflows/soak.yml`, `bench/soak.py`). Generated from the leg CSVs "
        "in this directory; regenerated at the end of every leg.",
        "",
    ]
    if not rep["rows"]:
        return "\n".join(lines + ["No requests recorded yet.", ""])
    c, h, b = rep["chat"], rep["health"], rep["burst"]
    lines += [
        f"- Window: {rep['first']} to {rep['last']}, {rep['legs']} legs.",
        f"- Covered: {rep['covered_h']:.2f} h of the {target_h:.0f} h target "
        f"({len(rep['gaps'])} gaps longer than 5 min, unmeasured).",
        "",
        "| | requests | ok | availability | p50 | p99 |",
        "|---|---|---|---|---|---|",
        f"| chat (time to first token) | {c['n']} | {c['ok']} | "
        f"{c['availability_pct']}% | {f(c['ttft_p50_s'])} | {f(c['ttft_p99_s'])} |",
        f"| chat (total) | | | | {f(c['total_p50_s'])} | {f(c['total_p99_s'])} |",
        f"| health | {h['n']} | {h['ok']} | {h['availability_pct']}% | "
        f"{f(h['total_p50_s'])} | {f(h['total_p99_s'])} |",
        "",
        f"Rate-limit bursts: {b['bursts']}, {b['with_429']} drew a 429, "
        f"{b['with_5xx_or_error']} saw a 5xx or a connection error. "
        f"Codes: {b['codes']}.",
        "",
    ]
    if rep["gaps"]:
        lines += ["## Gaps (no leg running)", ""]
        lines += [f"- {g['from']} to {g['to']} ({g['min']} min)" for g in rep["gaps"]]
        lines.append("")
    lines += [f"## Failures ({rep['failure_count']}, last 20 shown)", ""]
    if rep["failures"]:
        lines += ["| utc | leg | kind | code | error |", "|---|---|---|---|---|"]
        lines += [
            f"| {r['utc_iso']} | {r['leg']} | {r['kind']} | {r['code']} | {r['error'][:80]} |"
            for r in rep["failures"]
        ]
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--hours", type=float, default=5.8)
    r.add_argument("--leg", type=int, default=1)
    r.add_argument("--out", required=True)
    r.add_argument("--rate", type=float, default=3.0, help="chat requests per minute")
    r.add_argument("--max-tokens", type=int, default=32)
    r.add_argument("--burst", type=int, default=30)
    r.add_argument("--burst-every-min", type=float, default=120.0)
    for name in ("report", "render", "covered"):
        s = sub.add_parser(name)
        s.add_argument("dir")
        if name == "render":
            s.add_argument("--out", required=True)
            s.add_argument("--url", default="")
            s.add_argument("--target-h", type=float, default=72.0)
    a = p.parse_args(argv)
    if a.cmd == "run":
        n = run(
            a.url,
            a.hours,
            a.out,
            leg=a.leg,
            rate_per_min=a.rate,
            max_tokens=a.max_tokens,
            burst=a.burst,
            burst_every_min=a.burst_every_min,
        )
        print(f"{n} requests -> {a.out}")
        return 0
    rep = report(load(a.dir))
    if a.cmd == "covered":
        print(rep["covered_h"])
    elif a.cmd == "report":
        json.dump(rep, sys.stdout, indent=1, default=str)
        print()
    else:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "STATUS.md"), "w") as fh:
            fh.write(status_md(rep, a.url, a.target_h))
        with open(os.path.join(a.out, "report.json"), "w") as fh:
            json.dump(rep, fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
