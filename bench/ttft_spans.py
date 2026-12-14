"""Where time to first token goes at concurrency 1, nanoserve and vLLM.

On short prompts at concurrency 1 a T4 session put nanoserve's time to first
token p50 at 40.2 and 39.0 ms against vLLM's 27.1 and 26.1
(docs/fused_default.md, the outcome). This bench splits that time.

Each arm is one server started as bench.compare starts it at concurrency 1
(the same ServerSpec) and sent the prompts the scored cell sends: the first
8 short prompts, once each to warm up, then --passes times over, one request
at a time. So every measured prompt has been served before, as in the scored
cell, and a server with a prefix cache can answer part of it from there.
Per request the client takes clock reads (time.perf_counter): send (before
connect), connected, sent (request written), headers (status line and headers
read), first (first piece of text, the point bench.compare's TTFT ends at)
and end.

nanoserve arms run with NANOSERVE_TTFT_SPANS, and each request carries a W3C
traceparent with a trace id chosen here, so the server's own reads join the
client's by id (server/service.py write_span): recv (the handler began
reading the request), arrival (handed to the engine), schedule (admitted),
first_token (sampled), added (the admission returned: the KV is in the pool),
push (first text piece queued to the stream), write (the handler has that
piece's JSON and is about to write it: read before the write, since a client
on the same host can read the piece before the handler thread reads the clock
after its write and flush). Both processes read CLOCK_MONOTONIC on Linux, so the reads are on
one clock; a joined request whose reads are out of order is counted and left
out.

The legs, each the difference of two adjacent reads:

    request   send -> recv        connect, write, the server's accept and
                                  header parse
    submit    recv -> arrival     body, JSON, the request object, submit
    queue     arrival -> schedule the engine thread picks it up
    prefill   schedule -> first_token
                                  encode, the prefill forward, sampling
    kv_write  first_token -> added
    deliver   added -> push       first-token callbacks, detokenize
    handler   push -> write       the stream queue and the piece's JSON
    response  write -> first      write and flush, the client reads and
                                  parses the piece

vLLM has no per-request reads. GET /metrics before and after a pass gives
the means of its own intervals over the pass: vllm:time_to_first_token_seconds
(from the frontend's arrival, which starts at tokenization, to the first
token in the frontend), vllm:request_queue_time_seconds and
vllm:request_prefill_time_seconds (both in the engine core: queued to
scheduled, scheduled to first token). Client TTFT minus the frontend's TTFT
is what vLLM spends outside it: HTTP in, request parsing, and the response.

Each arm also takes a floor: GET /v1/models round trips, a small request
and response with no model work.

    python -m bench.ttft_spans run --arms nanoserve_default vllm \\
        --vllm-python /content/vllm-venv/bin/python --out-dir OUT/ttft_spans_a
    python -m bench.ttft_spans summary OUT/ttft_spans_a OUT/ttft_spans_b \\
        --out results/ttft_profile/summary.json
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import http.client
import json
import os
import re
import secrets
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# arm -> (bench.compare server, extra environment for the server). The
# scored session's two servers are nanoserve_default and vllm; the rest are
# screens: what one switch moves, not scored arms.
ARMS = {
    # NANOSERVE_GRAPH_PREFILL=0: the profile session (docs/ttft_profile.md)
    # ran before the captured prefill became the graphed engines' default
    # (docs/gprefill_default.md); set so the arm still runs what it ran
    "nanoserve_default": ("nanoserve_default", {"NANOSERVE_GRAPH_PREFILL": "0"}),
    # the prefill captured in CUDA graphs (server/kernels/graph_prefill.py)
    "nanoserve_default_gprefill": (
        "nanoserve_default",
        {"NANOSERVE_GRAPH_PREFILL": "1"},
    ),
    # the defaults with the prefix cache on: every prompt here repeats
    "nanoserve_prefix_default": (
        "nanoserve_prefix_default",
        {"NANOSERVE_GRAPH_PREFILL": "0"},
    ),
    "vllm": ("vllm", {}),
    # vLLM with its prefix cache off, so no repeated prompt skips prefill
    "vllm_nopc": ("vllm", {}),
}
# server reads in the order a request passes them
SPAN_READS = (
    "recv_time",
    "arrival_time",
    "schedule_time",
    "first_token_time",
    "added_time",
    "push_time",
    "write_time",
)
LEGS = (
    ("request", "send", "recv_time"),
    ("submit", "recv_time", "arrival_time"),
    ("queue", "arrival_time", "schedule_time"),
    ("prefill", "schedule_time", "first_token_time"),
    ("kv_write", "first_token_time", "added_time"),
    ("deliver", "added_time", "push_time"),
    ("handler", "push_time", "write_time"),
    ("response", "write_time", "first"),
)
# vLLM's histograms whose means a pass reports
VLLM_HIST = {
    "ttft": "vllm:time_to_first_token_seconds",
    "queue": "vllm:request_queue_time_seconds",
    "prefill": "vllm:request_prefill_time_seconds",
    "e2e": "vllm:e2e_request_latency_seconds",
}
METRIC_LINE = re.compile(
    r"^([A-Za-z_:][A-Za-z0-9_:]*)_(sum|count)(\{[^}]*\})?\s+([0-9.eE+-]+|NaN)\s*$"
)


# --------------------------------------------------------------------------
# pure parts (tested without a server)
# --------------------------------------------------------------------------
def legs(client: dict, span: dict) -> dict | None:
    """The per-leg milliseconds of one joined request, or None when its reads
    are not in order (a clock or join problem: the request is left out)."""
    reads = {"send": client["send"], **span, "first": client["first"]}
    seq = ["send", *SPAN_READS, "first"]
    vals = [reads.get(k) for k in seq]
    if any(v is None for v in vals) or any(a > b for a, b in zip(vals, vals[1:])):
        return None
    out = {name: (reads[b] - reads[a]) * 1e3 for name, a, b in LEGS}
    out["total"] = (client["first"] - client["send"]) * 1e3
    return out


def parse_histograms(text: str) -> dict[str, tuple[float, float]]:
    """Prometheus text -> {name: (sum, count)}, summed over label sets."""
    acc: dict[str, list[float]] = {}
    for line in text.splitlines():
        m = METRIC_LINE.match(line.strip())
        if not m or m.group(4) == "NaN":
            continue
        name, kind, val = m.group(1), m.group(2), float(m.group(4))
        row = acc.setdefault(name, [0.0, 0.0])
        row[0 if kind == "sum" else 1] += val
    return {k: (v[0], v[1]) for k, v in acc.items()}


def hist_means(before: dict | None, after: dict | None) -> dict:
    """The mean of each vLLM interval over a pass, in ms, from two scrapes;
    n and the mean are None when either scrape failed."""
    if before is None or after is None:
        return {k: {"n": None, "mean_ms": None} for k in VLLM_HIST}
    out = {}
    for key, name in VLLM_HIST.items():
        s0, c0 = before.get(name, (0.0, 0.0))
        s1, c1 = after.get(name, (0.0, 0.0))
        n = c1 - c0
        out[key] = {
            "n": n,
            "mean_ms": (s1 - s0) / n * 1e3 if n > 0 else None,
        }
    return out


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def summarize_pass(rows: list[dict]) -> dict:
    """Medians of a pass: the client's legs and, where joined, the server's."""
    client_ttft = [(r["client"]["first"] - r["client"]["send"]) * 1e3 for r in rows]
    out = {
        "requests": len(rows),
        "errors": sum(1 for r in rows if r["client"].get("error")),
        "ttft_ms_p50": median(client_ttft),
        "connect_ms_p50": median(
            (r["client"]["connected"] - r["client"]["send"]) * 1e3 for r in rows
        ),
        "headers_ms_p50": median(
            (r["client"]["headers"] - r["client"]["send"]) * 1e3 for r in rows
        ),
    }
    joined = [r["legs"] for r in rows if r.get("legs")]
    if any(r.get("span") for r in rows):
        out["joined"] = len(joined)
        out["out_of_order"] = sum(1 for r in rows if r.get("span") and not r["legs"])
        out["legs_ms_p50"] = {
            k: median(j[k] for j in joined) for k in [*(n for n, _, _ in LEGS), "total"]
        }
    return out


# --------------------------------------------------------------------------
# the client
# --------------------------------------------------------------------------
def scrape(port: int) -> dict | None:
    """vLLM's histograms, or None when /metrics could not be read."""
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/metrics")
        r = c.getresponse()
        body = r.read().decode(errors="replace")
        c.close()
    except OSError:
        return None
    return parse_histograms(body) if r.status == 200 else None


def floor_ms(port: int, n: int) -> list[float]:
    """GET /v1/models round trips on a fresh connection each, like a request."""
    out = []
    for _ in range(n):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        t = time.perf_counter()
        c.request("GET", "/v1/models")
        c.getresponse().read()
        out.append((time.perf_counter() - t) * 1e3)
        c.close()
    return out


def one(port, model, prompt, max_tokens, extra, trace_id, timeout=300.0) -> dict:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
            **(extra or {}),
        }
    )
    headers = {
        "Content-Type": "application/json",
        "traceparent": f"00-{trace_id}-{secrets.token_hex(8)}-01",
    }
    r = {"trace_id": trace_id, "error": None, "first": None, "tokens": 0}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    r["send"] = time.perf_counter()
    try:
        conn.connect()
        r["connected"] = time.perf_counter()
        conn.request("POST", "/v1/completions", body, headers)
        r["sent"] = time.perf_counter()
        resp = conn.getresponse()
        r["headers"] = time.perf_counter()
        if resp.status != 200:
            r["error"] = f"HTTP {resp.status}"
        else:
            for raw in resp:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                obj = json.loads(payload)
                if obj.get("usage"):
                    r["prompt_tokens"] = obj["usage"].get("prompt_tokens")
                for ch in obj.get("choices") or []:
                    if ch.get("text"):
                        r["tokens"] += 1
                        if r["first"] is None:
                            r["first"] = time.perf_counter()
    except (OSError, http.client.HTTPException, ValueError) as e:
        r["error"] = f"{type(e).__name__}: {e}"
    finally:
        r["end"] = time.perf_counter()
        conn.close()
    if r["first"] is None and r["error"] is None:
        r["error"] = "no text"
    return r


def arm_spec(arm: str, cargs, spans: str):
    """The server an arm starts: bench.compare's at concurrency 1, with the
    arm's switch, and for nanoserve the span file to write."""
    from bench import compare

    server, extra_env = ARMS[arm]
    if arm == "vllm_nopc":
        spec = compare.vllm_spec(cargs, 1, prefix_cache=False)
        spec = dataclasses.replace(spec, name=spec.name + "-nopc")
    else:
        spec = compare.server_spec(server, cargs, 1)
    env = {**spec.env, **extra_env}
    if not server.startswith("vllm"):
        env["NANOSERVE_TTFT_SPANS"] = spans
    return dataclasses.replace(spec, env=env)


def schedule(prompts: int, passes: int) -> tuple[list[int], list[int]]:
    """Prompt ids: the warm-up (each prompt once), then the measured requests
    (all of them, passes times over), as the scored concurrency-1 cell."""
    return list(range(prompts)), [k % prompts for k in range(passes * prompts)]


def run_arm(arm: str, args, cargs, position: int) -> dict:
    from bench import compare

    spans = os.path.join(os.path.abspath(args.out_dir), f"spans_{arm}.jsonl")
    if os.path.exists(spans):
        os.remove(spans)
    spec = arm_spec(arm, cargs, spans)
    is_vllm = ARMS[arm][0].startswith("vllm")
    prompts = compare.WORKLOADS["short"]
    warm, measured = schedule(args.prompts, args.passes)
    log = os.path.join(args.out_dir, "logs", f"{arm}.log")

    def send(pid):
        return one(
            spec.port,
            args.model,
            prompts[pid],
            args.max_tokens,
            spec.request_extra,
            secrets.token_hex(16),
        )

    t0 = time.perf_counter()
    with compare.Server(spec, log) as srv:
        ready_s = time.perf_counter() - t0
        for pid in warm:
            send(pid)
        floor = floor_ms(spec.port, args.floor)
        # after the warm-up and the floor: the means cover the measured only
        before = scrape(spec.port)
        rows = []
        for k, pid in enumerate(measured):
            rows.append({"prompt_id": pid, "pass": k // len(warm), "client": send(pid)})
        after = scrape(spec.port)
        info = srv.info
    by_id = {}
    if os.path.exists(spans):
        with open(spans) as f:
            for line in f:
                s = json.loads(line)
                by_id[s["trace_id"]] = s
    for r in rows:
        s = by_id.get(r["client"]["trace_id"])
        if s is not None:
            r["span"] = {k: s[k] for k in SPAN_READS}
            r["prompt_len"] = s.get("prompt_len")
            r["legs"] = (
                legs(r["client"], r["span"]) if not r["client"]["error"] else None
            )
    out = {
        "arm": arm,
        "server": spec.name,
        "server_env": ARMS[arm][1],
        "position": position,
        "server_info": info,
        "ready_s": ready_s,
        "floor_ms": floor,
        "floor_ms_p50": median(floor),
        "summary": summarize_pass(rows),
        "rows": rows,
    }
    if is_vllm:
        out["vllm_means"] = hist_means(before, after)
        if before is None or after is None:
            out["vllm_metrics_error"] = "a /metrics scrape failed"
    return out


def cmd_run(args) -> int:
    from bench import compare

    os.makedirs(os.path.join(args.out_dir, "logs"), exist_ok=True)
    cargs = compare.parse_args(
        [
            "--servers", *{ARMS[a][0] for a in args.arms},
            "--vllm-python", args.vllm_python,
            "--engine", args.engine,
            "--device", args.device,
            "--model", args.model,
            "--max-tokens", str(args.max_tokens),
            "--workload", "short",
        ]
    )  # fmt: skip
    env = compare.environment(cargs)
    env["date"] = time.strftime("%Y-%m-%dT%H:%M%z")
    rc = 0
    for i, arm in enumerate(args.arms):
        try:
            res = run_arm(arm, args, cargs, i)
        except RuntimeError as e:
            print(f"{arm}: {e}", flush=True)
            res, rc = {"arm": arm, "position": i, "error": str(e)}, 1
        res["environment"] = env
        res["args"] = vars(args)
        path = os.path.join(args.out_dir, f"{arm}.json")
        with open(path + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(path + ".tmp", path)
        print(arm, json.dumps(res.get("summary")), json.dumps(res.get("vllm_means")),
              flush=True)  # fmt: skip
    return rc


# --------------------------------------------------------------------------
# summary over the session's runs
# --------------------------------------------------------------------------
def summary(dirs: list[str]) -> dict:
    runs = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            with open(p) as f:
                r = json.load(f)
            if "summary" in r:
                r["order"] = os.path.basename(os.path.normpath(d))
                runs.append(r)
    arms: dict = {}
    for r in runs:
        a = arms.setdefault(r["arm"], {"runs": []})
        s = r["summary"]
        row = {
            "order": r["order"],
            "position": r["position"],
            "ttft_ms_p50": s["ttft_ms_p50"],
            "floor_ms_p50": r["floor_ms_p50"],
            "requests": s["requests"],
            "errors": s["errors"],
        }
        if "legs_ms_p50" in s:
            row |= {
                "legs_ms_p50": s["legs_ms_p50"],
                "joined": s["joined"],
                "out_of_order": s["out_of_order"],
            }
        if "vllm_means" in r:
            m = r["vllm_means"]
            row["vllm_means_ms"] = {k: v["mean_ms"] for k, v in m.items()}
            row["vllm_n"] = {k: v["n"] for k, v in m.items()}
            # every measured request in the frontend's TTFT, and nothing else
            row["vllm_n_matches"] = m["ttft"]["n"] == s["requests"]
            # client TTFT this pass, as a mean, next to the server's mean
            ttfts = [
                (x["client"]["first"] - x["client"]["send"]) * 1e3
                for x in r["rows"]
                if not x["client"]["error"]
            ]
            row["ttft_ms_mean"] = statistics.fmean(ttfts) if ttfts else None
            if m["ttft"]["mean_ms"] is not None and row["ttft_ms_mean"] is not None:
                row["outside_frontend_ms_mean"] = (
                    row["ttft_ms_mean"] - m["ttft"]["mean_ms"]
                )
        a["runs"].append(row)
    return {"dirs": dirs, "arms": arms}


def cmd_summary(args) -> int:
    out = summary(args.dirs)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arms", nargs="+", choices=list(ARMS), required=True)
    r.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    r.add_argument("--engine", default="paged_fused_graph_compiled")
    r.add_argument("--device", default="cuda")
    r.add_argument("--vllm-python", default=sys.executable)
    r.add_argument("--max-tokens", type=int, default=128)
    # bench.compare at concurrency 1: 8 requests a run, prompt i % 32
    r.add_argument("--prompts", type=int, default=8)
    r.add_argument("--passes", type=int, default=4)
    r.add_argument("--floor", type=int, default=20)
    r.add_argument("--out-dir", required=True)
    s = sub.add_parser("summary")
    s.add_argument("dirs", nargs="+")
    s.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    return cmd_run(a) if a.cmd == "run" else cmd_summary(a)


if __name__ == "__main__":
    raise SystemExit(main())
