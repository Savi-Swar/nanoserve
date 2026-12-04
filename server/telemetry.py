"""Metrics and tracing for the HTTP service.

Metrics: Prometheus text exposition (version 0.0.4) with HELP and TYPE
lines. Latency and size distributions are cumulative histograms, observed
once per finished request (never per token, so the decode loop pays
nothing): time to first token, time per output token (the request's mean
inter-token gap), end-to-end latency, queue wait, prompt and output
lengths. Requests finished are counted by status and by adapter.

Tracing: every request becomes spans in a Chrome trace-event file
(`serve.py --trace-file trace.json`, opens in ui.perfetto.dev or
chrome://tracing): one track per request with `queued`, `prefill` and
`decode` spans, plus counter tracks for queue depth and running requests.
A W3C `traceparent` header on the request is honoured: its trace id is
recorded on the spans and echoed back with this server's span id, so the
server's spans join the caller's distributed trace.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time

TTFT_BUCKETS = (0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
TPOT_BUCKETS = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28)
E2E_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)
QUEUE_BUCKETS = (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
TOKEN_BUCKETS = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)

_TRACEPARENT = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")


def parse_traceparent(value: str | None) -> tuple[str, str] | None:
    """(trace_id, parent_span_id) from a W3C traceparent header, or None.
    All-zero ids are invalid per the spec."""
    if not value:
        return None
    m = _TRACEPARENT.match(value.strip().lower())
    if not m or set(m.group(1)) == {"0"} or set(m.group(2)) == {"0"}:
        return None
    return m.group(1), m.group(2)


def new_span_id() -> str:
    return os.urandom(8).hex()


def new_trace_id() -> str:
    return os.urandom(16).hex()


class Histogram:
    def __init__(self, buckets):
        self.buckets = tuple(buckets)
        self.counts = [0] * (len(self.buckets) + 1)  # last is +Inf
        self.sum = 0.0
        self.count = 0

    def observe(self, v: float) -> None:
        i = 0
        while i < len(self.buckets) and v > self.buckets[i]:
            i += 1
        self.counts[i] += 1
        self.sum += v
        self.count += 1

    def lines(self, name: str, labels: str = "") -> list[str]:
        out, acc = [], 0
        sep = "," if labels else ""
        for b, c in zip(self.buckets, self.counts):
            acc += c
            out.append(f'{name}_bucket{{{labels}{sep}le="{_fmt(b)}"}} {acc}')
        acc += self.counts[-1]
        out.append(f'{name}_bucket{{{labels}{sep}le="+Inf"}} {acc}')
        lab = f"{{{labels}}}" if labels else ""
        out.append(f"{name}_sum{lab} {_fmt(self.sum)}")
        out.append(f"{name}_count{lab} {self.count}")
        return out


def _fmt(v: float) -> str:
    return repr(float(v)) if isinstance(v, float) else str(v)


def _label(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


HISTOGRAMS = {
    "nanoserve_time_to_first_token_seconds": (
        TTFT_BUCKETS,
        "Arrival to first generated token.",
    ),
    "nanoserve_time_per_output_token_seconds": (
        TPOT_BUCKETS,
        "Mean gap between a request's output tokens after the first.",
    ),
    "nanoserve_request_latency_seconds": (E2E_BUCKETS, "Arrival to finish."),
    "nanoserve_queue_wait_seconds": (
        QUEUE_BUCKETS,
        "Arrival to admission into the running batch.",
    ),
    "nanoserve_prompt_tokens": (TOKEN_BUCKETS, "Prompt length per request."),
    "nanoserve_output_tokens": (TOKEN_BUCKETS, "Output length per request."),
}


class Telemetry:
    def __init__(self, trace_path: str | None = None):
        self.lock = threading.Lock()
        self.h = {k: Histogram(b) for k, (b, _) in HISTOGRAMS.items()}
        self.finished: dict[tuple[str, str], int] = {}  # (status, reason) -> n
        self.by_adapter: dict[str, int] = {}
        self.t0 = time.perf_counter()
        self._trace = None
        self.spans = 0
        if trace_path:
            self._trace = open(trace_path, "w")
            self._trace.write("[\n")
            self._emit(
                {
                    "name": "process_name",
                    "ph": "M",
                    "pid": 1,
                    "args": {"name": "nanoserve"},
                }
            )

    # --- recording ------------------------------------------------------
    def on_finish(self, req, reason: str | None) -> None:
        status = req.status or "unknown"
        with self.lock:
            key = (status, reason or "none")
            self.finished[key] = self.finished.get(key, 0) + 1
            name = getattr(req, "adapter", None) or "base"
            self.by_adapter[name] = self.by_adapter.get(name, 0) + 1
            a, s, f, e = (
                req.arrival_time,
                req.schedule_time,
                req.first_token_time,
                req.finish_time,
            )
            if a is not None and f is not None:
                self.h["nanoserve_time_to_first_token_seconds"].observe(f - a)
            n = req.num_output
            if f is not None and e is not None and n > 1:
                self.h["nanoserve_time_per_output_token_seconds"].observe(
                    (e - f) / (n - 1)
                )
            if a is not None and e is not None:
                self.h["nanoserve_request_latency_seconds"].observe(e - a)
            if a is not None and s is not None:
                self.h["nanoserve_queue_wait_seconds"].observe(s - a)
            if req.prompt_len:
                self.h["nanoserve_prompt_tokens"].observe(req.prompt_len)
            self.h["nanoserve_output_tokens"].observe(n)
        if self._trace is not None:
            self._spans(req, reason)

    def counter(self, name: str, value: float) -> None:
        if self._trace is not None:
            self._emit(
                {
                    "name": name,
                    "ph": "C",
                    "pid": 1,
                    "ts": self._us(time.perf_counter()),
                    "args": {name: value},
                }
            )

    def _us(self, t: float) -> float:
        return round((t - self.t0) * 1e6, 1)

    def _spans(self, req, reason) -> None:
        a, s, f, e = (
            req.arrival_time,
            req.schedule_time,
            req.first_token_time,
            req.finish_time,
        )
        args = {
            "rid": req.id,
            "status": req.status,
            "finish_reason": reason,
            "prompt_tokens": req.prompt_len,
            "output_tokens": req.num_output,
            "adapter": getattr(req, "adapter", None),
            "trace_id": getattr(req, "trace_id", None),
            "span_id": getattr(req, "span_id", None),
        }
        phases = [("queued", a, s), ("prefill", s, f), ("decode", f, e)]
        for name, t0, t1 in phases:
            if t0 is None or t1 is None or t1 < t0:
                continue
            self._emit(
                {
                    "name": name,
                    "cat": "request",
                    "ph": "X",
                    "pid": 1,
                    "tid": req.id,
                    "ts": self._us(t0),
                    "dur": round((t1 - t0) * 1e6, 1),
                    "args": args,
                }
            )

    def _emit(self, ev: dict) -> None:
        line = json.dumps(ev, separators=(",", ":"))
        with self.lock:
            self._trace.write(line + ",\n")
            self.spans += 1

    def flush(self) -> None:
        if self._trace is not None:
            with self.lock:
                self._trace.flush()

    def close(self) -> None:
        if self._trace is not None:
            with self.lock:
                # a trailing comma is accepted by Perfetto, but close cleanly
                self._trace.write('{"name":"end","ph":"i","pid":1,"ts":0,"s":"g"}\n]\n')
                self._trace.close()
                self._trace = None

    # --- exposition -----------------------------------------------------
    def lines(self) -> list[str]:
        out = []
        with self.lock:
            for name, (_, help_) in HISTOGRAMS.items():
                out.append(f"# HELP {name} {help_}")
                out.append(f"# TYPE {name} histogram")
                out.extend(self.h[name].lines(name))
            n = "nanoserve_requests_finished_total"
            out.append(f"# HELP {n} Requests finished, by status and finish reason.")
            out.append(f"# TYPE {n} counter")
            for (st, rs), c in sorted(self.finished.items()):
                out.append(f'{n}{{status="{_label(st)}",reason="{_label(rs)}"}} {c}')
            n = "nanoserve_adapter_requests_total"
            out.append(f"# HELP {n} Requests finished, by LoRA adapter (base = none).")
            out.append(f"# TYPE {n} counter")
            for ad, c in sorted(self.by_adapter.items()):
                out.append(f'{n}{{adapter="{_label(ad)}"}} {c}')
        return out
