"""server/telemetry.py: Prometheus exposition and Chrome-trace spans."""

from __future__ import annotations

import json
import re

from server.request import Request, SamplingParams
from server.telemetry import Histogram, Telemetry, parse_traceparent

SAMPLE = re.compile(
    r'^[a-zA-Z_:][a-zA-Z0-9_:]*(\{([a-zA-Z_][a-zA-Z0-9_]*="([^"\\]|\\.)*",?)*\})? '
    r"[-+]?(\d+(\.\d*)?([eE][-+]?\d+)?|\.\d+|Inf|NaN)$"
)


def check_exposition(text: str) -> dict[str, str]:
    """Strict-enough Prometheus text format check: every sample line parses,
    every metric family has HELP and TYPE before its samples, histogram
    buckets are cumulative and end at +Inf == _count. Returns name -> type."""
    types, helped = {}, set()
    buckets: dict[str, list[tuple[str, float]]] = {}
    counts = {}
    for line in text.splitlines():
        if line.startswith("# HELP "):
            helped.add(line.split()[2])
            continue
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split()
            assert name in helped, f"TYPE before HELP for {name}"
            types[name] = kind
            continue
        assert SAMPLE.match(line), line
        name = re.split(r"[{ ]", line, 1)[0]
        family = re.sub(r"_(bucket|sum|count)$", "", name)
        assert family in types or name in types, f"no TYPE for {name}"
        val = float(line.rsplit(" ", 1)[1])
        if name.endswith("_bucket"):
            le = re.search(r'le="([^"]+)"', line).group(1)
            buckets.setdefault(family, []).append((le, val))
        elif name.endswith("_count") and types.get(family) == "histogram":
            counts[family] = val
    for fam, bs in buckets.items():
        vals = [v for _, v in bs]
        assert vals == sorted(vals), f"{fam} buckets not cumulative"
        assert bs[-1][0] == "+Inf" and bs[-1][1] == counts[fam]
    return types


def _req(rid, n, adapter=None, status="done"):
    r = Request(rid, "p", SamplingParams(max_tokens=n))
    r.arrival_time, r.schedule_time = 10.0, 10.05
    r.first_token_time, r.finish_time = 10.2, 10.2 + 0.03 * (n - 1)
    r.prompt_len = 20
    r.output_tokens = [1] * n
    r.status = status
    r.adapter = adapter
    r.trace_id, r.span_id = "a" * 32, "b" * 16
    return r


def test_histogram_buckets_are_upper_inclusive():
    h = Histogram((1, 2))
    for v in (0.5, 1, 1.5, 2, 3):
        h.observe(v)
    assert h.counts == [2, 2, 1] and h.count == 5 and h.sum == 8.0
    lines = h.lines("x")
    assert lines[:3] == [
        'x_bucket{le="1"} 2',
        'x_bucket{le="2"} 4',
        'x_bucket{le="+Inf"} 5',
    ]


def test_exposition_is_valid_and_counts_by_status_and_adapter():
    t = Telemetry()
    t.on_finish(_req(1, 10), "length")
    t.on_finish(_req(2, 5, adapter="sql"), "stop")
    t.on_finish(_req(3, 1, status="cancelled"), None)
    text = "\n".join(t.lines()) + "\n"
    types = check_exposition(text)
    assert types["nanoserve_time_to_first_token_seconds"] == "histogram"
    assert "nanoserve_time_to_first_token_seconds_count 3" in text
    # TPOT needs two tokens: the 1-token request is not observed
    assert "nanoserve_time_per_output_token_seconds_count 2" in text
    assert 'nanoserve_requests_finished_total{status="done",reason="length"} 1' in text
    assert (
        'nanoserve_requests_finished_total{status="cancelled",reason="none"} 1' in text
    )
    assert 'nanoserve_adapter_requests_total{adapter="sql"} 1' in text
    assert 'nanoserve_adapter_requests_total{adapter="base"} 2' in text


def test_trace_file_is_chrome_trace_json(tmp_path):
    path = tmp_path / "trace.json"
    t = Telemetry(str(path))
    t.counter("queue_depth", 1)
    t.on_finish(_req(7, 4, adapter="sql"), "length")
    t.close()
    events = json.loads(path.read_text())
    spans = [e for e in events if e.get("ph") == "X"]
    assert [e["name"] for e in spans] == ["queued", "prefill", "decode"]
    assert all(e["tid"] == 7 and e["dur"] >= 0 for e in spans)
    assert spans[0]["args"]["trace_id"] == "a" * 32
    assert spans[0]["args"]["adapter"] == "sql"
    # phases tile the request: queued ends where prefill starts
    assert abs(spans[0]["ts"] + spans[0]["dur"] - spans[1]["ts"]) < 1.0
    assert any(e.get("ph") == "C" for e in events)


def test_parse_traceparent():
    tid, sid = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
    assert parse_traceparent(f"00-{tid}-{sid}-01") == (tid, sid)
    assert parse_traceparent(f"00-{'0' * 32}-{sid}-01") is None
    assert parse_traceparent("garbage") is None
    assert parse_traceparent(None) is None


def test_service_metrics_endpoint_is_valid_exposition():
    from server.service import InferenceService
    from tests.tiny import tiny_runner

    svc = InferenceService(tiny_runner(), engine="paged", max_batch=4, num_blocks=64)
    try:
        out = svc.generate("hello", 6, ignore_eos=True)
        assert out["tokens"] == 6
        text = svc.prometheus()
        types = check_exposition(text)
        assert types["nanoserve_requests_accepted_total"] == "counter"
        assert types["nanoserve_queue_depth"] == "gauge"
        assert "nanoserve_kv_blocks_total 64" in text
        assert "nanoserve_output_tokens_count 1" in text
    finally:
        svc.stop()
