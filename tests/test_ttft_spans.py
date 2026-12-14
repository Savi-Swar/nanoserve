"""bench.ttft_spans and the server's opt-in clock reads (NANOSERVE_TTFT_SPANS):
the reads a streamed request leaves, the join by trace id, the legs, and
vLLM's histogram means."""

from __future__ import annotations

import json
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from bench import ttft_spans as ts

ROOT = Path(__file__).resolve().parent.parent


def _client(send=0.0, first=1.0):
    return {"send": send, "first": first, "error": None}


def _span(start=0.1, step=0.1):
    return {k: start + i * step for i, k in enumerate(ts.SPAN_READS)}


def test_legs_are_the_gaps_between_adjacent_reads_and_sum_to_the_ttft():
    out = ts.legs(_client(0.0, 0.8), _span(0.1, 0.1))
    assert [n for n, _, _ in ts.LEGS] == list(out)[:-1]
    assert all(v == pytest.approx(100.0) for k, v in out.items() if k != "total")
    assert out["total"] == pytest.approx(800.0)
    assert sum(v for k, v in out.items() if k != "total") == pytest.approx(800.0)


@pytest.mark.parametrize("key", ts.SPAN_READS)
def test_a_read_out_of_order_or_missing_leaves_the_request_out(key):
    s = _span()
    s[key] = -1.0
    assert ts.legs(_client(), s) is None
    s[key] = None
    assert ts.legs(_client(), s) is None


def test_a_server_read_after_the_clients_first_is_out_of_order():
    assert ts.legs(_client(0.0, 0.5), _span(0.1, 0.1)) is None


METRICS = """# HELP vllm:time_to_first_token_seconds x
# TYPE vllm:time_to_first_token_seconds histogram
vllm:time_to_first_token_seconds_bucket{le="0.05",model_name="m"} 3.0
vllm:time_to_first_token_seconds_sum{model_name="m"} %s
vllm:time_to_first_token_seconds_count{model_name="m"} %s
vllm:request_queue_time_seconds_sum{model_name="m"} %s
vllm:request_queue_time_seconds_count{model_name="m"} %s
vllm:request_prefill_time_seconds_sum{model_name="m",engine="0"} 0.5
vllm:request_prefill_time_seconds_sum{model_name="m",engine="1"} %s
vllm:request_prefill_time_seconds_count{model_name="m",engine="0"} 10
vllm:request_prefill_time_seconds_count{model_name="m",engine="1"} %s
vllm:e2e_request_latency_seconds_sum NaN
"""


def test_vllm_means_are_the_deltas_of_sum_over_count_summed_over_labels():
    before = ts.parse_histograms(METRICS % (1.0, 10, 0.1, 10, 0.2, 5))
    after = ts.parse_histograms(METRICS % (1.54, 30, 0.12, 30, 0.38, 20))
    assert before["vllm:request_prefill_time_seconds"] == (0.7, 15.0)
    m = ts.hist_means(before, after)
    assert m["ttft"] == {"n": 20.0, "mean_ms": pytest.approx(27.0)}
    assert m["queue"]["mean_ms"] == pytest.approx(1.0)
    assert m["prefill"]["mean_ms"] == pytest.approx(12.0)
    assert m["e2e"] == {"n": 0.0, "mean_ms": None}


def test_a_pass_summary_counts_the_unjoined_and_the_out_of_order():
    good = {"client": _client(0.0, 0.8), "span": _span(), "legs": None}
    good["legs"] = ts.legs(good["client"], good["span"])
    bad = {"client": _client(0.0, 0.5), "span": _span(), "legs": None}
    s = ts.summarize_pass(
        [
            {**good, "client": {**good["client"], "connected": 0.01, "headers": 0.05}},
            {**bad, "client": {**bad["client"], "connected": 0.01, "headers": 0.05}},
        ]
    )
    assert (s["requests"], s["joined"], s["out_of_order"]) == (2, 1, 1)
    assert s["legs_ms_p50"]["prefill"] == pytest.approx(100.0)
    assert s["ttft_ms_p50"] == pytest.approx(650.0)


# --- the server's reads, on the tiny model ----------------------------------


@pytest.fixture
def served(tmp_path, monkeypatch):
    from server.service import InferenceService, make_handler
    from tests.tiny import tiny_runner

    spans = tmp_path / "spans.jsonl"
    monkeypatch.setenv("NANOSERVE_TTFT_SPANS", str(spans))
    svc = InferenceService(tiny_runner(), engine="paged", max_batch=2, num_blocks=64)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1], spans
    httpd.shutdown()
    svc.stop()


def _lines(path, n, timeout=10.0):
    """The span file's first n whole lines. The handler writes a line after
    [DONE], which the client may beat, and open(..., "a") makes the file
    before the line is in it."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        text = path.read_text() if path.exists() else ""
        if text.count("\n") >= n:
            return [json.loads(x) for x in text.splitlines()[:n]]
        time.sleep(0.01)
    raise AssertionError(f"{path}: fewer than {n} lines after {timeout} s")


def test_a_streamed_request_leaves_its_reads_in_order_under_its_trace_id(served):
    port, spans = served
    tid = "ab" * 16
    c = ts.one(port, "tiny", "hello there", 6, {}, tid)
    assert c["error"] is None and c["tokens"] > 0
    rows = _lines(spans, 1)
    assert len(rows) == 1 and rows[0]["trace_id"] == tid
    span = {k: rows[0][k] for k in ts.SPAN_READS}
    assert all(isinstance(v, float) for v in span.values()), span
    out = ts.legs(c, span)
    assert out is not None and all(v >= 0 for v in out.values())
    assert c["send"] <= c["connected"] <= c["sent"] <= c["headers"] <= c["first"]
    assert rows[0]["finish_time"] >= rows[0]["write_time"]
    assert rows[0]["output_tokens"] == 6 and rows[0]["status"] == "done"


def test_every_request_of_many_has_its_reads_in_order(served):
    """The write read comes before the write, so a client on the same host
    cannot read the piece before it (the verifier saw 1 in 300 the other way
    with the read after the flush)."""
    port, spans = served
    ids = [f"{i + 1:032x}" for i in range(60)]  # all zeros is not a trace id
    clients = [
        ts.one(port, "tiny", f"p{i % 8}", 2, {}, tid) for i, tid in enumerate(ids)
    ]
    by_id = {r["trace_id"]: r for r in _lines(spans, len(ids))}
    bad = []
    for c in clients:
        assert c["error"] is None
        span = {k: by_id[c["trace_id"]][k] for k in ts.SPAN_READS}
        if ts.legs(c, span) is None:
            bad.append((c, span))
    assert bad == []


def test_the_write_read_is_taken_before_the_first_piece_is_written(
    tmp_path, monkeypatch
):
    """Deterministic form of the ordering: write_time is read before the
    handler's first _sse call (the first text piece) begins."""
    from server.service import InferenceService, make_handler
    from tests.tiny import tiny_runner

    spans = tmp_path / "spans.jsonl"
    monkeypatch.setenv("NANOSERVE_TTFT_SPANS", str(spans))
    svc = InferenceService(tiny_runner(), engine="paged", max_batch=2, num_blocks=64)
    handler = make_handler(svc)
    calls = []
    orig = handler._sse

    def timed(self, obj):
        calls.append(time.perf_counter())
        return orig(self, obj)

    monkeypatch.setattr(handler, "_sse", timed)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        c = ts.one(httpd.server_address[1], "tiny", "hello", 3, {}, "cd" * 16)
        row = _lines(spans, 1)[0]
    finally:
        httpd.shutdown()
        svc.stop()
    assert c["error"] is None and len(calls) >= 2
    assert row["push_time"] <= row["write_time"] <= calls[0]


def test_an_unwritable_span_path_does_not_raise(tmp_path, monkeypatch, capsys):
    from server.request import Request, SamplingParams
    from server.service import InferenceService
    from tests.tiny import tiny_runner

    monkeypatch.setenv("NANOSERVE_TTFT_SPANS", str(tmp_path / "no" / "such.jsonl"))
    svc = InferenceService(tiny_runner(), engine="paged", max_batch=2, num_blocks=64)
    try:
        svc.write_span(Request(1, "x", SamplingParams(max_tokens=1)), "t")
    finally:
        svc.stop()
    assert "NANOSERVE_TTFT_SPANS:" in capsys.readouterr().err


def test_no_variable_no_file(tmp_path, monkeypatch):
    from server.request import Request, SamplingParams
    from server.service import InferenceService
    from tests.tiny import tiny_runner

    monkeypatch.delenv("NANOSERVE_TTFT_SPANS", raising=False)
    svc = InferenceService(tiny_runner(), engine="paged", max_batch=2, num_blocks=64)
    try:
        assert svc.spans_path is None
        svc.write_span(Request(1, "x", SamplingParams(max_tokens=1)), "t")
    finally:
        svc.stop()
    assert list(tmp_path.iterdir()) == []


def test_the_summary_reads_each_order_directory(tmp_path):
    for order, pos in (("a", 0), ("b", 1)):
        d = tmp_path / order
        d.mkdir()
        good = {"client": {**_client(0.0, 0.8), "connected": 0.0, "headers": 0.0}}
        good["span"] = _span()
        good["legs"] = ts.legs(good["client"], good["span"])
        run = {
            "arm": "nanoserve_default",
            "position": pos,
            "floor_ms": [1.0],
            "floor_ms_p50": 1.0,
            "summary": ts.summarize_pass([good]),
            "rows": [good],
        }
        (d / "nanoserve_default.json").write_text(json.dumps(run))
        # client TTFTs 800, 800, 1400 ms: p50 800, mean 1000
        vrows = [{"client": {**good["client"], "first": f}} for f in (0.8, 0.8, 1.4)]
        v = {
            "arm": "vllm",
            "position": 1 - pos,
            "floor_ms": [1.0],
            "floor_ms_p50": 1.0,
            "summary": ts.summarize_pass(vrows),
            "rows": vrows,
            "vllm_means": {
                k: {
                    "n": 3 if order == "a" else 2,
                    "mean_ms": 600.0 if k == "ttft" else 1.0,
                }
                for k in ts.VLLM_HIST
            },
        }
        (d / "vllm.json").write_text(json.dumps(v))
    out = ts.summary([str(tmp_path / "a"), str(tmp_path / "b")])
    n = out["arms"]["nanoserve_default"]["runs"]
    assert [(r["order"], r["position"]) for r in n] == [("a", 0), ("b", 1)]
    assert n[0]["legs_ms_p50"]["total"] == pytest.approx(800.0)
    v = out["arms"]["vllm"]["runs"][0]
    assert v["ttft_ms_mean"] == pytest.approx(1000.0)
    assert v["outside_frontend_ms_mean"] == pytest.approx(400.0)
    assert v["vllm_n"]["ttft"] == 3 and v["vllm_n_matches"] is True
    v_b = out["arms"]["vllm"]["runs"][1]
    assert v_b["vllm_n"]["ttft"] == 2 and v_b["vllm_n_matches"] is False


def test_a_failed_scrape_gives_no_mean_and_no_match():
    m = ts.hist_means(None, ts.parse_histograms(METRICS % (1, 1, 1, 1, 1, 1)))
    assert all(v == {"n": None, "mean_ms": None} for v in m.values())


def _cargs():
    from bench import compare

    return compare.parse_args(
        [
            "--servers", "nanoserve_default", "nanoserve_prefix_default", "vllm",
            "--vllm-python", "/v/bin/python", "--engine", "paged_fused_graph_compiled",
            "--device", "cuda", "--model", "m", "--max-tokens", "128",
            "--workload", "short",
        ]
    )  # fmt: skip


def test_each_arm_builds_the_server_it_names():
    specs = {arm: ts.arm_spec(arm, _cargs(), f"/s/{arm}") for arm in ts.ARMS}
    assert specs["vllm"].cmd.count("--no-enable-prefix-caching") == 0
    assert specs["vllm_nopc"].cmd.count("--no-enable-prefix-caching") == 1
    assert specs["vllm_nopc"].name.endswith("-nopc")
    for a in ("vllm", "vllm_nopc"):
        cmd = specs[a].cmd
        assert cmd[cmd.index("--max-num-seqs") + 1] == "1"
        assert "NANOSERVE_TTFT_SPANS" not in specs[a].env
    for a in (
        "nanoserve_default",
        "nanoserve_default_gprefill",
        "nanoserve_prefix_default",
    ):
        cmd = specs[a].cmd
        assert cmd[cmd.index("--max-batch") + 1] == "1"
        assert specs[a].env["NANOSERVE_TTFT_SPANS"] == f"/s/{a}"
        assert ("--prefix-cache" in cmd) == (a == "nanoserve_prefix_default")
        assert cmd[cmd.index("--engine") + 1] == "paged_fused_graph_compiled"
    assert specs["nanoserve_default_gprefill"].env["NANOSERVE_GRAPH_PREFILL"] == "1"
    # as the profile session ran them: the captured prefill off, the
    # graphed engines' default before docs/gprefill_default.md
    for a in ("nanoserve_default", "nanoserve_prefix_default"):
        assert specs[a].env["NANOSERVE_GRAPH_PREFILL"] == "0"
        assert ts.ARMS[a][1] == {"NANOSERVE_GRAPH_PREFILL": "0"}
    assert ts.ARMS["vllm"][1] == {}


def test_the_schedule_warms_each_prompt_then_sends_all_of_them_passes_times():
    warm, measured = ts.schedule(8, 4)
    assert warm == list(range(8))
    assert measured == list(range(8)) * 4


def test_run_arm_warms_floors_scrapes_then_measures(tmp_path, monkeypatch):
    """run_arm, the servers and the network stubbed: what it starts, what it
    sends in what order, and where the two /metrics scrapes fall."""
    from bench import compare

    events, started = [], []

    class FakeServer:
        def __init__(self, spec, log):
            started.append(spec)
            self.info = {"fake": True}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_one(port, model, prompt, max_tokens, extra, trace_id, timeout=300.0):
        events.append(("one", compare.WORKLOADS["short"].index(prompt)))
        t = float(len(events))
        return {"trace_id": trace_id, "error": None, "send": t, "connected": t,
                "headers": t, "first": t + 0.5, "tokens": 1}  # fmt: skip

    def fake_scrape(port):
        events.append(("scrape",))
        n = sum(e[0] == "one" for e in events)
        return {"vllm:time_to_first_token_seconds": (n * 0.01, float(n))}

    monkeypatch.setattr(compare, "Server", FakeServer)
    monkeypatch.setattr(ts, "one", fake_one)
    monkeypatch.setattr(ts, "scrape", fake_scrape)
    monkeypatch.setattr(
        ts, "floor_ms", lambda port, n: events.append(("floor",)) or [1.0]
    )
    args = ts.parse_args(["run", "--arms", "vllm_nopc", "--out-dir", str(tmp_path)])
    out = ts.run_arm("vllm_nopc", args, _cargs(), 3)
    sent = [e[1] for e in events if e[0] == "one"]
    assert sent == list(range(8)) + list(range(8)) * 4
    kinds = [e[0] for e in events]
    assert kinds == ["one"] * 8 + ["floor", "scrape"] + ["one"] * 32 + ["scrape"]
    assert "--no-enable-prefix-caching" in started[0].cmd
    assert out["vllm_means"]["ttft"]["n"] == 32
    assert out["summary"]["requests"] == 32 and out["position"] == 3
    assert [r["prompt_id"] for r in out["rows"]] == list(range(8)) * 4
    assert [r["pass"] for r in out["rows"]] == [k // 8 for k in range(32)]

    # a nanoserve arm: the span file reaches the server and its reads join
    events.clear()
    started.clear()
    args = ts.parse_args(
        ["run", "--arms", "nanoserve_default_gprefill", "--out-dir", str(tmp_path)]
    )
    spans = tmp_path / "spans_nanoserve_default_gprefill.jsonl"
    spans.write_text("stale\n")  # a file from an earlier run is removed
    out = ts.run_arm("nanoserve_default_gprefill", args, _cargs(), 0)
    env = started[0].env
    assert env["NANOSERVE_TTFT_SPANS"] == str(spans)
    assert env["NANOSERVE_GRAPH_PREFILL"] == "1"
    assert not spans.exists() and "vllm_means" not in out
    assert out["summary"].get("joined") is None


def test_the_prompts_are_the_scored_cells():
    """The scored concurrency-1 cell (bench.compare from scripts/repro_t4.py)
    sends 8 requests a run, prompt i % 32, after 8 warm-up requests: prompts
    0 to 7, each served before. The profile warms the same 8 once each."""
    from bench import compare

    a = ts.parse_args(["run", "--arms", "vllm", "--out-dir", "x"])
    assert (a.prompts, a.passes) == (8, 4)
    assert compare.default_requests(1) == a.prompts
    repro = (ROOT / "scripts" / "repro_t4.py").read_text()
    assert "--warmup 8 " in repro
    assert len(ts.schedule(a.prompts, a.passes)[0]) == 8
    doc = (ROOT / "docs" / "ttft_profile.md").read_text()
    assert (
        f"first {a.prompts} short prompts, once each to warm up, then {a.passes} "
        "times over"
    ) in " ".join(doc.split())
    assert f"{a.prompts * a.passes} measured requests" in doc


def test_a_scrape_of_a_closed_port_is_none_not_empty():
    """None, so hist_means reports no mean, not one over the server's life."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert ts.scrape(port) is None
