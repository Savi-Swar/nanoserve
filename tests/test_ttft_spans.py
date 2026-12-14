"""bench.ttft_spans and the server's opt-in clock reads (NANOSERVE_TTFT_SPANS):
the reads a streamed request leaves, the join by trace id, the legs, and
vLLM's histogram means."""

from __future__ import annotations

import json
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from bench import ttft_spans as ts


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


def test_a_streamed_request_leaves_its_reads_in_order_under_its_trace_id(served):
    port, spans = served
    tid = "ab" * 16
    c = ts.one(port, "tiny", "hello there", 6, {}, tid)
    assert c["error"] is None and c["tokens"] > 0
    # the handler writes the line after [DONE], which the client may beat
    deadline = time.monotonic() + 10
    while not spans.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    rows = [json.loads(line) for line in spans.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["trace_id"] == tid
    span = {k: rows[0][k] for k in ts.SPAN_READS}
    assert all(isinstance(v, float) for v in span.values()), span
    out = ts.legs(c, span)
    assert out is not None and all(v >= 0 for v in out.values())
    assert c["send"] <= c["connected"] <= c["sent"] <= c["headers"] <= c["first"]
    assert rows[0]["finish_time"] >= rows[0]["write_time"]
    assert rows[0]["output_tokens"] == 6 and rows[0]["status"] == "done"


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
        v = {
            "arm": "vllm",
            "position": 1 - pos,
            "floor_ms": [1.0],
            "floor_ms_p50": 1.0,
            "summary": ts.summarize_pass([{"client": good["client"]}]),
            "rows": [{"client": good["client"]}],
            "vllm_means": {
                k: {"n": 1, "mean_ms": 600.0 if k == "ttft" else 1.0}
                for k in ts.VLLM_HIST
            },
        }
        (d / "vllm.json").write_text(json.dumps(v))
    out = ts.summary([str(tmp_path / "a"), str(tmp_path / "b")])
    n = out["arms"]["nanoserve_default"]["runs"]
    assert [(r["order"], r["position"]) for r in n] == [("a", 0), ("b", 1)]
    assert n[0]["legs_ms_p50"]["total"] == pytest.approx(800.0)
    v = out["arms"]["vllm"]["runs"][0]
    assert v["outside_frontend_ms_mean"] == pytest.approx(200.0)


def test_each_arm_builds_the_server_it_names(tmp_path):
    from bench import compare

    cargs = compare.parse_args(
        [
            "--servers", "nanoserve_default", "nanoserve_prefix_default", "vllm",
            "--vllm-python", "/v/bin/python", "--engine", "paged_fused_graph_compiled",
            "--device", "cuda", "--model", "m", "--max-tokens", "128",
            "--workload", "short",
        ]
    )  # fmt: skip
    specs = {}
    for arm, (server, env) in ts.ARMS.items():
        if arm == "vllm_nopc":
            specs[arm] = compare.vllm_spec(cargs, 1, prefix_cache=False)
        else:
            specs[arm] = compare.server_spec(server, cargs, 1)
    assert specs["vllm"].cmd.count("--no-enable-prefix-caching") == 0
    assert specs["vllm_nopc"].cmd.count("--no-enable-prefix-caching") == 1
    assert specs["vllm"].cmd[specs["vllm"].cmd.index("--max-num-seqs") + 1] == "1"
    for a in ("nanoserve_default", "nanoserve_default_gprefill"):
        cmd = specs[a].cmd
        assert cmd[cmd.index("--max-batch") + 1] == "1"
        assert "--prefix-cache" not in cmd
    assert "--prefix-cache" in specs["nanoserve_prefix_default"].cmd
    assert ts.ARMS["nanoserve_default_gprefill"][1] == {"NANOSERVE_GRAPH_PREFILL": "1"}
    # the scored servers carry nothing extra
    assert ts.ARMS["nanoserve_default"][1] == ts.ARMS["vllm"][1] == {}


def test_the_prompts_are_the_scored_cells():
    """bench.compare at concurrency 1 sends 8 requests a run, prompt i % 32,
    after 8 warm-up requests: prompts 0 to 7, each served before."""
    from bench import compare

    a = ts.parse_args(["run", "--arms", "vllm", "--out-dir", "x"])
    assert (a.prompts, a.passes) == (8, 4)
    assert compare.default_requests(1) == a.prompts
    assert compare.parse_args(["--servers", "vllm"]).warmup <= a.prompts
