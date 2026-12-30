"""bench/cancel_soak.py against the real service over the tiny model.

The soak's claims are zeros (no leaked block, no mismatch, no stuck round), so
each has a test where the zero is false: a pool that keeps a cancelled
request's blocks, a reference that is not what the server answers, and a
server that never goes quiet.
"""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer

import pytest

from bench import cancel_soak as cs
from tests.tiny import tiny_runner

BLOCKS = 512


def cfg(**over) -> dict:
    a = cs.parser().parse_args(["--url", "http://x"])
    c = cs.config(a)
    c.update(
        requests=240,
        round=80,
        concurrency=8,
        prompts=6,
        full_tokens=6,
        cancel_frac=0.3,
        cancel_tokens=48,
        cancel_read=3,
        oversize_frac=0.05,
        oversize_repeat=400,
        timeout_s=60.0,
        quiesce_s=30.0,
    )
    c.update(over)
    return c


@pytest.fixture
def served():
    from server.service import InferenceService, make_handler

    svc = InferenceService(
        tiny_runner(), engine="paged", max_batch=8, max_queue=64, num_blocks=BLOCKS
    )
    ThreadingHTTPServer.request_queue_size = 128
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield svc, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    svc.stop()


def test_the_request_plan_is_a_function_of_seed_and_index():
    c = cfg()
    a = [cs.spec(0, i, c) for i in range(2000)]
    assert a == [cs.spec(0, i, c) for i in range(2000)]
    assert a != [cs.spec(1, i, c) for i in range(2000)]
    kinds = [s["kind"] for s in a]
    assert 0.25 < kinds.count("cancel") / 2000 < 0.35
    assert 0.03 < kinds.count("oversize") / 2000 < 0.08
    assert all(1 <= s["read"] <= c["cancel_read"] for s in a if s["kind"] == "cancel")
    assert len(set(cs.prompts(64, 0))) == 64 and cs.prompts(64, 0) == cs.prompts(64, 0)


def test_a_clean_soak_has_no_leak_no_mismatch_and_real_cancels(served, tmp_path):
    svc, url = served
    out = tmp_path / "soak.json"
    doc = cs.Soak(url, cfg(), str(out), log=lambda *_: None).run()
    t = doc["totals"]
    assert cs.failed(doc) == [], (cs.failed(doc), doc["anomalies"][:3])
    assert doc["complete"] and t["requests"] == 240 and t["rounds"] == 3
    # the server itself cancelled requests mid-stream, not only the client
    assert t["client"]["cancel_hung_up"] > 20
    assert t["server"]["cancelled"] > 20
    assert t["server"]["cancelled"] <= t["client"]["cancel_hung_up"]
    assert t["client"]["oversize"] > 0
    assert t["client"]["oversize_refused"] == t["client"]["oversize"]
    # today the server answers a prompt it cannot hold with an empty 200 stream
    assert t["client"]["oversize_empty_200"] == t["client"]["oversize"]
    assert t["client"]["full_match"] == t["client"]["full_ok"] == t["client"]["full"]
    for row in doc["rounds"]:
        assert row["kv_blocks_total"] == BLOCKS and row["leaked_blocks"] == 0
        assert row["went_quiet"] and row["canary_ok"]
    assert svc.engine.state.alloc.num_free == BLOCKS
    # the file on disk is the returned document, written after the last round
    import json

    assert json.loads(out.read_text()) == doc


def test_a_pool_that_keeps_cancelled_blocks_is_reported(served):
    svc, url = served
    alloc = svc.engine.state.alloc
    real = alloc.free_seq
    kept = []

    def leaky(sid, *a, **k):
        req_cancelled = len(kept) < 3 and alloc.tables.get(sid)
        if req_cancelled and threading.current_thread() is not threading.main_thread():
            # keep the first three freed sequences' blocks out of the pool
            kept.append(alloc.tables.pop(sid))
            return None
        return real(sid, *a, **k)

    alloc.free_seq = leaky
    doc = cs.Soak(url, cfg(requests=80, round=80), None, log=lambda *_: None).run()
    why = cs.failed(doc)
    assert doc["rounds"][0]["leaked_blocks"] == sum(len(t) for t in kept) > 0
    assert any("KV blocks not free" in w for w in why), why


def test_a_wrong_reference_is_reported_as_mismatches(served):
    _, url = served
    s = cs.Soak(
        url, cfg(requests=80, round=80, cancel_frac=0.0, oversize_frac=0.0), None
    )
    s.log = lambda *_: None
    real = s.reference

    def tampered():
        real()
        s.ref[0] = s.ref[0] + "x"

    s.reference = tampered
    doc = s.run()
    hit = [m for m in doc["mismatches"] if m["prompt"] == 0]
    # the canary of round 0 uses prompt 0 too
    assert hit and doc["totals"]["mismatched_requests"] == sum(m["count"] for m in hit)
    assert doc["totals"]["canary_failures"] == 1
    assert any("differ from the reference" in w for w in cs.failed(doc))


def test_a_server_that_never_goes_quiet_stops_the_run(served, monkeypatch):
    _, url = served
    real = cs.metrics

    def busy(base, timeout=20.0):
        m = real(base, timeout)
        m["nanoserve_queue_depth"] = 1.0
        return m

    monkeypatch.setattr(cs, "metrics", busy)
    doc = cs.Soak(
        url, cfg(requests=160, round=80, quiesce_s=0.3), None, log=lambda *_: None
    ).run()
    assert not doc["complete"] and doc["stopped"] == "a round did not go quiet"
    assert doc["totals"]["rounds"] == 1
    assert any("never went quiet" in w for w in cs.failed(doc))


def test_the_time_cap_marks_the_run_incomplete(served):
    _, url = served
    s = cs.Soak(
        url, cfg(requests=160, round=80, time_cap_s=1e-9), None, log=lambda *_: None
    )
    doc = s.run()
    assert not doc["complete"] and doc["stopped"] == "time cap" and doc["rounds"] == []
    assert cs.failed(doc)[0] == "incomplete: time cap"


def test_anomalies_are_counted_past_the_kept_detail():
    s = cs.Soak("http://127.0.0.1:1", cfg(), None, log=lambda *_: None)
    for i in range(250):
        s._anomaly(0, {"i": i, "kind": "full", "code": 500, "err": None})
    assert len(s.anomalies) == 200 and s.totals()["anomalies"] == 250
    doc = {
        "complete": True,
        "stopped": None,
        "totals": s.totals(),
        "anomalies": s.anomalies,
    }
    assert "250 request(s) ended in an unexpected way" in cs.failed(doc)
