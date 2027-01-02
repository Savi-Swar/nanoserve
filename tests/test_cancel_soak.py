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
    assert t["slot_metrics_seen"] and t["rounds_with_slots_held"] == 0
    assert doc["baseline"]["kv_blocks_free"] == BLOCKS
    assert t["client"]["full_match"] == t["client"]["full_ok"] == t["client"]["full"]
    for row in doc["rounds"]:
        assert row["kv_blocks_total"] == BLOCKS and row["leaked_blocks"] == 0
        assert row["went_quiet"] and row["canary_ok"]
        assert all(row[k] == 0 for k in cs.SLOTS)
    assert svc.engine.state.alloc.num_free == BLOCKS
    # the file on disk is the returned document, written after the last round
    import json

    assert json.loads(out.read_text()) == doc


def test_a_pool_that_keeps_cancelled_blocks_is_reported(served, monkeypatch):
    svc, url = served
    alloc = svc.engine.state.alloc
    real = alloc.free_seq
    kept = []
    before = cs.Soak.state
    ready = []

    def state(self):  # leak only once the baseline is taken
        got = before(self)
        ready.append(1)
        return got

    monkeypatch.setattr(cs.Soak, "state", state)

    def leaky(sid, *a, **k):
        req_cancelled = ready and len(kept) < 3 and alloc.tables.get(sid)
        if req_cancelled and threading.current_thread() is not threading.main_thread():
            # keep the first three freed sequences' blocks out of the pool
            kept.append(alloc.tables.pop(sid))
            return None
        return real(sid, *a, **k)

    alloc.free_seq = leaky
    doc = cs.Soak(url, cfg(requests=80, round=80), None, log=lambda *_: None).run()
    why = cs.failed(doc)
    assert doc["rounds"][0]["leaked_blocks"] == sum(len(t) for t in kept) > 0
    assert any("free KV blocks it started with" in w for w in why), why


def test_blocks_lost_before_the_soak_are_the_baseline(served):
    """A graphed engine keeps a block for itself: that is not a leak."""
    svc, url = served
    alloc = svc.engine.state.alloc
    alloc.add_seq(-7, 1)  # as PagedState does for its scratch block
    doc = cs.Soak(url, cfg(requests=80, round=80), None, log=lambda *_: None).run()
    assert doc["baseline"]["kv_blocks_free"] == BLOCKS - 1
    assert doc["rounds"][0]["leaked_blocks"] == 0 and cs.failed(doc) == []


def _rows(**over):
    """A finished document whose one round is clean but for `over`."""
    s = cs.Soak("http://127.0.0.1:1", cfg(), None, log=lambda *_: None)
    row = {
        "requests": 1,
        "seconds": 1.0,
        "client": {},
        "server": {},
        "went_quiet": True,
        "leaked_blocks": 0,
        "unfinished": 0,
        "cancels_pending": 0.0,
        "request_entries": 0.0,
        "canary_ok": True,
    }
    s.rounds.append({**row, **over})
    return {"complete": True, "stopped": None, "totals": s.totals()}


@pytest.mark.parametrize(
    "over,word",
    [
        ({"leaked_blocks": 3}, "worst +3"),
        ({"leaked_blocks": -2}, "worst -2"),  # freed twice
        ({"leaked_blocks": None}, "no KV pool metric"),
        ({"unfinished": 1}, "slot held"),
        ({"cancels_pending": 1.0}, "slot held"),
        ({"cancels_pending": None}, "no slot metrics"),
        ({"request_entries": 1.0}, "slot held"),
        ({"request_entries": None}, "no slot metrics"),
        ({"unfinished": None}, "no slot metrics"),
        ({"canary_ok": False}, "canary"),
        ({"went_quiet": False}, "never went quiet"),
    ],
)
def test_each_invariant_fails_alone(over, word):
    assert cs.failed(_rows()) == []
    (why,) = cs.failed(_rows(**over))
    assert word in why


def test_a_stale_cancel_shows_in_the_metrics_and_fails_the_run(served):
    svc, url = served
    s = cs.Soak(url, cfg(requests=80, round=80), None, log=lambda *_: None)
    real = s.round

    def late(*a):
        svc.engine._cancelled[10**9] = "cancelled"
        return real(*a)

    s.round = late
    doc = s.run()
    assert doc["rounds"][0]["cancels_pending"] == 1
    assert any("slot held" in w for w in cs.failed(doc))


@pytest.mark.parametrize("where", ["_live", "_tracks", "_streams", "_events"])
def test_one_entry_left_in_any_table_of_requests_fails_the_run(served, where):
    """One small object a request would pass the resident-memory bound."""
    svc, url = served
    s = cs.Soak(url, cfg(requests=80, round=80), None, log=lambda *_: None)
    real = s.round

    def leak(*a):
        if where == "_live":
            svc.engine._live.add(10**9)
        else:
            getattr(svc, where)[10**9] = None
        return real(*a)

    s.round = leak
    doc = s.run()
    assert doc["rounds"][0]["request_entries"] == 1
    assert len(cs.failed(doc)) == 1 and "slot held" in cs.failed(doc)[0]
    if where == "_tracks":
        svc._tracks.clear()


def test_entries_that_go_while_it_waits_are_not_held(monkeypatch):
    s = cs.Soak("http://127.0.0.1:1", cfg(), None, log=lambda *_: None)
    left = [2.0, 1.0, 0.0]
    monkeypatch.setattr(cs, "quiesce", lambda *a: ({"nanoserve_request_entries": 3}, 1))
    monkeypatch.setattr(
        cs, "metrics", lambda *a: {"nanoserve_request_entries": left.pop(0)}
    )
    monkeypatch.setattr(cs.time, "sleep", lambda s: None)
    monkeypatch.setattr(s, "canary", lambda: True)
    assert s.state()[0]["request_entries"] == 0.0 and left == []


def test_the_gpu_reading_comes_after_the_canary_and_the_blocks_before(monkeypatch):
    """So the last batch behind the allocated bytes is the same every round."""
    s = cs.Soak("http://127.0.0.1:1", cfg(), None, log=lambda *_: None)
    ran = []
    monkeypatch.setattr(s, "canary", lambda: ran.append(1) or True)

    def quiesce(*a):
        n = len(ran)
        return {
            "nanoserve_kv_blocks_free": 10 + n,
            "nanoserve_cuda_memory_allocated_bytes": 100 + n,
            "nanoserve_request_entries": 0,
        }, True

    monkeypatch.setattr(cs, "quiesce", quiesce)
    held, _, quiet = s.state()
    assert quiet and held["kv_blocks_free"] == 10 and held["cuda_allocated"] == 101


@pytest.mark.parametrize("code,pieces,done", [(200, [], True), (503, [], False)])
def test_a_too_long_prompt_must_get_a_400(monkeypatch, code, pieces, done):
    s = cs.Soak("http://127.0.0.1:1", cfg(), None, log=lambda *_: None)
    sp = {"i": 0, "kind": "oversize", "prompt": 0, "max_tokens": 4}
    monkeypatch.setattr(cs, "call", lambda *a: (code, pieces, done, None))
    assert not s.one(sp)["ok"]
    monkeypatch.setattr(cs, "call", lambda *a: (400, [], False, None))
    assert s.one(sp)["ok"]


def test_the_process_reading(tmp_path):
    none = {"rss_kib": None, "threads": None, "fds": None}
    assert cs.process(None) == none and cs.process(7, str(tmp_path)) == none
    d = tmp_path / "7"
    (d / "fd").mkdir(parents=True)
    for i in range(3):
        (d / "fd" / str(i)).touch()
    (d / "status").write_text("Name:\tx\nVmRSS:\t  2048 kB\nThreads:\t35\n")
    assert cs.process(7, str(tmp_path)) == {"rss_kib": 2048, "threads": 35, "fds": 3}


def test_a_thread_on_its_way_out_is_not_a_leak(monkeypatch):
    def reads(*threads):
        it = iter(threads)
        monkeypatch.setattr(
            cs, "process", lambda pid: {"rss_kib": 9, "threads": next(it), "fds": 6}
        )
        return cs.settled(7, reads=3, gap_s=0)

    assert reads(8, 7, 8) == {"rss_kib": 9, "threads": 7, "fds": 6}
    assert reads(8, 8, 8)["threads"] == 8  # one that stays is one
    assert reads(8, None, 8)["threads"] is None
    monkeypatch.undo()
    assert set(cs.settled(None).values()) == {None}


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
    real, real_round, started = cs.metrics, cs.Soak.round, []

    def busy(base, timeout=20.0):
        m = real(base, timeout)
        if started:
            m["nanoserve_queue_depth"] = 1.0
        return m

    def round_(self, *a):
        started.append(1)
        return real_round(self, *a)

    monkeypatch.setattr(cs.Soak, "round", round_)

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


def test_the_cuda_gauge_reports_allocated_bytes_only_on_cuda(served, monkeypatch):
    import torch

    svc, url = served
    assert "nanoserve_cuda_memory_allocated_bytes" not in cs.metrics(url)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda i: 100 + i)
    monkeypatch.setattr(svc.m, "device", "cuda:0")
    assert cs.metrics(url)["nanoserve_cuda_memory_allocated_bytes"] == 201
