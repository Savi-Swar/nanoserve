"""A finished stream wakes its reader at once. With only the done flag the
reader sat in q.get until its poll timeout, so every streamed response closed
up to 250 ms after its last token (bench/hostprof.py: about 4.6 ms of host
time per spec_graph step at concurrency 1 with earliest2-6, 54 steps per
request)."""

from __future__ import annotations

import threading
import time

from server.service import InferenceService, _Stream
from tests.tiny import tiny_runner


def _drain(svc, rid, st, out):
    out.extend(svc.stream_tokens(rid, st))


def test_reader_stops_at_the_end_marker_not_the_poll(monkeypatch):
    monkeypatch.setattr(_Stream, "POLL", 30.0)  # a missed wake-up would hang
    svc = InferenceService.__new__(InferenceService)
    svc._lock = threading.Lock()
    svc._streams = {}
    st = _Stream(8)
    got: list[str] = []
    t = threading.Thread(target=_drain, args=(svc, 1, st, got), daemon=True)
    t.start()
    st.q.put("a")
    st.q.put("b")
    st.finish("done")
    t.join(5)
    assert not t.is_alive()
    assert got == ["a", "b"]
    assert st.status == "done"


def test_marker_is_queued_after_status_and_done():
    """The reader can stop the moment it sees the marker and then reads
    st.status for the closing event, so finish() must record the status and
    set `done` before it queues the marker."""
    seen: list[tuple[str, bool]] = []
    st = _Stream(8)

    class Spy(type(st.q)):
        def put_nowait(self, item):
            seen.append((st.status, st.done.is_set()))
            super().put_nowait(item)

    st.q = Spy(maxsize=8)
    st.finish("cancelled")
    assert seen == [("cancelled", True)]


def test_full_buffer_falls_back_to_the_done_flag(monkeypatch):
    monkeypatch.setattr(_Stream, "POLL", 0.01)
    svc = InferenceService.__new__(InferenceService)
    svc._lock = threading.Lock()
    svc._streams = {}
    st = _Stream(2)
    st.q.put("a")
    st.q.put("b")
    st.finish("done")  # no room for the marker
    assert list(svc.stream_tokens(1, st)) == ["a", "b"]


def test_served_stream_closes_promptly(monkeypatch):
    """End to end on the tiny model: the stream's last piece and its close are
    not a poll apart."""
    monkeypatch.setattr(_Stream, "POLL", 30.0)
    svc = InferenceService(tiny_runner(), engine="continuous", max_batch=2)
    try:
        rid, st = svc.begin_stream("a b c d", max_tokens=8, ignore_eos=True)
        got: list[str] = []
        t = threading.Thread(target=_drain, args=(svc, rid, st, got), daemon=True)
        t0 = time.perf_counter()
        t.start()
        t.join(20)
        assert not t.is_alive(), "stream did not close after the request finished"
        assert time.perf_counter() - t0 < 20
        assert "".join(got)
    finally:
        svc.stop()
