"""A cancel that arrives after its request finished leaves nothing behind.

The handler cancels when a write to the client fails, and the last write can
fail after the engine is done with the request. The id then stayed in the
engine's table of cancels for good.
"""

from __future__ import annotations

import time

import pytest

from server.engine import Engine
from server.request import Request, SamplingParams
from server.service import InferenceService
from tests.tiny import tiny_runner

ENGINES = ("continuous", "paged", "spec_cont", "spec_draft")


@pytest.fixture(params=ENGINES)
def svc(request):
    kw = {"draft_model": tiny_runner()} if request.param == "spec_draft" else {}
    s = InferenceService(tiny_runner(), engine=request.param, max_batch=4, **kw)
    yield s
    s.stop()


def wait(cond, s=20.0):
    end = time.monotonic() + s
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


def test_a_cancel_after_the_finish_is_dropped(svc):
    for _ in range(3):
        rid, st = svc.begin_stream("hello there", 4, ignore_eos=True)
        list(svc.stream_tokens(rid, st))
        wait(lambda: svc.queue_depth() == 0)
        svc.cancel(rid)
    assert svc.engine._cancelled == {} and svc.engine._live == set()
    rid, st = svc.begin_stream("hello there", 4, ignore_eos=True)
    assert len("".join(svc.stream_tokens(rid, st))) > 0 and st.req.status == "done"


def test_a_cancel_during_the_request_still_ends_it(svc):
    rid, st = svc.begin_stream("hello there", 200, ignore_eos=True)
    next(iter(svc.stream_tokens(rid, st)))
    svc.cancel(rid)
    wait(lambda: svc.queue_depth() == 0)
    assert st.req.status == "cancelled" and st.req.num_output < 200
    assert svc.engine._cancelled == {} and svc.engine._live == set()


def _req(rid):
    return Request(rid, "x", SamplingParams(max_tokens=1))


def test_a_cancel_the_worker_never_reaped_goes_with_the_finish():
    """It arrived while the request's last step ran."""
    seen = []
    eng = Engine(None, on_finish=seen.append)
    a, b = _req(1), _req(2)
    eng.submit(a)
    eng.submit(b)
    eng.cancel(1)
    eng.cancel(2)
    eng.on_finish(a)
    assert eng._cancelled == {2: "cancelled"} and eng._live == {2} and seen == [a]
    eng.cancel(1)
    assert eng._cancelled == {2: "cancelled"}


def test_a_callback_assigned_later_is_called_and_the_id_still_goes():
    """The benches assign eng.on_finish after they build the engine."""
    first, second = [], []
    eng = Engine(None, on_finish=first.append)
    eng.on_finish = second.append
    a = _req(1)
    eng.submit(a)
    eng.on_finish(a)
    assert (first, second) == ([], [a]) and eng._live == set()


def test_the_callback_runs_after_the_cleanup_and_outside_the_lock():
    """So it may cancel or submit, and a cancel from it cannot come back."""
    eng = Engine(None)
    a, seen = _req(1), []

    def callback(r):
        seen.append((eng._lock.locked(), set(eng._live), dict(eng._cancelled)))
        if not eng._lock.locked():
            eng.cancel(r.id)
            eng.submit(_req(2))

    eng.on_finish = callback
    eng.submit(a)
    eng.cancel(1)
    eng.on_finish(a)
    assert seen == [(False, set(), {})]
    assert eng._cancelled == {} and eng._live == {2}


def test_an_id_is_live_before_the_worker_can_see_it():
    """Else a fast worker finishes it first, and it stays live for good."""
    eng = Engine(None)
    seen, put = [], eng._q.put
    eng._q.put = lambda r: (seen.append(r.id in eng._live), put(r))
    eng.submit(_req(1))
    assert seen == [True]
