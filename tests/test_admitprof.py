"""bench.admitprof on the tiny model: bursts with the prefill-first rule off
and on, the admission split on both paths, the batch-1 step."""

from __future__ import annotations

import pytest

from bench import admitprof as ap
from tests.tiny import tiny_runner

SHORT = [f"short prompt number {i}" for i in range(8)]
# a shared prefix past PREFIX_MIN_TOKENS (128; the byte tokenizer gives one
# token per character)
SHARED = ["You are a careful assistant. " * 6 + f"Question {i}?" for i in range(8)]


@pytest.fixture(scope="module")
def svc():
    s = ap.make_service(tiny_runner(), "paged", max_batch=8, num_blocks=256)
    yield s
    s.engine.stop()


def test_until_full_stops_at_the_first_full_step():
    ev = [("add", 1), ("step", 1), ("add", 3), ("step", 4), ("step", 4)]
    assert ap.until_full(ev, 4) == ev[:4]


def test_bursts_off_and_on(svc):
    rows = ap.run_bursts(svc, {"short": SHORT}, [4], reps=2, spread_ms=5.0, tokens=4)
    assert len(rows) == 4 and [r["prefill_first"] for r in rows] == [False, True] * 2
    for r in rows:
        assert len(r["ttft_ms"]) == 4 and all(t > 0 for t in r["ttft_ms"])
        # every request admitted once; on the tiny model early requests can
        # finish before the last arrive, so the batch need not fill
        assert sum(r["prefills"]) == 4 and r["statuses"] == ["done"]
        assert r["events"][0] == ["add", r["prefills"][0]]
    summ = ap.summarize_bursts(rows)
    assert [(s["c"], s["prefill_first"], s["bursts"]) for s in summ] == [
        (4, False, 2),
        (4, True, 2),
    ]
    assert svc.engine.prefill_first is False


def test_split_miss_and_hit(svc):
    model, st = svc.m, svc.engine.state
    svc.generate(SHARED[0], max_tokens=2, ignore_eos=True)  # cache the prefix
    miss = ap.split(model, st, SHORT, "miss", 3, reps=2)
    hit = ap.split(model, st, SHARED, "hit", 3, reps=2)
    assert st.size == 0
    assert miss["cached_tokens"] == [0, 0, 0] and "gather" not in miss["phases_ms"]
    assert all(c > 0 for c in hit["cached_tokens"]) and "gather" in hit["phases_ms"]
    for r in (miss, hit):
        assert r["admit_ms_min"] <= r["admit_ms_median"] <= r["admit_ms_max"]
        assert r["phases_ms"]["forward_eager"] > 0 and r["phases_ms"]["kv_write"] > 0
        assert r["phase_calls"]["forward_eager"] == 1
        assert r["instrumented_ms"] >= sum(r["phases_ms"].values())
    # the timers are gone afterwards
    import server.paged_exec as pe

    assert not isinstance(pe._sample_batch, ap.Timed)
    assert "forward" not in vars(st.m.model) and "gather_batch" not in vars(st.store)


def test_step_b1(svc):
    r = ap.step_b1(svc.m, svc.engine.state, SHORT[0], reps=3)
    assert r["step_ms_min"] <= r["step_ms_median"] <= r["step_ms_max"]
    assert svc.engine.state.size == 0


def test_event_log_restores_the_state(svc):
    st = svc.engine.state
    with ap.EventLog(st) as log:
        svc.generate(SHORT[1], max_tokens=3, ignore_eos=True)
    assert log.events[0] == ("add", 1) and ("step", 1) in log.events
    assert "add" not in vars(st) and "step" not in vars(st)
