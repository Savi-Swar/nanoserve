"""bench/hostprof.py's oracle state: spec_graph's host code over a scripted
greedy output takes exactly the replayed steps and emits the reference."""

from __future__ import annotations

import random
import time

import pytest

from bench import hostprof as hp
from server.request import Request, SamplingParams


class _Tok:
    eos_token_id = 0


def _refs(n=6, plen=40, olen=48, seed=0):
    rng = random.Random(seed)
    refs = {}
    for _ in range(n):
        base = [rng.randrange(1, 9) for _ in range(12)]
        prompt = (base * 4)[:plen]
        # copy-heavy output, as in grounded-edit
        out = [
            base[(i + 3) % 12] if rng.random() < 0.85 else rng.randrange(1, 9)
            for i in range(olen)
        ]
        refs[tuple(prompt)] = out
    return refs


def _runner():
    m = hp.StubRunner.__new__(hp.StubRunner)
    m.eos_id = 0
    m.tokenizer = _Tok()
    return m


@pytest.mark.parametrize("C", [1, 3])
@pytest.mark.parametrize("lookup", ["recent3", "earliest2-6"])
def test_oracle_state_emits_the_reference_in_the_replayed_steps(C, lookup):
    refs = _refs()
    olen = len(next(iter(refs.values())))
    st = hp.OracleSpecState(_runner(), refs, 0.0, 0.0, False, lookup)
    sp = SamplingParams(max_tokens=olen, temperature=0.0, ignore_eos=True)
    reqs = [Request(i, "", sp, prompt_ids=list(p)) for i, p in enumerate(refs)]
    todo, done = list(reqs), []
    while todo or st.size:
        while todo and st.size < C:
            st.add([todo.pop(0)])
        fin = st.step()
        done += [st.reqs[i] for i in fin]
        if fin:
            st.evict(fin)
    assert len(done) == len(reqs)
    for r in reqs:
        assert r.output_tokens == refs[tuple(r.prompt_ids)]
    assert st.row_steps == hp.replay_steps(refs, lookup)
    assert st.draft_accepted > 0


def test_unknown_prompt_is_an_error():
    st = hp.OracleSpecState(_runner(), _refs(), 0.0, 0.0, False)
    sp = SamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True)
    with pytest.raises(KeyError):
        st.add([Request(0, "", sp, prompt_ids=[1, 2, 3])])


@pytest.mark.parametrize("hold", [False, True])
def test_wait_reports_the_time_it_took(hold):
    # timer slack (and background QoS) can stretch it, so only the floor
    # and the report are checked
    t = time.perf_counter()
    took = hp.wait(0.02, hold)
    el = time.perf_counter() - t
    assert took >= 0.018
    assert took <= el
    assert hp.wait(0.0, hold) == 0.0


def test_engine_only_counts_steps_and_host_time():
    refs = _refs()
    eo = hp.engine_only(
        refs, 1, 0.0, 0.0, "earliest2-6", len(next(iter(refs.values())))
    )
    assert eo["steps"] == hp.replay_steps(refs, "earliest2-6")
    assert eo["host_ms_per_step"] >= 0
    # with no waits, the host time is the whole wall time
    assert eo["host_ms_per_step"] == pytest.approx(1e3 * eo["wall_s"] / eo["steps"])


def test_spec_engine_loop_writes_a_loop_profile(tmp_path, monkeypatch):
    """NANOSERVE_LOOP_PROF reaches the speculative engine loop: per-batch
    admit / evict / step / deliver totals, written at shutdown."""
    import glob
    import json
    import threading

    monkeypatch.setenv("NANOSERVE_LOOP_PROF", str(tmp_path / "loop.json"))
    refs = _refs()
    olen = len(next(iter(refs.values())))
    done = threading.Event()
    finished = []

    def on_finish(r):
        finished.append(r)
        if len(finished) == len(refs):
            done.set()

    eng = hp.oracle_engine(refs, 0.001, 0.0, False)(
        _runner(), on_finish=on_finish, max_batch=2, lookup="earliest2-6"
    )
    eng.start()
    sp = SamplingParams(max_tokens=olen, temperature=0.0, ignore_eos=True)
    for i, p in enumerate(refs):
        eng.submit(Request(i, "", sp, prompt_ids=list(p)))
    assert done.wait(30)
    eng.stop()
    (path,) = glob.glob(str(tmp_path / "loop.*.json"))
    prof = json.load(open(path))
    assert prof["steps"] == eng.state.forwards
    assert set(prof["by_batch"]) <= {"1", "2"}
    row = next(iter(prof["by_batch"].values()))
    assert row["step_ms"] >= 1.0  # the 1 ms forward wait is inside 'step'


def test_a_busy_port_is_refused():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert not hp.port_is_free(port)
        with pytest.raises(SystemExit, match="in use"):
            hp.measure(hp.parse_args(["--port", str(port), "--ignore-memory"]))
    assert hp.port_is_free(hp.free_port())


def test_memory_gate_reports_a_reading():
    ok, line = hp.memory_gate()
    assert isinstance(ok, bool) and line


def test_legacy_stream_close_restores_the_poll_wait(monkeypatch):
    """--legacy-stream-close reproduces the pre-fix close: no end marker, so
    the reader leaves only at a poll timeout."""
    import server.service as service

    monkeypatch.setattr(service._Stream, "finish", service._Stream.finish)
    monkeypatch.setattr(service._Stream, "POLL", 0.2)
    hp.legacy_stream_close(service)
    st = service._Stream(8)
    st.finish("done")
    assert st.done.is_set() and st.status == "done" and st.q.empty()
    svc = service.InferenceService.__new__(service.InferenceService)
    svc._lock = __import__("threading").Lock()
    svc._streams = {}
    t0 = time.perf_counter()
    assert list(svc.stream_tokens(1, st)) == []
    assert time.perf_counter() - t0 >= 0.15


def _args(*extra):
    return hp.parse_args(["--port", "1234", *extra])


@pytest.mark.parametrize("legacy", [False, True])
def test_server_command_carries_the_legacy_flag(legacy):
    a = _args(*(["--legacy-stream-close"] if legacy else []))
    cmd = hp.server_cmd(a, "release", 4, 25.9)
    assert ("--legacy-stream-close" in cmd) is legacy
    sub = hp.parse_args(cmd[cmd.index("--serve") :])
    assert sub.serve and sub.legacy_stream_close is legacy
    assert (sub.max_batch, sub.forward_ms, sub.gil) == (4, 25.9, "release")


@pytest.mark.parametrize("legacy", [False, True])
def test_serve_applies_the_legacy_flag(legacy, monkeypatch):
    """serve() installs the pre-fix close only when asked; the server parts
    are stubbed so it returns at once."""
    import http.server

    import server.service as service

    calls = []
    monkeypatch.setattr(hp, "legacy_stream_close", lambda m: calls.append(m))
    monkeypatch.setattr(hp, "load_refs", lambda path: {})
    monkeypatch.setattr(hp, "oracle_engine", lambda *a, **k: object)
    monkeypatch.setattr(hp, "StubRunner", lambda model: None)

    class Svc:
        def __init__(self, *a, **k):
            pass

        def stop(self):
            pass

    class Httpd:
        def __init__(self, *a, **k):
            pass

        def serve_forever(self):
            pass

    # serve() swaps its oracle engine into service.ENGINES; restore the
    # registry afterwards, or later tests get `object` as spec_graph
    monkeypatch.setattr(service, "ENGINES", dict(service.ENGINES))
    monkeypatch.setattr(service, "InferenceService", Svc)
    monkeypatch.setattr(service, "make_handler", lambda svc: object)
    monkeypatch.setattr(http.server, "ThreadingHTTPServer", Httpd)
    a = _args("--serve", *(["--legacy-stream-close"] if legacy else []))
    assert hp.serve(a) == 0
    assert calls == ([service] if legacy else [])
