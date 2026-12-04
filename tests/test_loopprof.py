"""server.loopprof: per-batch means, atomic dumps, off unless asked for."""

from __future__ import annotations

import json

from server.loopprof import LoopProf


def test_off_without_env(monkeypatch):
    monkeypatch.delenv("NANOSERVE_LOOP_PROF", raising=False)
    assert LoopProf.from_env() is None


def test_means_per_batch_and_periodic_dump(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOSERVE_LOOP_PROF", str(tmp_path / "loop.json"))
    lp = LoopProf.from_env()
    lp.every = 2
    lp.record(8, admit=0.001, evict=0.0, step=0.018, deliver=0.003)
    assert not list(tmp_path.glob("loop.*.json"))  # not yet: every=2
    lp.record(8, admit=0.003, evict=0.0, step=0.020, deliver=0.005)
    (path,) = tmp_path.glob("loop.*.json")
    row = json.loads(path.read_text())["by_batch"]["8"]
    assert row["steps"] == 2
    assert (
        row["step_ms"] == 19.0 and row["deliver_ms"] == 4.0 and row["admit_ms"] == 2.0
    )
    assert row["loop_ms"] == 25.0
    assert not list(tmp_path.glob("*.tmp"))


def test_engine_records_steps_when_enabled(tmp_path, monkeypatch):
    from server.engine import PagedContinuousEngine
    from server.request import Request, SamplingParams
    from tests.tiny import tiny_runner

    monkeypatch.setenv("NANOSERVE_LOOP_PROF", str(tmp_path / "loop.json"))
    done = []
    eng = PagedContinuousEngine(
        tiny_runner(), on_finish=done.append, max_batch=4, num_blocks=64
    )
    eng.start()
    for i in range(3):
        eng.submit(
            Request(
                i,
                "hello",
                SamplingParams(max_tokens=5, temperature=0.0, ignore_eos=True),
            )
        )
    eng.stop()
    assert len(done) == 3
    (path,) = tmp_path.glob("loop.*.json")
    snap = json.loads(path.read_text())
    assert snap["steps"] == sum(r["steps"] for r in snap["by_batch"].values()) > 0
