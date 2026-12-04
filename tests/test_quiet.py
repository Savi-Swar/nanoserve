"""bench.quiet.gate: no wait unless NANOSERVE_MAX_LOAD is set; with it, the
row waits through bench.compare.wait_quiet and records whether it was met."""

import bench.compare
from bench import quiet


def test_unset_records_the_load_and_does_not_wait(monkeypatch):
    monkeypatch.delenv("NANOSERVE_MAX_LOAD", raising=False)
    monkeypatch.setattr(bench.compare, "wait_quiet", lambda *a: 1 / 0)
    g = quiet.gate("x")
    assert set(g) == {"load_1m_at_start"}


def test_set_waits_with_the_limit_and_records_the_outcome(monkeypatch):
    seen = {}

    def fake_wait(max_load, max_cpu, max_mem, max_wait, label):
        seen.update(max_load=max_load, max_cpu=max_cpu, max_mem=max_mem, wait=max_wait)
        return 12.34

    monkeypatch.setenv("NANOSERVE_MAX_LOAD", "2.5")
    monkeypatch.setenv("NANOSERVE_MAX_WAIT", "60")
    monkeypatch.setattr(bench.compare, "wait_quiet", fake_wait)
    monkeypatch.setattr(quiet.os, "getloadavg", lambda: (1.9, 2.0, 2.0))
    g = quiet.gate("row")
    assert seen == {"max_load": 2.5, "max_cpu": 50.0, "max_mem": 1024.0, "wait": 60.0}
    assert g == {
        "load_1m_at_start": 1.9,
        "waited_s": 12.3,
        "max_load": 2.5,
        "gate_met": True,
    }
    monkeypatch.setattr(quiet.os, "getloadavg", lambda: (3.1, 2.0, 2.0))
    assert quiet.gate("row")["gate_met"] is False
