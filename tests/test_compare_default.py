"""nanoserve_default in bench.compare: the plain nanoserve server with the
engine's defaults, no prefix cache. It is the rule-on arm of an A/B against
`nanoserve` (which sets every flag off) on an engine that serves without the
prefix cache, like the Mac demo's `paged` engine."""

from __future__ import annotations

import os

import pytest

from bench import compare


def _args(engine="paged"):
    return compare.parse_args(
        ["--servers", "nanoserve", "--engine", engine, "--workload", "short"]
    )


@pytest.mark.parametrize("engine", ["paged", "paged_fused_graph_compiled"])
def test_it_is_nanoserve_with_the_engine_defaults(engine):
    a = _args(engine)
    off = compare.server_spec("nanoserve", a, 4)
    on = compare.server_spec("nanoserve_default", a, 4)
    assert on.cmd == off.cmd and "--prefix-cache" not in on.cmd
    assert off.name == f"nanoserve/{engine}"
    assert on.name == f"nanoserve/{engine}+prefill_first+skip_idle"
    assert off.env == {
        "NANOSERVE_PREFILL_FIRST": "0",
        "NANOSERVE_PACKED_PREFILL": "0",
        "NANOSERVE_SKIP_IDLE_STEP": "0",
        "NANOSERVE_PACKED_ATTN": "mask",
    }
    assert on.env == off.env | {
        "NANOSERVE_PREFILL_FIRST": "1",
        "NANOSERVE_SKIP_IDLE_STEP": "1",
    }
    assert "nanoserve_default" in compare.SERVERS


def test_its_env_is_what_the_engine_runs_unset():
    import server.engine as eng
    import server.packed_attention as pa
    import server.paged_exec as pe

    keys = (
        "NANOSERVE_PREFILL_FIRST",
        "NANOSERVE_PACKED_PREFILL",
        "NANOSERVE_SKIP_IDLE_STEP",
        "NANOSERVE_PACKED_ATTN",
    )
    if any(k in os.environ for k in keys):
        pytest.skip("a flag is set in this environment")
    env = compare.server_spec("nanoserve_default", _args(), 4).env
    assert env == {
        "NANOSERVE_PREFILL_FIRST": "1" if eng.PREFILL_FIRST else "0",
        "NANOSERVE_PACKED_PREFILL": "1" if pe.packed_prefill_enabled() else "0",
        "NANOSERVE_SKIP_IDLE_STEP": "1" if eng.SKIP_IDLE_STEP else "0",
        "NANOSERVE_PACKED_ATTN": pa.packed_attn_mode(),
    }
