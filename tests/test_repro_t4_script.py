"""scripts/repro_t4.py needs a GPU to run, but what it asks for can be
checked here: every server, engine and argument it hands bench.compare is
one bench.compare and serve.py accept, each ablation changes one thing from
the full configuration, and the parts run in the order the docstring says."""

from __future__ import annotations

import importlib.util
import os

import pytest

from bench import compare

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def repro():
    spec = importlib.util.spec_from_file_location(
        "repro_t4", os.path.join(ROOT, "scripts", "repro_t4.py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _engines() -> set[str]:
    with open(os.path.join(ROOT, "serve.py")) as f:
        src = f.read()
    block = src[src.index('"--engine"') :]
    block = block[block.index("choices=[") : block.index("]")]
    return {x.strip().strip('",') for x in block.split("\n")[1:] if x.strip()}


def test_every_ablation_is_a_server_and_engine_that_exist(repro):
    engines = _engines()
    assert "paged_fused_graph_compiled" in engines
    for name, (servers, engine, env) in repro.ABLATIONS.items():
        assert set(servers.split()) <= set(compare.SERVERS), name
        assert engine in engines, name
        assert all(k.startswith("NANOSERVE_") for k in env), name


def test_each_ablation_changes_one_thing_from_full(repro):
    full = repro.ABLATIONS["full"]
    for name, (servers, engine, env) in repro.ABLATIONS.items():
        if name == "full":
            continue
        changes = (servers != full[0]) + (engine != full[1])
        keys = set(env) | set(full[2])
        changes += sum(env.get(k) != full[2].get(k) for k in keys)
        assert changes == 1, name


@pytest.mark.parametrize("extra", ["SHARED", "SHORT", "PARITY"])
def test_bench_compare_accepts_what_the_script_passes(repro, extra):
    argv = [
        "--servers",
        "vllm",
        "nanoserve_prefix",
        "--vllm-python",
        "/x/bin/python",
        "--engine",
        repro.COMPILED,
        "--device",
        "cuda",
        "--model",
        repro.MODEL,
        "--warmup",
        "8",
        "--wait-quiet",
        "60",
        "--max-swap-gb",
        "0",
        *getattr(repro, extra).split(),
        "--out",
        "o.json",
        "--md",
        "o.md",
    ]
    a = compare.parse_args(argv)
    assert a.engine == repro.COMPILED and a.device == "cuda"


def test_parts_run_in_order_and_the_ablation_blocks_mirror(
    repro, monkeypatch, tmp_path
):
    calls = []
    monkeypatch.setattr(repro, "OUT", str(tmp_path))
    monkeypatch.setattr(repro, "PARTS", ["ablate", "headline", "summary"])
    monkeypatch.setattr(repro, "compare", lambda name, *a: calls.append(name) or 0)
    monkeypatch.setattr(repro, "sh", lambda cmd, *a, **k: calls.append(cmd) or 0)
    monkeypatch.setattr(repro, "emit", lambda *a: None)
    assert repro.main() == 0
    names = list(repro.ABLATIONS)
    assert calls[:2] == ["headline_vllm_first", "headline_nanoserve_first"]
    assert calls[2:12] == [f"ablate_{n}_a" for n in names] + [
        f"ablate_{n}_b" for n in reversed(names)
    ]
    assert calls[12].startswith(".venv/bin/python -m bench.repro_summary ")
    assert len(calls) == 13
