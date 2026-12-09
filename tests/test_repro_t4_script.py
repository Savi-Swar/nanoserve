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
    monkeypatch.setattr(repro.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    assert repro.main() == 0
    names = list(repro.ABLATIONS)
    assert calls[:2] == ["headline_vllm_first", "headline_nanoserve_first"]
    assert calls[2:12] == [f"ablate_{n}_a" for n in names] + [
        f"ablate_{n}_b" for n in reversed(names)
    ]
    assert calls[12].startswith(".venv/bin/python -m bench.repro_summary ")
    assert len(calls) == 13


def test_without_nvidia_smi_nothing_runs(repro, monkeypatch):
    ran = []
    monkeypatch.setattr(repro.shutil, "which", lambda _: None)
    monkeypatch.setattr(repro, "sh", lambda *a, **k: ran.append(a) or 0)
    monkeypatch.setattr(repro, "cleanup", lambda: ran.append("cleanup"))
    assert repro.main() == 2 and ran == []


def _junit(path, tests, skipped=0, failures=0, wrap=True):
    suite = (
        f'<testsuite name="pytest" tests="{tests}" skipped="{skipped}" '
        f'failures="{failures}" errors="0"></testsuite>'
    )
    with open(path, "w") as f:
        f.write(f"<testsuites>{suite}</testsuites>" if wrap else suite)
    return str(path)


def test_cuda_part_fails_on_a_skip_or_no_tests(repro, tmp_path):
    j = tmp_path / "j.xml"
    assert repro.judge_junit(_junit(j, 40), 0)["rc"] == 0
    assert repro.judge_junit(_junit(j, 40, wrap=False), 0)["rc"] == 0
    # torch saw no GPU: the CUDA tests skip and pytest exits 0
    got = repro.judge_junit(_junit(j, 40, skipped=12), 0)
    assert got["rc"] == 1 and got["pytest_rc"] == 0 and got["skipped"] == 12
    assert repro.judge_junit(_junit(j, 0), 0)["rc"] == 1
    # pytest's own failure stands
    assert repro.judge_junit(_junit(j, 40, failures=1), 1)["rc"] == 1
    # no report at all (pytest killed by the cap): never a pass
    assert repro.judge_junit(str(tmp_path / "none.xml"), 0)["rc"] == 1
    assert repro.judge_junit(str(tmp_path / "none.xml"), 124)["rc"] == 124
