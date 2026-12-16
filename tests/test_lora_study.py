"""bench/lora_study.py: the rotation, and each condition on the tiny model
(the kernel conditions take the delta path, the others never do); with
--graphs, every condition on its own graphed fused state, checked on CPU
with the uncaptured stand-in GraphedDecode of tests/test_lora_graphs.py and
captured for real on a GPU host."""

import argparse
import json

import pytest
import torch

from bench import lora_study as ls
from server.kernels import lora_delta
from server.lora import LoRABank, random_adapter
from tests.tiny import tiny_runner


def test_rotation_gives_every_condition_every_position():
    conds = ls.conditions(True)
    assert conds == ("base", "idle", "mixed", "hotswap", "mixed_k", "hotswap_k")
    assert ls.conditions(False) == ls.CONDITIONS
    orders = [ls.rotation(conds, r) for r in range(len(conds))]
    for pos in range(len(conds)):
        assert {o[pos] for o in orders} == set(conds)
    assert ls.rotation(conds, len(conds)) == conds
    assert ls.rotation(ls.CONDITIONS, 1) == ("idle", "mixed", "hotswap", "base")


def test_each_condition_runs_and_only_the_kernel_ones_take_the_delta_path():
    m = tiny_runner()
    a = argparse.Namespace(
        max_tokens=8, swap_every=2, adapters=3, batch=3, graphs=False
    )
    spare = a.max_tokens // a.swap_every + 2
    bank = LoRABank(m.model, max_adapters=a.adapters + spare, max_rank=4, kernel=False)
    pool = [random_adapter(m.model, r=4, alpha=8.0, seed=k, std=0.3) for k in range(3)]
    for k in range(3):
        bank.load(f"a{k}", pool[k])
    bank.apply_pending()
    prompts = [m.encode(p) for p in ("hello there", "the quick brown fox", "a b c")]
    kernel_on = {}
    for cond in ls.conditions(True):
        before = lora_delta.KERNEL_CALLS + lora_delta.REFERENCE_CALLS
        tps, swaps, steps = ls.run_once(m, bank, cond, prompts, a, pool)
        assert steps == {"graph": 0, "eager": a.max_tokens - 1}, cond
        ran = lora_delta.KERNEL_CALLS + lora_delta.REFERENCE_CALLS - before
        assert tps > 0
        assert (ran > 0) == cond.endswith("_k"), cond
        assert (swaps > 0) == cond.startswith("hotswap"), cond
        # the original adapters are back for the next condition
        assert sorted(bank.names()) == ["a0", "a1", "a2"]
        kernel_on[cond] = bank.kernel
    assert kernel_on["mixed_k"] and not kernel_on["mixed"]


def test_each_kernel_condition_is_set_against_the_one_it_replaces():
    tps = {
        "base": [100.0, 101.0],
        "mixed": [80.0, 82.0],
        "mixed_k": [90.0, 92.0],  # apart from mixed
        "hotswap": [75.0, 79.0],
        "hotswap_k": [78.0, 80.0],  # overlaps hotswap
    }
    ab = ls.kernel_vs_matmul(tps)
    assert set(ab) == {"mixed_k", "hotswap_k"}
    assert ab["mixed_k"]["vs"] == "mixed" and not ab["mixed_k"]["within_noise"]
    assert abs(ab["mixed_k"]["change"] - (91.0 / 81.0 - 1.0)) < 1e-12
    assert ab["hotswap_k"]["vs"] == "hotswap" and ab["hotswap_k"]["within_noise"]
    assert ls.kernel_vs_matmul({"base": [1.0], "mixed": [1.0]}) == {}


def test_the_result_rows_carry_cost_and_the_kernel_comparison():
    tps = {
        "base": [100.0, 101.0],
        "idle": [99.0, 102.0],
        "mixed": [80.0, 82.0],
        "mixed_k": [90.0, 92.0],
    }
    launches = {c: {"kernel": 0, "reference": 0} for c in tps}
    launches["mixed_k"]["kernel"] = 7
    rows = ls.condition_rows(tps, launches)
    assert list(rows) == list(tps)
    assert rows["mixed_k"]["vs_matmul"] == ls.kernel_vs_matmul(tps)["mixed_k"]
    assert rows["mixed_k"]["delta_launches"] == {"kernel": 7, "reference": 0}
    assert "vs_matmul" not in rows["mixed"]
    assert rows["idle"]["within_noise"] and not rows["mixed"]["within_noise"]
    assert not rows["base"]["within_noise"] and rows["base"]["cost_vs_base"] == 0.0
    assert abs(rows["mixed"]["cost_vs_base"] - (1 - 81.0 / 100.5)) < 1e-12


def _bank_and_pool(m, a, rank=4):
    spare = a.max_tokens // a.swap_every + 2
    bank = LoRABank(
        m.model, max_adapters=a.adapters + spare, max_rank=rank, kernel=False
    )
    pool = [
        random_adapter(m.model, r=rank, alpha=2.0 * rank, seed=k, std=0.3)
        for k in range(a.adapters)
    ]
    for k in range(a.adapters):
        bank.load(f"a{k}", pool[k])
    bank.apply_pending()
    return bank, pool


def _record_states(monkeypatch):
    """Every PagedBatchState run_once builds, with its arguments and the
    adapter bank it saw (None: the plain modules)."""
    from server import paged_exec

    built = []

    class Recorded(paged_exec.PagedBatchState):
        def __init__(self, model, **kw):
            super().__init__(model, **kw)
            built.append((kw, self))

    monkeypatch.setattr(paged_exec, "PagedBatchState", Recorded)
    return built


def _stand_in(monkeypatch):
    """The graphed branch on CPU: _graphs_on patched true, the uncaptured
    GraphedDecode, and the graphed prefill (base would build one, and its
    capture needs CUDA) turned off."""
    from server import paged_exec
    from server.kernels import graph_step
    from tests.test_lora_graphs import _Uncaptured

    monkeypatch.setattr(paged_exec, "_graphs_on", lambda model: True)
    monkeypatch.setattr(graph_step, "GraphedDecode", _Uncaptured)
    monkeypatch.setenv("NANOSERVE_GRAPH_PREFILL", "0")


def test_graphs_parses_and_is_off_by_default():
    assert not ls.parse_args([]).graphs
    assert ls.parse_args(["--graphs"]).graphs
    assert ls.state_kwargs(ls.parse_args([])) == {}
    from server.engine import graph_buckets_for

    assert ls.state_kwargs(ls.parse_args(["--graphs", "--batch", "32"])) == {
        "fused": True,
        "graphs": True,
        "graph_buckets": graph_buckets_for(32),
        "graph_prefill_default": True,
    }
    assert graph_buckets_for(32) == [1, 2, 4, 8, 16, 32]


def test_without_graphs_every_condition_keeps_the_eager_state(monkeypatch):
    m = tiny_runner()
    a = argparse.Namespace(
        max_tokens=6, swap_every=2, adapters=3, batch=3, graphs=False
    )
    bank, pool = _bank_and_pool(m, a)
    built = _record_states(monkeypatch)
    prompts = [m.encode(p) for p in ("hello there", "the quick brown fox", "a b c")]
    for cond in ls.conditions(True):
        ls.run_once(m, bank, cond, prompts, a, pool)
    assert len(built) == len(ls.conditions(True))
    for kw, st in built:
        assert set(kw) == {"num_blocks"}  # the call it always made
        assert not st.fused and st._graphed is None and st.graph_steps == 0
    assert bank.static_rows is None


def test_with_graphs_each_condition_captures_and_replays_its_own(monkeypatch):
    """The graphed wiring on CPU: a stand-in GraphedDecode whose replay reruns
    the bucket's forward. Every condition builds the paged_fused_graph state,
    base without the bank (plain modules, no make_static), the others with
    it; each state has its own graphs, and every decode step replays."""
    from server.kernels import paged_attention_triton as pat
    from server.lora import LoRALinear
    from tests.test_lora_graphs import _Uncaptured

    _stand_in(monkeypatch)
    m = tiny_runner()
    a = argparse.Namespace(max_tokens=6, swap_every=2, adapters=3, batch=3, graphs=True)
    bank, pool = _bank_and_pool(m, a)
    built = _record_states(monkeypatch)
    prompts = [m.encode(p) for p in ("hello there", "the quick brown fox", "a b c")]
    prev = pat.use_triton_attention(m.model)
    conds = ls.conditions(True)
    seen = {}
    try:
        for cond in conds:
            _, _, steps = ls.run_once(m, bank, cond, prompts, a, pool)
            kw, st = built[-1]
            seen[cond] = st
            assert kw["fused"] and kw["graphs"] and kw["graph_buckets"] == [1, 2, 3]
            assert isinstance(st._graphed, _Uncaptured), cond
            assert steps == {"graph": a.max_tokens - 1, "eager": 0}, cond
            assert len(st._graphed.replays) == steps["graph"]
            # the state saw this condition's modules: no bank on base
            assert (st.lora is None) == (cond == "base"), cond
            wrapped = any(isinstance(x, LoRALinear) for x in m.model.modules())
            assert wrapped == (cond != "base"), cond
    finally:
        pat.restore_attention(m.model, prev)
    assert len({id(st._graphed) for st in seen.values()}) == len(conds)
    # one slot tensor at the largest bucket, kept across detach and attach
    assert bank.static_rows is not None and bank.static_rows.shape[0] == 3


def _run_main(monkeypatch, tmp_path, device="cpu", *extra):
    import server.model

    m = tiny_runner()
    if device != "cpu":
        m.model.to(device)
        m.device = device
    monkeypatch.setattr(server.model, "ModelRunner", lambda *a, **k: m)
    out = tmp_path / "study.json"
    args = ["--batch", "3", "--adapters", "3", "--rank", "4", "--runs", "1"]
    args += ["--max-tokens", "6", "--swap-every", "2", "--kernel-ab"]
    assert ls.main([*args, "--out", str(out), *extra]) == 0
    return json.loads(out.read_text())


@pytest.mark.parametrize("stand_in", [False, True])
def test_the_study_runs_end_to_end_with_graphs_on_cpu(monkeypatch, tmp_path, stand_in):
    """Off CUDA the graphed state captures nothing: the study still runs, on
    the fused eager step, and the file says no step replayed. With the
    stand-in every decode step of every condition is counted as a replay."""
    if stand_in:
        _stand_in(monkeypatch)
    res = _run_main(monkeypatch, tmp_path, "cpu", "--graphs")
    assert res["args"]["graphs"] and res["env"]["graphs"]
    assert res["env"]["graphs_captured"] == stand_in
    assert res["env"]["graph_buckets"] == [1, 2, 3]
    assert set(res["conditions"]) == set(ls.conditions(True))
    for c, row in res["conditions"].items():
        n = row["decode_steps"]
        assert n["graph"] + n["eager"] == 5, c  # one run, max_tokens - 1 steps
        assert (n["graph"] == 5) == stand_in, c
    assert all("gpu_during" in g for g in res["env"]["row_gates"])


def test_the_study_without_graphs_records_it_off(monkeypatch, tmp_path):
    res = _run_main(monkeypatch, tmp_path)
    assert res["args"]["graphs"] is False and res["env"]["graphs"] is False
    assert "graphs_captured" not in res["env"]
    for row in res["conditions"].values():
        assert row["decode_steps"] == {"graph": 0, "eager": 5}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_every_condition_replays_its_graphs_on_cuda(monkeypatch, tmp_path):
    res = _run_main(monkeypatch, tmp_path, "cuda", "--graphs")
    assert res["env"]["graphs_captured"]
    for c, row in res["conditions"].items():
        assert row["decode_steps"]["graph"] > 0, c
        assert row["decode_steps"]["eager"] == 0, c
