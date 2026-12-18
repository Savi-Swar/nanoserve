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
    assert conds == (
        "base",
        "idle",
        "mixed",
        "hotswap",
        "idle_k",
        "mixed_k",
        "hotswap_k",
    )
    assert ls.conditions(False) == ls.CONDITIONS
    # each kernel arm against the two-matmul arm it replaces
    assert ls.KERNEL_VS == {
        "idle_k": "idle",
        "mixed_k": "mixed",
        "hotswap_k": "hotswap",
    }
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
        assert steps == {"graph": 0, "eager": a.max_tokens - 1, "alt": 0}, cond
        ran = lora_delta.KERNEL_CALLS + lora_delta.REFERENCE_CALLS - before
        assert tps > 0
        # eager, idle_k has no adapter row: the base shortcut, no delta at all
        assert (ran > 0) == (cond.endswith("_k") and cond != "idle_k"), cond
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
            assert steps == {"graph": a.max_tokens - 1, "eager": 0, "alt": 0}, cond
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


def _run_main(monkeypatch, tmp_path, device="cpu", *extra, rc=0, runs=1):
    import server.model

    m = tiny_runner()
    if device != "cpu":
        m.model.to(device)
        m.device = device
    monkeypatch.setattr(server.model, "ModelRunner", lambda *a, **k: m)
    out = tmp_path / "study.json"
    args = ["--batch", "3", "--adapters", "3", "--rank", "4", "--runs", str(runs)]
    args += ["--max-tokens", "6", "--swap-every", "2", "--kernel-ab"]
    assert ls.main([*args, "--out", str(out), *extra]) == rc
    return json.loads(out.read_text())


def _fall_back(monkeypatch, pick, steps):
    """Decode steps `steps` (counted per state from 0) of the states pick()
    selects take the eager fused forward: that call sees a graph cap of 0,
    as a context grown past graph_max_ctx would."""
    from server import paged_exec

    orig = paged_exec.PagedBatchState.forward_async

    def forward_async(self, last=None):
        k = self._test_fwd = getattr(self, "_test_fwd", -1) + 1
        g = self._graphed
        if g is None or k not in steps or not pick(self):
            return orig(self, last)
        cap, g.cap = g.cap, 0
        try:
            return orig(self, last)
        finally:
            g.cap = cap

    monkeypatch.setattr(paged_exec.PagedBatchState, "forward_async", forward_async)


def _timed_steps(monkeypatch):
    """Each timed run_once call's (condition, decode steps), in call order;
    the warmup calls (max_tokens 4) are left out."""
    calls = []
    orig = ls.run_once

    def run_once(runner, bank, cond, prompts, a, pool):
        t, s, n = orig(runner, bank, cond, prompts, a, pool)
        if a.max_tokens != 4:
            calls.append((cond, dict(n)))
        return t, s, n

    monkeypatch.setattr(ls, "run_once", run_once)
    return calls


@pytest.mark.parametrize("stand_in", [False, True])
def test_the_study_runs_end_to_end_with_graphs_on_cpu(
    monkeypatch, tmp_path, capsys, stand_in
):
    """Off CUDA the graphed state captures nothing: the study still runs, on
    the fused eager step, the file says no step replayed, and the run is
    valid (nothing was captured that could fail to replay). With the
    stand-in every decode step of every condition is counted as a replay,
    and the run is valid."""
    if stand_in:
        _stand_in(monkeypatch)
    res = _run_main(monkeypatch, tmp_path, "cpu", "--graphs")
    assert res["valid"] is True and res["invalid_reason"] is None
    note = "off CUDA nothing is captured" in capsys.readouterr().out
    assert note == (not stand_in)
    assert res["args"]["graphs"] and res["env"]["graphs"]
    assert res["env"]["graphs_captured"] == stand_in
    assert res["env"]["graph_buckets"] == [1, 2, 3]
    assert set(res["conditions"]) == set(ls.conditions(True))
    for c, row in res["conditions"].items():
        n = row["decode_steps"]
        assert n["graph"] + n["eager"] == 5, c  # one run, max_tokens - 1 steps
        assert (n["graph"] == 5) == stand_in, c
        # the tiny model's attention takes no fused launch off CUDA
        assert (row["fused_attn"], row["fused_rope"]) == ("0", False), c
    assert all("gpu_during" in g for g in res["env"]["row_gates"])


def test_the_study_records_the_fused_attention_it_served(monkeypatch, tmp_path):
    """NANOSERVE_FUSED_ATTN on (fra.FUSED_ATTN): main's use_triton_attention
    installs the fused rope forward, and the tiny Qwen2 takes it (the no-Triton
    torch path on CPU). Every condition's row and the env then carry the
    served flag "1" and fused_rope true, not the off values."""
    from server.kernels import fused_rope_attention as fra

    monkeypatch.setattr(fra, "FUSED_ATTN", True)
    before = fra.FALLBACK_CALLS
    res = _run_main(monkeypatch, tmp_path, "cpu", "--graphs")
    assert fra.FALLBACK_CALLS > before  # the fused forward ran
    assert res["valid"] is True
    assert res["env"]["fused_attn"] == "1"
    assert set(res["conditions"]) == set(ls.conditions(True))
    for c, row in res["conditions"].items():
        assert row["fused_attn"] == res["env"]["fused_attn"], c
        assert row["fused_rope"] is True, c


_ALL = ls.conditions(True)


@pytest.mark.parametrize(
    "every, steps, reason",
    [
        # every step of base eager: it measured the fused eager step
        (
            False,
            range(99),
            "replayed no graph: base; timed decode steps that did not replay: base 5",
        ),
        # one step of base eager: a mix of graphed and eager
        (False, {2}, "timed decode steps that did not replay: base 1"),
        # every step of every condition eager: still captured, so no off-CUDA
        # note, though no condition replayed
        (
            True,
            range(99),
            "replayed no graph: "
            + ", ".join(_ALL)
            + "; timed decode steps that did not replay: "
            + ", ".join(f"{c} 5" for c in _ALL),
        ),
    ],
)
def test_a_captured_run_that_did_not_replay_every_step_is_refused(
    monkeypatch, tmp_path, capsys, every, steps, reason
):
    """graphs_captured true (the stand-in) and base, or every condition,
    falling back to the eager forward: the file is written, marked invalid
    with the reason, and the study exits 1; it never says off CUDA."""
    _stand_in(monkeypatch)
    _fall_back(monkeypatch, lambda st: every or st.lora is None, steps)
    res = _run_main(monkeypatch, tmp_path, "cpu", "--graphs", rc=1)
    assert res["env"]["graphs_captured"]
    assert res["valid"] is False and res["invalid_reason"] == reason
    out = capsys.readouterr().out
    assert "off CUDA" not in out and f"INVALID: {reason}" in out
    if every:
        named = reason.split(";")[0].removeprefix("replayed no graph: ").split(", ")
        assert named == list(_ALL)
        for c, row in res["conditions"].items():
            assert row["decode_steps"] == {"graph": 0, "eager": 5, "alt": 0}, c
    assert ls.refusal({"base": {"graph": 0, "eager": 5}}, False) is None


def test_each_condition_sums_its_own_decode_steps_over_runs(monkeypatch, tmp_path):
    """Two runs; base falls back on two of its five steps, the others replay
    all five, so a row with only one run's counts, or base's counts, fails."""
    _stand_in(monkeypatch)
    _fall_back(monkeypatch, lambda st: st.lora is None, {0, 2})
    calls = _timed_steps(monkeypatch)
    res = _run_main(monkeypatch, tmp_path, "cpu", "--graphs", rc=1, runs=2)
    conds = ls.conditions(True)
    assert len(calls) == 2 * len(conds)
    for c in conds:
        own = [n for cond, n in calls if cond == c]
        assert len(own) == 2, c
        total = {k: sum(n[k] for n in own) for k in ("graph", "eager", "alt")}
        assert res["conditions"][c]["decode_steps"] == total, c
        want = (
            {"graph": 6, "eager": 4, "alt": 0}
            if c == "base"
            else {"graph": 10, "eager": 0, "alt": 0}
        )
        assert total == want, c


def test_every_timed_run_records_clock_samples_taken_inside_it(monkeypatch, tmp_path):
    """A fake GPU reader returns 1000 minus the number of the run_once call in
    flight, and no sample outside one. Each call made under a watch waits
    until the reader has sampled it, so a watch that covers the call holds its
    value; every timed run's gpu_during then has only its own call's value as
    min and max. A watch spanning several runs fails: its samples fall with
    the run number, so its min or max is another run's."""
    import threading

    from bench import compare

    live = {"call": 0, "calls": 0, "watching": False}
    sampled = threading.Event()

    def fake_read():
        k = live["call"]
        if not k:
            return None  # between calls: no sample
        sampled.set()
        return {"sm_mhz": float(1000 - k), "temp_c": 50.0, "power_w": 30.0}

    class Watch(compare.GpuWatch):
        def __init__(self, interval=0.5, read=None):
            super().__init__(interval=0.002, read=fake_read)

        def __enter__(self):
            live["watching"] = True
            return super().__enter__()

        def __exit__(self, *exc):
            live["watching"] = False
            return super().__exit__(*exc)

    monkeypatch.setattr(compare, "GpuWatch", Watch)
    orig = ls.run_once
    timed = []

    def run_once(runner, bank, cond, prompts, a, pool):
        live["calls"] += 1
        if a.max_tokens != 4:  # not a warmup
            timed.append(live["calls"])
        sampled.clear()
        live["call"] = live["calls"]
        if live["watching"]:
            assert sampled.wait(2.0), "the reader never ran during the call"
        try:
            return orig(runner, bank, cond, prompts, a, pool)
        finally:
            live["call"] = 0

    monkeypatch.setattr(ls, "run_once", run_once)
    res = _run_main(monkeypatch, tmp_path, "cpu", runs=2)
    gates = res["env"]["row_gates"]
    assert len(gates) == len(timed) == 2 * len(ls.conditions(True))
    for g, k in zip(gates, timed):
        d = g["gpu_during"]
        assert d is not None and d["n"] >= 1, g
        assert d["sm_mhz_min"] == d["sm_mhz_max"] == 1000 - k, (g, k)


def test_graph_fill_counts_a_graph_step(monkeypatch):
    """graph_fill (the interleaved engine's phase one) moves graph_steps,
    once per fill, and not when the graphed path does not apply."""
    from server.kernels import paged_attention_triton as pat
    from server.paged_exec import PagedBatchState
    from server.request import Request, SamplingParams

    _stand_in(monkeypatch)
    m = tiny_runner()
    prev = pat.use_triton_attention(m.model)
    try:
        st = PagedBatchState(
            m, num_blocks=32, fused=True, graphs=True, graph_buckets=[1, 2]
        )
        sp = SamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True)
        st.add([Request(0, "", sp, prompt_ids=m.encode("hello there"))])
        g = st._graphed
        assert st.graph_fill() is None and st.graph_steps == 0  # no fill()
        g.fill = lambda B, *a: g.bucket_for(B)
        assert st.graph_fill() == (g, 1, 1) and st.graph_steps == 1
        assert st.graph_fill() == (g, 1, 1) and st.graph_steps == 2
        g.cap = 0  # past the graphs' context: the caller steps eagerly
        assert st.graph_fill() is None and st.graph_steps == 2
    finally:
        pat.restore_attention(m.model, prev)


def test_the_study_without_graphs_records_it_off(monkeypatch, tmp_path):
    res = _run_main(monkeypatch, tmp_path)
    assert res["args"]["graphs"] is False and res["env"]["graphs"] is False
    assert "graphs_captured" not in res["env"]
    assert res["valid"] is True and res["invalid_reason"] is None
    for row in res["conditions"].values():
        assert row["decode_steps"] == {"graph": 0, "eager": 5, "alt": 0}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_every_condition_replays_its_graphs_on_cuda(monkeypatch, tmp_path):
    res = _run_main(monkeypatch, tmp_path, "cuda", "--graphs")
    assert res["env"]["graphs_captured"]
    assert res["valid"] is True and res["invalid_reason"] is None
    for c, row in res["conditions"].items():
        assert row["decode_steps"]["graph"] > 0, c
        assert row["decode_steps"]["eager"] == 0, c


def test_the_graphed_default_is_the_kernel_unless_chosen(monkeypatch):
    from server.lora import LoRABank

    monkeypatch.delenv("NANOSERVE_LORA_KERNEL", raising=False)
    m = tiny_runner()
    bank = LoRABank(m.model, max_adapters=2, max_rank=4)
    assert bank.kernel is False  # eager default: the two matmuls
    bank.make_static(4)
    assert bank.kernel is True  # graphed default
    bank.detach()
    for chosen in (False, True):
        b = LoRABank(tiny_runner().model, max_adapters=2, max_rank=4, kernel=chosen)
        b.make_static(4)
        assert b.kernel is chosen
        b.detach()
    monkeypatch.setenv("NANOSERVE_LORA_KERNEL", "0")
    b = LoRABank(tiny_runner().model, max_adapters=2, max_rank=4)
    b.make_static(4)
    assert b.kernel is False  # an explicit 0 keeps the two matmuls
    b.detach()


def test_the_graphed_engine_serves_lora_through_the_kernel(monkeypatch):
    # the executor's make_static is where the default turns on: a graphed
    # state with adapters ends up on the kernel, an eager one does not
    from server import paged_exec
    from server.kernels import graph_step
    from server.kernels import paged_attention_triton as pat
    from server.lora import LoRABank, random_adapter
    from tests.test_lora_graphs import BUCKETS, _Uncaptured

    monkeypatch.delenv("NANOSERVE_LORA_KERNEL", raising=False)
    monkeypatch.setattr(graph_step, "GraphedDecode", _Uncaptured)
    monkeypatch.setattr(paged_exec, "_graphs_on", lambda model: True)
    for graphs in (False, True):
        m = tiny_runner()
        bank = LoRABank(m.model, max_adapters=2, max_rank=4)
        bank.load("x", random_adapter(m.model, r=4, alpha=8.0, seed=1))
        bank.apply_pending()
        m.lora = bank
        prev = pat.use_triton_attention(m.model)
        try:
            paged_exec.PagedBatchState(
                m,
                num_blocks=64,
                block_size=4,
                fused=True,
                graphs=graphs,
                graph_buckets=BUCKETS,
            )
        finally:
            pat.restore_attention(m.model, prev)
        assert bank.kernel is graphs


# --- the hot-swap arms (--swap-ab) ------------------------------------------


def test_the_swap_arms_follow_the_kernel_ones_and_parse_their_suffix():
    assert ls.conditions(True, True) == ls.conditions(True) + (
        "hotswap_kt",
        "hotswap_ka",
        "hotswap_kat",
    )
    assert ls.conditions(True) == ls.conditions(True, False)
    assert ls.arm("base") == ("base", False, False, False)
    assert ls.arm("mixed_k") == ("mixed", True, False, False)
    assert ls.arm("hotswap_k") == ("hotswap", True, False, False)
    assert ls.arm("hotswap_kt") == ("hotswap", True, False, True)
    assert ls.arm("hotswap_ka") == ("hotswap", True, True, False)
    assert ls.arm("hotswap_kat") == ("hotswap", True, True, True)


def test_swap_ab_needs_kernel_ab():
    with pytest.raises(SystemExit):
        ls.parse_args(["--swap-ab"])
    a = ls.parse_args(["--swap-ab", "--kernel-ab"])
    assert a.swap_ab and a.kernel_ab
    assert ls.parse_args([]).swap_ab is False


def _swap_setup():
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
    return m, bank, a, pool, prompts


@pytest.mark.parametrize(
    "cond", ["hotswap_k", "hotswap_kt", "hotswap_ka", "hotswap_kat"]
)
def test_each_swap_arm_swaps_in_order_on_its_thread(cond, monkeypatch):
    import threading

    m, bank, a, pool, prompts = _swap_setup()
    calls = []
    real_load, real_unload = LoRABank.load, LoRABank.unload

    def load(self, name, source):
        calls.append(("load", name, threading.get_ident()))
        return real_load(self, name, source)

    def unload(self, name):
        calls.append(("unload", name, threading.get_ident()))
        return real_unload(self, name)

    monkeypatch.setattr(LoRABank, "load", load)
    monkeypatch.setattr(LoRABank, "unload", unload)
    seen = {}
    real_apply = LoRABank.apply_pending

    def apply(self, *x, **k):
        seen.setdefault("async", self.async_copy)
        return real_apply(self, *x, **k)

    monkeypatch.setattr(LoRABank, "apply_pending", apply)
    me = threading.get_ident()
    tps, swaps, steps = ls.run_once(m, bank, cond, prompts, a, pool)
    assert swaps == 3 and tps > 0
    timed = calls[: 2 * swaps]  # the cleanup's loads come after
    # names() sorted: a0; then a1 a2 hot0 -> a2; then a1 hot0 hot1 -> hot1,
    # which on the worker may still be a queued load
    assert [c[:2] for c in timed[::2]] == [("unload", n) for n in ("a0", "a2", "hot1")]
    assert [c[1] for c in timed[1::2]] == ["hot0", "hot1", "hot2"]
    off = {c[2] != me for c in timed}
    assert off == {cond.endswith("t")}, off  # the _t arms load on the worker
    host = ls.LAST_HOST
    assert host["loads"] == swaps and host["load_s"] > 0
    assert host["applies"] >= steps["eager"]  # set_rows applies every step
    assert host["load_thread"] == cond.endswith("t")
    assert host["async_copy"] == ("a" in cond.partition("_")[2])
    assert seen["async"] == host["async_copy"]
    assert bank.async_copy is False  # reset for the next condition
    assert sorted(bank.names()) == ["a0", "a1", "a2"]
    assert not bank._inflight and not bank._pending


def test_a_mixed_run_records_its_applies_and_no_load():
    m, bank, a, pool, prompts = _swap_setup()
    tps, swaps, steps = ls.run_once(m, bank, "mixed_k", prompts, a, pool)
    assert swaps == 0
    assert ls.LAST_HOST["loads"] == 0 and ls.LAST_HOST["load_s"] == 0.0
    assert ls.LAST_HOST["applies"] >= steps["eager"] > 0


def test_the_timing_wrappers_are_removed_after_the_run():
    m, bank, a, pool, prompts = _swap_setup()
    ls.run_once(m, bank, "hotswap_kat", prompts, a, pool)
    assert (
        "load" not in vars(bank)
        and "apply_pending" not in vars(bank)
        or (
            bank.load.__func__ is LoRABank.load
            and bank.apply_pending.__func__ is LoRABank.apply_pending
        )
    )


def test_the_study_runs_every_swap_arm_and_records_host_time(monkeypatch, tmp_path):
    res = _run_main(monkeypatch, tmp_path, "cpu", "--swap-ab", runs=2)
    assert res["valid"] is True
    assert tuple(res["conditions"]) == ls.conditions(True, True)
    gates = res["env"]["row_gates"]
    assert len(gates) == 2 * len(ls.conditions(True, True))
    for g in gates:
        h = g["swap_host"]
        assert set(h) == {
            "load_s",
            "loads",
            "apply_s",
            "applies",
            "load_thread",
            "qkv_layers",
            "async_copy",
        }
        swapping = g["cond"].startswith("hotswap")
        assert (h["loads"] > 0) == swapping, g
        assert h["async_copy"] == (g["cond"] in ("hotswap_ka", "hotswap_kat"))
    assert res["args"]["swap_ab"] is True


# --- the fixed-cost arms (--fixed-ab) -------------------------------------


def test_the_fixed_cost_arms_and_their_levers():
    assert ls.FIXED_CONDITIONS == ("idle_ks", "mixed_kq", "hotswap_kq", "hotswap_katq")
    assert ls.conditions(True, True, True) == (
        ls.conditions(True, True) + ls.FIXED_CONDITIONS
    )
    assert ls.conditions(True, True) == ls.conditions(True, True, False)
    want = {
        "idle_ks": (False, True),
        "mixed_kq": (True, False),
        "hotswap_kq": (True, False),
        "hotswap_katq": (True, False),
    }
    for c in ls.conditions(True, True, True):
        assert ls.levers(c) == want.get(c, (False, False)), c
    # the other letters still parse as before
    assert ls.arm("hotswap_katq") == ("hotswap", True, True, True)
    assert ls.arm("idle_ks") == ("idle", True, False, False)
    assert ls.arm("mixed_kq") == ("mixed", True, False, False)


def test_fixed_ab_needs_swap_ab_and_only_keeps_base_first():
    with pytest.raises(SystemExit):
        ls.parse_args(["--kernel-ab", "--fixed-ab"])
    a = ls.parse_args(["--kernel-ab", "--swap-ab", "--fixed-ab", "--only", "mixed_kq"])
    assert a.fixed_ab and a.only == "mixed_kq"
    allc = ls.conditions(True, True, True)
    assert ls.only(allc, None) == allc
    assert ls.only(allc, "mixed_kq, idle_k,mixed_k") == (
        "base",
        "idle_k",
        "mixed_k",
        "mixed_kq",
    )
    with pytest.raises(ValueError, match="nope"):
        ls.only(allc, "mixed_k,nope")


def test_skip_arms_must_replay_the_all_base_recording_and_only_they():
    ok = {
        "base": {"graph": 5, "eager": 0, "alt": 0},
        "idle_ks": {"graph": 5, "eager": 0, "alt": 5},
    }
    assert ls.refusal(ok, True) is None
    short = {**ok, "idle_ks": {"graph": 5, "eager": 0, "alt": 4}}
    assert ls.refusal(short, True) == (
        "skip arm replays not on the all-base recording: idle_ks 4 of 5"
    )
    stray = {**ok, "idle_k": {"graph": 5, "eager": 0, "alt": 1}}
    assert ls.refusal(stray, True) == (
        "all-base replays in an arm without the skip: idle_k 1"
    )
    # off CUDA nothing is captured: no refusal
    assert ls.refusal(short, False) is None


@pytest.mark.parametrize("cond", ls.FIXED_CONDITIONS + ("mixed_k",))
def test_each_fixed_arm_sets_its_levers_for_its_run_only(cond):
    m, bank, a, pool, prompts = _swap_setup()
    before = (lora_delta.QKV_CALLS + lora_delta.QKV_REFERENCE_CALLS,)
    seen = {}
    orig = bank.set_rows

    def set_rows(slots):
        seen.setdefault("skip", bank.skip_idle)
        seen.setdefault("fused", bank.qkv_fused)
        return orig(slots)

    bank.set_rows = set_rows
    tps, swaps, steps = ls.run_once(m, bank, cond, prompts, a, pool)
    qkv, skip = ls.levers(cond)
    assert seen == {"skip": skip, "fused": qkv}
    assert ls.LAST_HOST["qkv_layers"] == (len(m.model.model.layers) if qkv else 0)
    fused = lora_delta.QKV_CALLS + lora_delta.QKV_REFERENCE_CALLS - before[0]
    # eager: every decode step's attention layers take the fused call
    assert (fused > 0) == qkv
    assert not bank.skip_idle  # reset after the run
    assert steps["alt"] == 0  # eager state: nothing captured
    # the next run without the levers is back on transformers' forward
    ls.run_once(m, bank, "base", prompts, a, pool)
    assert not bank._qkv and not bank.qkv_fused


def test_the_study_runs_the_fixed_arms_and_records_the_timed_clock(
    monkeypatch, tmp_path
):
    from bench import compare

    clocks = iter(range(1000, 100000))

    class Watch(compare.GpuWatch):
        def __init__(self, interval=0.5, read=None):
            super().__init__(
                interval=0.001,
                read=lambda: {
                    "sm_mhz": float(next(clocks)),
                    "temp_c": 60.0,
                    "power_w": 60.0,
                    "throttle": "0x0",
                },
            )

    monkeypatch.setattr(compare, "GpuWatch", Watch)
    res = _run_main(monkeypatch, tmp_path, "cpu", "--swap-ab", "--fixed-ab")
    assert res["valid"] is True
    assert tuple(res["conditions"]) == ls.conditions(True, True, True)
    assert res["args"]["fixed_ab"] is True and "lora_qkv_cfg" in res["env"]
    for c, row in res["conditions"].items():
        q = row["delta_launches"]["qkv"] + row["delta_launches"]["qkv_reference"]
        assert (q > 0) == ls.levers(c)[0], c
    for g in res["env"]["row_gates"]:
        d, t = g["gpu_during"], g["gpu_timed"]
        assert t is not None and 0 < t["n"] <= d["n"], g["cond"]
        # the timed part is inside the window: its clocks are a sub-range
        assert d["sm_mhz_min"] <= t["sm_mhz_min"] <= t["sm_mhz_max"] <= d["sm_mhz_max"]
        assert "t0" not in g["swap_host"] and "t1" not in g["swap_host"]


def test_with_graphs_the_skip_arm_replays_only_the_all_base_recording(
    monkeypatch, tmp_path
):
    """idle_ks on the stand-in graphs: every timed step replays the alt
    recording (every row is on slot 0), no other arm replays one; the run is
    valid."""
    _stand_in(monkeypatch)
    res = _run_main(monkeypatch, tmp_path, "cpu", "--graphs", "--swap-ab", "--fixed-ab")
    assert res["valid"] is True, res["invalid_reason"]
    for c, row in res["conditions"].items():
        st = row["decode_steps"]
        assert st["eager"] == 0 and st["graph"] > 0, c
        assert st["alt"] == (st["graph"] if c == "idle_ks" else 0), c
