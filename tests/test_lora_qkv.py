"""The LoRA delta kernel's fixed cost: q, k and v's deltas in one launch
(server/kernels/lora_delta.py lora_qkv_delta_, server/lora.py LoRAQKV) and
the all-base skip (LoRABank.skip_idle: a second graph per bucket without the
adapter math, server/kernels/graph_step.py alt graphs).

On CPU the fused launcher falls back to one lora_delta_ per projection, so
the CPU tests check the wiring (which layers switch, which path a forward
takes, the class switch undone) and that the switched forward gives the
same logits and tokens; the graphed schedule runs on the stand-in
GraphedDecode from tests/test_lora_graphs.py. On Linux the fused kernel is
compiled for the T4's target and run in Triton's interpreter against the
per-projection kernel; on CUDA it runs for real, bit for bit against the
per-projection launches, and inside captured graphs."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest
import torch

from server.kernels import lora_delta as ld
from server.lora import LoRABank, LoRAQKV, random_adapter
from server.request import Request, SamplingParams
from tests.test_lora_graphs import BUCKETS, _runner, _schedule, _Uncaptured
from tests.tiny import tiny_runner


@pytest.fixture
def adapters():
    # tests/test_lora_graphs.py's three adapters
    base = tiny_runner()
    return {
        name: random_adapter(base.model, r=r, alpha=k * r, seed=s, std=0.3)
        for name, r, s, k in (("x", 4, 1, 2.0), ("y", 2, 2, 3.0), ("z", 4, 3, 0.5))
    }


def _attn(bank, li=0):
    return bank._parents[(li, "q_proj")]


def _stand_in(monkeypatch):
    from server import paged_exec
    from server.kernels import graph_step

    monkeypatch.setattr(paged_exec, "_graphs_on", lambda model: True)
    monkeypatch.setattr(graph_step, "GraphedDecode", _Uncaptured)


# --- the switch ---------------------------------------------------------


def test_fusing_switches_every_attention_layer_and_unfusing_restores_it(adapters):
    m, bank = _runner(adapters, True)
    attns = [
        bank._parents[(li, "q_proj")] for li in sorted({k[0] for k in bank.layers})
    ]
    classes = [type(a) for a in attns]
    n = bank.set_qkv_fused(True)
    assert n == len(attns) and bank.qkv_fused
    for a, cls in zip(attns, classes):
        assert type(a).__name__ == "Merged" + cls.__name__ and type(a)._ns_base is cls
        assert isinstance(a.qkv_proj, LoRAQKV)
        q, k, v = a.qkv_proj.parts
        assert (q, k, v) == (a.q_proj, a.k_proj, a.v_proj)
        # the wrappers stay registered under their own names only
        assert not list(a.qkv_proj.children())
    assert bank.set_qkv_fused(True) == n  # idempotent
    assert bank.set_qkv_fused(False) == 0 and not bank.qkv_fused
    for a, cls in zip(attns, classes):
        assert type(a) is cls and "qkv_proj" not in a._modules
    assert not bank._qkv


def test_detach_unfuses_and_attach_refuses(adapters):
    m, bank = _runner(adapters, True)
    a = _attn(bank)
    cls = type(a)
    bank.set_qkv_fused(True)
    bank.detach()  # the plain model: no wrapper and no switched forward
    assert type(a) is cls and type(a.q_proj) is torch.nn.Linear
    bank.attach()
    assert isinstance(a.qkv_proj, LoRAQKV) and a.qkv_proj.parts[0] is a.q_proj
    bank.set_qkv_fused(False)
    bank.detach()
    bank.attach()
    assert type(a) is cls


def test_fusing_needs_q_k_and_v_all_adapted():
    m = tiny_runner()
    bank = LoRABank(m.model, max_adapters=2, max_rank=4, targets=("q_proj", "v_proj"))
    with pytest.raises(ValueError, match="q, k and v all adapted"):
        bank.set_qkv_fused(True)
    assert not bank._qkv


def test_a_layer_whose_forward_is_owned_elsewhere_is_left_alone(adapters):
    m, bank = _runner(adapters, True)
    a = _attn(bank, 0)
    a.forward = a.forward  # an instance forward (a hook or wrapper) owns it
    n = bank.set_qkv_fused(True)
    assert 0 not in bank._qkv and n == len({k[0] for k in bank.layers}) - 1
    assert "qkv_proj" not in a._modules


# --- the forward --------------------------------------------------------


@pytest.mark.parametrize("static", [False, True])
def test_the_fused_module_returns_the_three_wrappers_outputs(adapters, static):
    """Bit for bit, on the eager and the capturable path, with rows on two
    adapters and on slot 0; every q/k/v delta goes through one fused call."""
    m, bank = _runner(adapters, True)
    sx, sy = bank.slots["x"], bank.slots["y"]
    a = _attn(bank)
    q, k, v = a.q_proj, a.k_proj, a.v_proj
    bank.set_qkv_fused(True)
    if static:
        bank.make_static(8)
    torch.manual_seed(0)
    x = torch.randn(4, 1, q.base.in_features)
    bank.set_rows([0, sx, sy, sx])
    want = (q(x), k(x), v(x))
    calls = ld.QKV_REFERENCE_CALLS
    per = ld.KERNEL_CALLS + ld.REFERENCE_CALLS
    got = a.qkv_proj(x)
    # one fused call; on CPU tensors it falls back to a delta per projection
    assert ld.QKV_REFERENCE_CALLS == calls + 1
    assert ld.KERNEL_CALLS + ld.REFERENCE_CALLS == per + 3
    for g, w in zip(got, want):
        assert torch.equal(g, w)
    assert not torch.equal(got[0], q.base(x))  # the deltas are not zero


def test_the_fused_module_skips_on_the_eager_all_base_rows(adapters):
    m, bank = _runner(adapters, True)
    a = _attn(bank)
    bank.set_qkv_fused(True)
    x = torch.randn(3, 1, a.q_proj.base.in_features)
    bank.set_rows([0, 0, 0])
    calls = ld.QKV_CALLS + ld.QKV_REFERENCE_CALLS
    got = a.qkv_proj(x)
    assert ld.QKV_CALLS + ld.QKV_REFERENCE_CALLS == calls
    for g, lin in zip(got, (a.q_proj, a.k_proj, a.v_proj)):
        assert torch.equal(g, lin.base(x))


def test_prefill_and_the_two_matmul_path_call_the_wrappers(adapters):
    for kernel, T in ((True, 3), (False, 1)):
        m, bank = _runner(adapters, kernel)
        a = _attn(bank)
        bank.set_qkv_fused(True)
        bank.set_rows([bank.slots["x"], 0])
        x = torch.randn(2, T, a.q_proj.base.in_features)
        calls = ld.QKV_CALLS + ld.QKV_REFERENCE_CALLS
        got = a.qkv_proj(x)
        assert ld.QKV_CALLS + ld.QKV_REFERENCE_CALLS == calls
        for g, lin in zip(got, (a.q_proj, a.k_proj, a.v_proj)):
            assert torch.equal(g, lin(x))


def test_the_base_capture_adds_no_delta_on_the_capturable_path(adapters):
    m, bank = _runner(adapters, True)
    a = _attn(bank)
    bank.make_static(4)
    sx = bank.slots["x"]
    bank.set_rows([sx, sx])
    x = torch.randn(2, 1, a.q_proj.base.in_features)
    calls = ld.KERNEL_CALLS + ld.REFERENCE_CALLS
    with bank.base_capture():
        assert bank._capture_base
        for lin in (a.q_proj, a.o_proj):
            assert torch.equal(lin(x), lin.base(x))
        bank.set_qkv_fused(True)
        for g, lin in zip(a.qkv_proj(x), (a.q_proj, a.k_proj, a.v_proj)):
            assert torch.equal(g, lin.base(x))
    assert not bank._capture_base
    assert ld.KERNEL_CALLS + ld.REFERENCE_CALLS == calls  # nothing launched
    assert not torch.equal(a.q_proj(x), a.q_proj.base(x))  # and back after


def _decode_logits(m, bank, rows, steps=3):
    """Greedy logits of a few decode steps through the model, rows on the
    given slots (the attention forward as the bank has switched it)."""
    from transformers import DynamicCache

    torch.manual_seed(1)
    ids = torch.randint(0, m.model.config.vocab_size, (len(rows), 5))
    bank.set_rows(rows)
    cache = DynamicCache()
    out = m.model(input_ids=ids, past_key_values=cache, use_cache=True)
    logits = [out.logits[:, -1]]
    for _ in range(steps):
        nxt = logits[-1].argmax(-1, keepdim=True)
        out = m.model(input_ids=nxt, past_key_values=cache, use_cache=True)
        logits.append(out.logits[:, -1])
    return torch.stack(logits)


@pytest.mark.parametrize("kernel", [False, True])
def test_the_switched_attention_forward_gives_the_same_logits(adapters, kernel):
    """The merged attention forward (decode_gemm) with LoRAQKV, prefill and
    decode, equals transformers' own forward with the three wrappers."""
    m, bank = _runner(adapters, kernel)
    rows = [0, bank.slots["x"], bank.slots["y"]]
    want = _decode_logits(m, bank, rows)
    bank.set_qkv_fused(True)
    got = _decode_logits(m, bank, rows)
    assert torch.equal(got, want)


def test_the_graphed_schedule_with_fused_qkv_matches_the_eager_one(
    adapters, monkeypatch
):
    want, _ = _schedule(*_runner(adapters, True), adapters, graphs=False)
    _stand_in(monkeypatch)
    m, bank = _runner(adapters, True)
    bank.set_qkv_fused(True)
    bank.skip_idle = False  # the fusion alone
    calls = ld.QKV_CALLS + ld.QKV_REFERENCE_CALLS
    got, st = _schedule(m, bank, adapters, graphs=True)
    assert len(st._graphed.replays) == st.steps
    assert ld.QKV_CALLS + ld.QKV_REFERENCE_CALLS > calls
    assert not st._graphed.alt  # no skip asked for
    assert got == want


# --- the all-base skip --------------------------------------------------


def _req(i, adapter, n):
    r = Request(
        i,
        "",
        SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True),
        prompt_ids=[5 + i, 9, 11 + i],
    )
    r.adapter = adapter
    return r


def _base_then_mixed(m, bank, graphs):
    """Two base rows alone for three steps, an adapter row joins for four,
    then base rows alone again. Returns the tokens, the state, and how many
    steps had every row on slot 0."""
    from server.kernels import paged_attention_triton as pat
    from server.paged_exec import PagedBatchState

    prev = pat.use_triton_attention(m.model)
    try:
        st = PagedBatchState(
            m,
            num_blocks=64,
            block_size=4,
            fused=True,
            graphs=graphs,
            graph_buckets=BUCKETS,
        )
        reqs = [_req(0, None, 12), _req(1, None, 12)]
        st.add(reqs)
        all_base = 0
        for step in range(30):
            if step == 3:
                late = _req(2, "x", 4)
                st.add([late])
                reqs.append(late)
            if not st.size:
                break
            all_base += not any(st.row_slots)
            done = sorted(st.step())
            if done:
                st.evict(done)
    finally:
        pat.restore_attention(m.model, prev)
    return [r.output_tokens for r in reqs], st, all_base


@pytest.mark.parametrize("fused", [False, True])
def test_the_skip_replays_the_all_base_recording_only_when_every_row_is_base(
    adapters, monkeypatch, fused
):
    want, _, _ = _base_then_mixed(*_runner(adapters, True), graphs=False)
    _stand_in(monkeypatch)
    m, bank = _runner(adapters, True)
    bank.set_qkv_fused(fused)
    bank.skip_idle = True
    got, st, all_base = _base_then_mixed(m, bank, graphs=True)
    g = st._graphed
    assert set(g.alt) == set(g.graphs) == set(BUCKETS)  # one more per bucket
    assert 0 < all_base < len(g.replays)
    assert g.alt_steps == all_base
    assert got == want


def test_without_the_skip_nothing_extra_is_captured_or_replayed(adapters, monkeypatch):
    _stand_in(monkeypatch)
    m, bank = _runner(adapters, True)
    bank.skip_idle = False  # on by default: switched off here
    _, st, all_base = _base_then_mixed(m, bank, graphs=True)
    assert all_base > 0 and not st._graphed.alt and st._graphed.alt_steps == 0


def test_the_all_base_recording_launches_no_delta(adapters, monkeypatch):
    """Replays of the alt recording run the forward inside base_capture: no
    delta call at all, where the main recording calls one per projection."""
    _stand_in(monkeypatch)
    m, bank = _runner(adapters, True)
    bank.skip_idle = True
    from server.kernels import paged_attention_triton as pat
    from server.paged_exec import PagedBatchState

    prev = pat.use_triton_attention(m.model)
    try:
        st = PagedBatchState(
            m,
            num_blocks=64,
            block_size=4,
            fused=True,
            graphs=True,
            graph_buckets=BUCKETS,
        )
        st.add([_req(0, None, 6), _req(1, None, 6)])
        calls = ld.KERNEL_CALLS + ld.REFERENCE_CALLS
        st.step()
        assert st._graphed.alt_steps == 1
        assert ld.KERNEL_CALLS + ld.REFERENCE_CALLS == calls
        st.add([_req(2, "x", 3)])
        st.step()
        assert st._graphed.alt_steps == 1
        assert ld.KERNEL_CALLS + ld.REFERENCE_CALLS > calls
    finally:
        pat.restore_attention(m.model, prev)


# --- the launcher -------------------------------------------------------


def _qkv_bank(S=5, R=4, K=24, NQ=40, NKV=8, dtype=torch.float32, seed=0):
    """Three projections' banks as LoRABank packs them: A slices of one
    [3, S, R, K] tensor, q's B its own, k's and v's B slices of one."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(3, S, R, K, generator=g).to(dtype)
    Bq = torch.randn(1, S, NQ, R, generator=g).to(dtype)[0]
    Bkv = torch.randn(2, S, NKV, R, generator=g).to(dtype)
    A[:, 0].zero_()
    Bq[0].zero_()
    Bkv[:, 0].zero_()
    scale = torch.tensor([0.0, 2.0, 0.5, 1.0, 4.0][:S])
    return (A[0], A[1], A[2]), (Bq, Bkv[0], Bkv[1]), scale


def test_the_launcher_falls_back_to_one_delta_per_projection_off_cuda():
    As, Bs, scale = _qkv_bank()
    g = torch.Generator().manual_seed(3)
    x = torch.randn(4, 24, generator=g)
    slots = torch.tensor([1, 0, 3, 4])
    ys = tuple(torch.randn(4, B.shape[1], generator=g) for B in Bs)
    want = tuple(
        ld.reference_delta(y, x, A, B, scale, slots) for y, A, B in zip(ys, As, Bs)
    )
    calls = ld.QKV_REFERENCE_CALLS
    out = ld.lora_qkv_delta_(ys, x, As, Bs, scale, slots)
    assert out is ys and ld.QKV_REFERENCE_CALLS == calls + 1
    for y, w in zip(ys, want):
        assert torch.equal(y, w)


def test_the_launcher_checks_every_part_before_any_write():
    As, Bs, scale = _qkv_bank()
    x = torch.randn(2, 24)
    slots = torch.tensor([1, 2])
    ys = [torch.zeros(2, B.shape[1]) for B in Bs]
    ys[2] = torch.zeros(2, 9)  # v's output one column too wide
    with pytest.raises(ValueError, match="B"):
        ld.lora_qkv_delta_(tuple(ys), x, As, Bs, scale, slots)
    assert not ys[0].any() and not ys[1].any()


class _Cuda:
    """A tensor that says it is on CUDA (qkv_ok reads only metadata)."""

    def __init__(self, t):
        self.t, self.is_cuda = t, True
        self.shape, self.dtype = t.shape, t.dtype

    def stride(self, *a):
        return self.t.stride(*a)


def test_qkv_ok_wants_one_a_layout_and_one_kv_layout(monkeypatch):
    monkeypatch.setattr(ld, "HAS_TRITON", True)
    As, Bs, scale = _qkv_bank(R=4)
    x = _Cuda(torch.zeros(2, 24))
    slots = torch.zeros(2, dtype=torch.long)
    ys = tuple(_Cuda(torch.zeros(2, B.shape[1])) for B in Bs)
    wrap = lambda ts: tuple(_Cuda(t) for t in ts)  # noqa: E731
    assert ld.qkv_ok(ys, x, wrap(As), wrap(Bs), slots)
    # k and v of different widths
    Bs2 = (Bs[0], Bs[1], torch.zeros(5, 16, 4))
    ys2 = (ys[0], ys[1], _Cuda(torch.zeros(2, 16)))
    assert not ld.qkv_ok(ys2, x, wrap(As), wrap(Bs2), slots)
    # an A from another layout (not one packed bank)
    As2 = (As[0], torch.zeros(5, 4, 48)[:, :, :24], As[2])
    assert not ld.qkv_ok(ys, x, wrap(As2), wrap(Bs), slots)
    # a non-power-of-two rank: the kernel cannot tile it
    As3, Bs3, _ = _qkv_bank(R=3)
    assert not ld.qkv_ok(ys, x, wrap(As3), wrap(Bs3), slots)


def test_qkv_cfg_from_env(monkeypatch):
    monkeypatch.delenv("NANOSERVE_LORA_QKV_CFG", raising=False)
    assert ld.qkv_cfg_from_env() is None
    monkeypatch.setenv("NANOSERVE_LORA_QKV_CFG", '{"q_split": 512, "num_warps": 8}')
    assert ld.qkv_cfg_from_env() == {"q_split": 512, "num_warps": 8}
    for bad in (
        '{"n_split": 0}',
        '{"block_k": 100}',
        '{"q_split": -1}',
        '{"num_warps": 4.0}',
    ):
        monkeypatch.setenv("NANOSERVE_LORA_QKV_CFG", bad)
        with pytest.raises(ValueError):
            ld.qkv_cfg_from_env()


def test_the_bank_reads_the_qkv_cfg_starts_unfused_and_skips_idle(monkeypatch):
    monkeypatch.setenv("NANOSERVE_LORA_QKV_CFG", '{"q_split": 768}')
    bank = LoRABank(tiny_runner().model, max_adapters=2, max_rank=4)
    assert bank.qkv_cfg == {"q_split": 768}
    # the skip is served by default (docs/lora_qkv_t4.md item 2: +3.79 points
    # in the runs where idle_ks ran first, +2.87 where idle_k did); the
    # fusion is not (mixed: +0.72 where mixed_kq ran first, -0.14 where it
    # ran second)
    assert not bank.qkv_fused and bank.skip_idle and not bank._capture_base


# --- Triton: compile for the T4, run in the interpreter, run on CUDA ----


@pytest.mark.skipif(not ld.HAS_TRITON, reason="Triton installs on Linux only")
@pytest.mark.parametrize("cfg", [None, {"q_split": 512, "num_warps": 8}])
def test_the_fused_kernel_compiles_for_the_t4_without_a_gpu(cfg):
    k = ld.compile_qkv_only(capability=75, R=16, cfg=cfg)
    assert ".target sm_75" in k.asm["ptx"]
    assert k.asm["cubin"]


_INTERP = textwrap.dedent(
    """
    import torch
    from server.kernels import lora_delta as ld

    # the kernels on CPU tensors, as LoRABank packs a layer's q/k/v banks
    S, R, K, NQ, NKV, M = 4, 16, 96, 80, 24, 5
    g = torch.Generator().manual_seed(0)
    A = (torch.randn(3, S, R, K, generator=g) * 0.1).half()
    Bq = (torch.randn(S, NQ, R, generator=g) * 0.1).half()
    Bkv = (torch.randn(2, S, NKV, R, generator=g) * 0.1).half()
    A[:, 0] = 0
    Bq[0] = 0
    Bkv[:, 0] = 0
    scale = torch.tensor([0.0, 2.0, 0.5, 1.5])
    slots = torch.tensor([1, 0, 3, 2, 1])
    x = torch.randn(M, K, generator=g).half()
    As, Bs = (A[0], A[1], A[2]), (Bq, Bkv[0], Bkv[1])
    y0 = [torch.randn(M, B.shape[1], generator=g).half() for B in Bs]
    for q_split, bn in ((0, 32), (32, 32), (48, 16)):
        per = [y.clone() for y in y0]
        for y, A_, B_ in zip(per, As, Bs):
            ld._lora_delta_kernel[(M, 1)](
                y, x, A_, B_, scale, slots, scale, scale, y.shape[1], K,
                y.stride(0),
                x.stride(0), A_.stride(0), A_.stride(1), B_.stride(0),
                B_.stride(1), ld.split_len(y.shape[1], 0, bn),
                R=R, BLOCK_K=32, BLOCK_N=bn,
            )
        fused = [y.clone() for y in y0]
        q_len = ld.split_len(NQ, q_split, bn)
        q_parts = -(-NQ // q_len)
        ld._lora_qkv_kernel[(M, q_parts + 2)](
            *fused, x, *As, *Bs, scale, slots, NQ, NKV, K,
            *(y.stride(0) for y in fused), x.stride(0), A.stride(1), A.stride(2),
            Bq.stride(0), Bkv.stride(1), Bq.stride(1), q_len, q_parts,
            R=R, BLOCK_K=32, BLOCK_N=bn,
        )
        for a, b, y in zip(fused, per, y0):
            assert torch.equal(a, b), (q_split, bn)
            assert not torch.equal(a, y)
        ref = [ld.reference_delta(y, x, A_, B_, scale, slots)
               for y, A_, B_ in zip(y0, As, Bs)]
        for a, r in zip(fused, ref):
            assert (a.float() - r.float()).abs().max() < 1e-2
    print("interp ok")
    """
)


@pytest.mark.skipif(not ld.HAS_TRITON, reason="Triton installs on Linux only")
def test_the_fused_kernel_equals_the_per_projection_kernel_in_the_interpreter():
    """Triton's interpreter (TRITON_INTERPRET=1, read when a kernel is
    defined, hence a fresh process) runs both kernels on CPU tensors: the
    fused one writes what three per-projection launches write, bit for bit,
    with q in one program and in two and five column slabs."""
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    r = subprocess.run(
        [sys.executable, "-c", _INTERP],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    assert r.returncode == 0, r.stderr[-3000:]
    assert "interp ok" in r.stdout


_CUDA = pytest.mark.skipif(
    not (ld.HAS_TRITON and torch.cuda.is_available()), reason="needs CUDA and Triton"
)


@_CUDA
@pytest.mark.parametrize("M", [1, 8, 32])
@pytest.mark.parametrize(
    "cfg", [None, {"q_split": 512}, {"q_split": 768, "num_warps": 8, "block_k": 512}]
)
def test_the_fused_kernel_equals_three_launches_on_cuda(M, cfg):
    """Qwen2.5-1.5B's shapes (K 1536, q 1536 wide, k and v 256), rank 16, a
    50-adapter bank packed as LoRABank packs it, rows on many adapters and
    on slot 0: the fused launch writes the per-projection kernel's bits at
    the same reduction config (per_projection_cfg)."""
    S, R, K, NQ, NKV = 51, 16, 1536, 1536, 256
    g = torch.Generator().manual_seed(M)
    A = (torch.randn(4, S, R, K, generator=g) * 0.05).half().cuda()
    Bq = (torch.randn(2, S, NQ, R, generator=g) * 0.05).half().cuda()
    Bkv = (torch.randn(2, S, NKV, R, generator=g) * 0.05).half().cuda()
    A[:, 0] = 0
    Bq[:, 0] = 0
    Bkv[:, 0] = 0
    scale = torch.tensor([0.0] + [2.0] * (S - 1)).cuda()
    slots = ((torch.arange(M) * 7) % S).cuda()
    x = torch.randn(M, K, generator=g).half().cuda()
    As, Bs = (A[0], A[1], A[2]), (Bq[0], Bkv[0], Bkv[1])
    y0 = [torch.randn(M, B.shape[1], generator=g).half().cuda() for B in Bs]
    per = [y.clone() for y in y0]
    for y, A_, B_ in zip(per, As, Bs):
        ld.lora_delta_(y, x, A_, B_, scale, slots, ld.per_projection_cfg(cfg))
    fused = tuple(y.clone() for y in y0)
    calls = ld.QKV_CALLS
    ld.lora_qkv_delta_(fused, x, As, Bs, scale, slots, cfg)
    assert ld.QKV_CALLS == calls + 1  # the Triton launch, not the fallback
    for a, b in zip(fused, per):
        assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
@pytest.mark.parametrize("skip", [False, True])
def test_captured_graphs_with_fused_qkv_and_the_skip_match_eager_on_cuda(
    adapters, skip
):
    """The real capture, fused q/k/v and (skip=True) the alt recordings: the
    graphed tokens equal the eager unfused state's, through the schedule
    with pad rows, a hot swap and a reused slot; and through one with
    all-base stretches, where the alt recording replays."""
    want, _ = _schedule(*_runner(adapters, True, "cuda"), adapters, graphs=False)
    m, bank = _runner(adapters, True, "cuda")
    bank.set_qkv_fused(True)
    bank.skip_idle = skip
    calls = ld.QKV_CALLS
    got, st = _schedule(m, bank, adapters, graphs=True)
    assert bool(st._graphed.alt) == skip
    if ld.HAS_TRITON:
        assert ld.QKV_CALLS > calls
    assert got == want
    want2, _, _ = _base_then_mixed(*_runner(adapters, True, "cuda"), graphs=False)
    m, bank = _runner(adapters, True, "cuda")
    bank.set_qkv_fused(True)
    bank.skip_idle = skip
    got2, st2, all_base = _base_then_mixed(m, bank, graphs=True)
    assert st2._graphed.alt_steps == (all_base if skip else 0) and all_base > 0
    assert got2 == want2


def test_every_attention_layer_of_a_qkvo_bank_fuses():
    # the study's adapters target q/k/v/o (DEFAULT_TARGETS)
    m = tiny_runner()
    bank = LoRABank(m.model, max_adapters=2, max_rank=4)
    assert bank.set_qkv_fused(True) == len(m.model.model.layers)


def test_the_matching_per_projection_cfg_keeps_the_reduction():
    assert ld.per_projection_cfg(None) == {
        "block_k": 256,
        "block_n": 256,
        "n_split": 0,
        "num_warps": 4,
    }
    assert ld.per_projection_cfg({"q_split": 768, "num_warps": 8, "block_k": 512}) == {
        "block_k": 512,
        "block_n": 256,
        "n_split": 0,
        "num_warps": 8,
    }
    # and it is the per-projection kernel's default when the fused one's is
    assert ld.per_projection_cfg(None) == ld.DEFAULT_CFG
