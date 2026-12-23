"""int8 LoRA banks (LoRABank(quant="int8")): the format, the kernel's int8
arithmetic in torch, the bank's packs and staging, and the oracle for an
int8 row: the base model with the *dequantized* adapter merged into its
weights gives the same greedy tokens. The CUDA tests (kernel against the
reference, graphed against eager) run on the Kaggle T4."""

from __future__ import annotations

import pytest
import torch

from server.kernels import lora_delta as ld
from server.lora import LoRABank, merged_state, random_adapter
from tests.test_lora import PROMPTS, _req, _run
from tests.tiny import tiny_runner

cuda = pytest.mark.skipif(
    not (ld.HAS_TRITON and torch.cuda.is_available()), reason="needs CUDA and Triton"
)


@pytest.fixture
def adapters():
    base = tiny_runner()
    return {
        "x": random_adapter(base.model, r=4, alpha=8.0, seed=1, std=0.3),
        "y": random_adapter(base.model, r=2, alpha=2.0, seed=2, std=0.3),
    }


def dequantized(parsed: dict) -> dict:
    """The adapter an int8 bank serves: each A and B quantized as the bank
    quantizes them and back, in float64 then the adapter's dtype."""
    out = {}
    for k, (A, B) in parsed["weights"].items():
        qa, sa = ld.quantize_int8(A, -1)
        qb, sb = ld.quantize_int8(B, -2)
        out[k] = (
            (qa.double() * sa.double()[:, None]).to(A.dtype),
            (qb.double() * sb.double()[None, :]).to(B.dtype),
        )
    return {**parsed, "weights": out}


def _merged_runner(adapter):
    m = tiny_runner()
    for (li, proj), W in merged_state(m.model, adapter).items():
        getattr(m.model.model.layers[li].self_attn, proj).weight.data.copy_(W)
    return m


def _bank(adapters, quant="int8", **kw):
    m = tiny_runner()
    bank = LoRABank(m.model, max_adapters=4, max_rank=8, quant=quant, **kw)
    for name, ad in adapters.items():
        bank.load(name, ad)
    bank.apply_pending()
    m.lora = bank
    return m, bank


# --- the format ----------------------------------------------------------


def test_quantize_int8_is_symmetric_per_slice_and_within_half_a_step():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(3, 16, 40, generator=g)
    w[1, 5] = 0  # an all-zero rank row of A
    for dim in (-1, -2):
        q, s = ld.quantize_int8(w, dim)
        assert q.dtype == torch.int8 and q.shape == w.shape
        assert s.dtype == torch.float32
        assert s.shape == w.amax(dim=dim).shape
        # the largest magnitude of each slice lands on +-127
        assert bool((q.abs().amax(dim=dim)[s > 0] == 127).all())
        assert int(q.abs().max()) <= 127
        back = ld.dequantize_int8(q, s, dim)
        err = (back - w).abs()
        assert bool((err <= s.unsqueeze(dim) / 2 + 1e-7).all())
    q, s = ld.quantize_int8(w, -1)
    assert float(s[1, 5]) == 0.0 and int(q[1, 5].abs().sum()) == 0


def test_quantize_int8_takes_half_precision_weights():
    w = (torch.randn(4, 64) * 0.02).half()
    q, s = ld.quantize_int8(w, -1)
    assert s.dtype == torch.float32
    err = (ld.dequantize_int8(q, s, -1) - w.float()).abs()
    assert bool((err <= s[:, None] / 2 + 1e-7).all())


# --- the kernel's arithmetic, in torch -----------------------------------


def _int8_bank(S=5, R=4, K=24, N=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(S, R, K, generator=g)
    B = torch.randn(S, N, R, generator=g)
    A[0].zero_()
    B[0].zero_()
    qa, sa = ld.quantize_int8(A, -1)  # sa [S, R]
    qb, sb = ld.quantize_int8(B, -2)  # sb [S, R]
    scale = torch.tensor([0.0, 2.0, 0.5, 1.0, 4.0][:S])
    return qa, qb, sa, sb, scale


def test_int8_reference_is_the_float_reference_on_the_dequantized_bank():
    qa, qb, sa, sb, scale = _int8_bank()
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(6, 24, generator=g), torch.randn(6, 40, generator=g)
    slots = torch.tensor([3, 0, 1, 1, 4, 2])
    got = ld.reference_delta(y, x, qa, qb, scale, slots, sa, sb)
    A = qa.double() * sa.double()[:, :, None]
    B = qb.double() * sb.double()[:, None, :]
    want = ld.reference_delta(y.double(), x.double(), A, B, scale.double(), slots)
    torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=1e-5)
    assert torch.equal(got[1], y[1])  # slot 0: scale 0 and q 0, untouched
    assert got.dtype == y.dtype


def test_the_launcher_takes_an_int8_bank_through_the_reference_on_cpu():
    qa, qb, sa, sb, scale = _int8_bank()
    g = torch.Generator().manual_seed(2)
    x3, y3 = torch.randn(3, 1, 24, generator=g), torch.randn(3, 1, 40, generator=g)
    slots = torch.tensor([2, 0, 4])
    want = ld.reference_delta(y3[:, 0], x3[:, 0], qa, qb, scale, slots, sa, sb)
    before = (ld.KERNEL_CALLS, ld.REFERENCE_CALLS, ld.INT8_CALLS)
    ld.lora_delta_(y3[:, 0], x3[:, 0], qa, qb, scale, slots, None, sa, sb)
    after = (ld.KERNEL_CALLS, ld.REFERENCE_CALLS, ld.INT8_CALLS)
    assert after == (before[0], before[1] + 1, before[2])  # no Triton launch
    assert torch.equal(y3[:, 0], want)


def test_scales_are_required_exactly_for_an_int8_bank():
    qa, qb, sa, sb, scale = _int8_bank()
    x, y = torch.zeros(2, 24), torch.zeros(2, 40)
    slots = torch.tensor([1, 2])
    ld.check_shapes(y, x, qa, qb, scale, slots, sa, sb)
    with pytest.raises(ValueError, match="int8"):
        ld.check_shapes(y, x, qa, qb, scale, slots)  # int8 without scales
    with pytest.raises(ValueError, match="int8"):
        ld.check_shapes(y, x, qa.float(), qb.float(), scale, slots, sa, sb)
    with pytest.raises(ValueError, match="int8"):
        ld.check_shapes(y, x, qa, qb, scale, slots, sa, None)
    with pytest.raises(ValueError, match="a_scale"):
        ld.check_shapes(y, x, qa, qb, scale, slots, sa[:, :3].contiguous(), sb)
    with pytest.raises(ValueError, match="b_scale"):
        ld.check_shapes(y, x, qa, qb, scale, slots, sa, sb[:4])
    with pytest.raises(ValueError, match="b_scale"):
        ld.check_shapes(y, x, qa, qb, scale, slots, sa, sb.double())
    with pytest.raises(ValueError, match="a_scale"):
        ld.check_shapes(y, x, qa, qb, scale, slots, sa.t().contiguous().t(), sb)


# --- the bank ------------------------------------------------------------


def test_an_int8_bank_packs_int8_weights_and_fp32_scales(adapters):
    m, bank = _bank(adapters)
    fp_m, fp = _bank(adapters, quant=None)
    kinds = sorted({g[0] for g in bank._packs})
    assert kinds == ["A", "As", "B", "Bs"]
    S, R = bank.max_adapters + 1, bank.max_rank
    for g, (t, keys) in bank._packs.items():
        kind = g[0]
        assert t.dtype == (torch.float32 if kind.endswith("s") else torch.int8)
        if kind.endswith("s"):
            assert t.shape == (len(keys), S, R)
        for i, key in enumerate(keys):
            mine = getattr(bank.layers[key], kind)
            assert mine.data_ptr() == t[i].data_ptr() and mine.is_contiguous()
    # every projection in exactly one pack of each kind
    for kind in ("A", "As", "B", "Bs"):
        packed = [k for g, (_, ks) in bank._packs.items() if g[0] == kind for k in ks]
        assert sorted(packed) == sorted(bank.layers)
    # a slot: one byte per weight plus 4 per rank component and projection
    # against the float bank's 4 (the tiny model is fp32) or 2 (fp16)
    weights = sum(
        R * (lin.base.in_features + lin.base.out_features)
        for lin in bank.layers.values()
    )
    assert bank.slot_bytes() == weights + 2 * 4 * R * len(bank.layers)
    assert fp.slot_bytes() == weights * fp_m.model.dtype.itemsize


def test_the_bank_holds_what_quantize_int8_makes(adapters):
    m, bank = _bank(adapters)
    sx = bank.slots["x"]
    lin = bank.layers[(1, "k_proj")]
    A, B = adapters["x"]["weights"][(1, "k_proj")]  # rank 4 in a rank-8 bank
    qa, sa = ld.quantize_int8(A, -1)
    qb, sb = ld.quantize_int8(B, -2)
    assert torch.equal(lin.A[sx, :4], qa) and int(lin.A[sx, 4:].abs().sum()) == 0
    assert torch.equal(lin.B[sx, :, :4], qb) and int(lin.B[sx, :, 4:].abs().sum()) == 0
    assert torch.equal(lin.As[sx, :4], sa) and float(lin.As[sx, 4:].abs().sum()) == 0
    assert torch.equal(lin.Bs[sx, :4], sb) and float(lin.Bs[sx, 4:].abs().sum()) == 0
    assert int(lin.A[0].abs().sum()) == 0 and float(lin.As[0].abs().sum()) == 0


@pytest.mark.parametrize("kernel", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_int8_rows_match_the_dequantized_adapter_merged(adapters, fused, kernel):
    mix = [None, "x", "y", "x"]
    m, _ = _bank(adapters, kernel=kernel)
    calls = ld.KERNEL_CALLS + ld.REFERENCE_CALLS
    got = _run(m, [_req(i, p, a) for i, (p, a) in enumerate(zip(PROMPTS, mix))], fused)
    assert (ld.KERNEL_CALLS + ld.REFERENCE_CALLS > calls) == kernel
    for i, (p, a) in enumerate(zip(PROMPTS, mix)):
        ref = _merged_runner(dequantized(adapters[a])) if a else tiny_runner()
        assert got[i] == _run(ref, [_req(0, p)])[0], (i, a)


def test_int8_rows_follow_the_adapter():
    """The oracle is not vacuous: at this adapter strength the int8 rows'
    tokens differ from the base model's on every prompt."""
    base = tiny_runner()
    ad = {"x": random_adapter(base.model, r=4, alpha=8.0, seed=1, std=0.3)}
    m, _ = _bank(ad)
    got = _run(m, [_req(i, p, "x") for i, p in enumerate(PROMPTS)])
    plain = _run(tiny_runner(), [_req(i, p) for i, p in enumerate(PROMPTS)])
    assert all(a != b for a, b in zip(got, plain))


def test_a_reused_int8_slot_keeps_no_weight_or_scale_of_the_one_before(adapters):
    m, bank = _bank({"x": adapters["x"]})  # rank 4
    sx = bank.slots["x"]
    lin = bank.layers[(0, "q_proj")]
    assert float(lin.As[sx, 2:4].abs().sum()) > 0
    bank.unload("x")
    bank.apply_pending()
    for t in (lin.A[sx], lin.B[sx], lin.As[sx], lin.Bs[sx]):
        assert float(t.abs().sum()) == 0
    bank.load("y", adapters["y"])  # rank 2, into the freed slot
    bank.apply_pending()
    assert bank.slots["y"] == sx
    assert float(lin.As[sx, 2:].abs().sum()) == 0
    assert float(lin.Bs[sx, 2:].abs().sum()) == 0
    got = _run(m, [_req(0, PROMPTS[1], "y")])
    ref = _merged_runner(dequantized(adapters["y"]))
    assert got[0] == _run(ref, [_req(0, PROMPTS[1])])[0]


def test_an_int8_bank_refuses_the_fused_qkv_delta_and_other_formats(adapters):
    m, bank = _bank(adapters)
    with pytest.raises(ValueError, match="int8"):
        bank.set_qkv_fused(True)
    assert not bank.qkv_fused and not bank._qkv
    assert bank.set_qkv_fused(False) == 0
    with pytest.raises(ValueError, match="quant"):
        LoRABank(tiny_runner().model, quant="int4")


def test_an_int8_bank_stages_into_pinned_buffers_for_every_pack(adapters, monkeypatch):
    """The async path's pool holds one buffer per pack, scales included,
    and a load staged into it lands the sync bank's bytes."""
    from tests.test_lora_async_copy import FakeEvent, FakeStream, _Ctx

    monkeypatch.setattr(torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "stream", _Ctx)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    m = tiny_runner()
    bank = LoRABank(m.model, max_adapters=4, max_rank=8, quant="int8")
    monkeypatch.setattr(bank, "_pinning", lambda: True)
    allocs = []

    def alloc(shape, dtype):
        allocs.append(dtype)
        return torch.zeros(shape, dtype=dtype)

    monkeypatch.setattr(bank, "_alloc_pinned", alloc)
    bank.async_copy = True
    bank.reserve_pinned(1)
    assert len(allocs) == len(bank._packs)
    assert sorted(map(str, set(allocs))) == ["torch.float32", "torch.int8"]
    bank.load("x", adapters["x"])
    assert bank._pending[-1][3].get("_pinned")
    bank.drain()
    _, sync = _bank({"x": adapters["x"]})
    for g in bank._packs:
        assert torch.equal(bank._packs[g][0], sync._packs[g][0])


# --- on the GPU ----------------------------------------------------------


@pytest.mark.skipif(not ld.HAS_TRITON, reason="Triton installs on Linux only")
@pytest.mark.parametrize("rank", [8, 16])
def test_the_int8_kernel_compiles_for_the_t4_without_a_gpu(rank):
    k = ld.compile_only(capability=75, R=rank, quant=True)
    assert ".target sm_75" in k.asm["ptx"]
    # it reads int8 weights: byte loads, and the scales as fp32
    assert (
        "ld.global.b8" in k.asm["ptx"]
        or "ld.global.u8" in k.asm["ptx"]
        or ("ld.global.s8" in k.asm["ptx"])
    )


@cuda
@pytest.mark.parametrize(
    "M,N,K", [(1, 1536, 1536), (8, 256, 1536), (32, 1536, 1536), (5, 1000, 777)]
)
@pytest.mark.parametrize("cfg", [None, {"n_split": 512}, {"block_k": 128}])
def test_the_int8_kernel_equals_the_reference_on_cuda(M, N, K, cfg):
    from tests.test_lora_delta import _near_reference, _within_fp32_bound

    g = torch.Generator().manual_seed(M + N)
    S, R = 9, 16
    A = torch.randn(S, R, K, generator=g) * 0.05
    B = torch.randn(S, N, R, generator=g) * 0.05
    A[0].zero_()
    B[0].zero_()
    qa, sa = ld.quantize_int8(A, -1)
    qb, sb = ld.quantize_int8(B, -2)
    qa, qb, sa, sb = qa.cuda(), qb.cuda(), sa.cuda(), sb.cuda()
    scale = torch.tensor([0.0] + [2.0] * (S - 1)).cuda()
    x = torch.randn(M, K, generator=g).half().cuda()
    y = torch.randn(M, N, generator=g).half().cuda()
    slots = ((torch.arange(M) + 1) % S).cuda()
    want = ld.reference_delta(y, x, qa, qb, scale, slots, sa, sb)
    y0 = y.clone()
    calls = (ld.KERNEL_CALLS, ld.INT8_CALLS)
    ld.lora_delta_(y, x, qa, qb, scale, slots, cfg, sa, sb)
    assert (ld.KERNEL_CALLS, ld.INT8_CALLS) == (calls[0] + 1, calls[1] + 1)
    # the bound on the dequantized bank, exact in float64
    A64 = qa.double() * sa.double()[:, :, None]
    B64 = qb.double() * sb.double()[:, None, :]
    assert _within_fp32_bound(y, y0, x, A64, B64, scale, slots)
    off, equal = _near_reference(y, want)
    assert off < 1e-3 and equal > 0.99
    assert torch.equal(y[slots == 0], y0[slots == 0])


@cuda
@pytest.mark.parametrize("kernel", [False, True])
def test_captured_graphs_with_an_int8_bank_match_eager_on_cuda(kernel):
    """tests/test_lora_graphs.py's schedule (hot load into a freed slot while
    other rows decode) on an int8 bank: graphed gives eager's tokens, and
    the kernel arm launches the int8 kernel."""
    from tests import test_lora_graphs as tg

    base = tiny_runner()
    ads = {
        name: random_adapter(base.model, r=r, alpha=k * r, seed=s, std=0.3)
        for name, r, s, k in (("x", 4, 1, 2.0), ("y", 2, 2, 3.0), ("z", 4, 3, 0.5))
    }

    def with_bank():
        m = tiny_runner()
        m.model.to("cuda")
        m.device = "cuda"
        bank = LoRABank(
            m.model, max_adapters=4, max_rank=8, kernel=kernel, quant="int8"
        )
        for name in ("x", "y"):
            bank.load(name, ads[name])
        bank.apply_pending()
        m.lora = bank
        return m, bank

    want, _ = tg._schedule(*with_bank(), ads, graphs=False)
    m, bank = with_bank()
    n8 = ld.INT8_CALLS
    got, st = tg._schedule(m, bank, ads, graphs=True)
    assert st._graphed is not None and st._graphed.graphs
    assert got == want
    assert (ld.INT8_CALLS > n8) == kernel


def test_the_service_serves_an_int8_bank(tmp_path, adapters):
    """InferenceService(lora_quant="int8"), as serve.py --lora-quant int8
    builds it: an int8 bank, and the adapter's completion is the dequantized
    adapter's merged tokens."""
    from server.lora import write_peft
    from server.service import InferenceService

    write_peft(tmp_path / "x", adapters["x"])
    m = tiny_runner()
    svc = InferenceService(
        m,
        engine="paged",
        max_batch=4,
        num_blocks=64,
        loras={"x": str(tmp_path / "x")},
        lora_quant="int8",
    )
    try:
        assert svc.lora.quant == "int8"
        assert svc.lora.layers[(0, "q_proj")].A.dtype == torch.int8
        got = svc.generate(PROMPTS[1], max_tokens=12, ignore_eos=True, adapter="x")
    finally:
        svc.stop()
    ref = _run(_merged_runner(dequantized(adapters["x"])), [_req(0, PROMPTS[1])])[0]
    assert len(ref) == 12 and got["text"] == m.decode_text(ref)


@pytest.mark.parametrize("flag", [[], ["--lora-quant", "int8"]])
def test_serve_passes_lora_quant_to_the_service(monkeypatch, flag):
    import sys

    import serve

    seen = {}

    class Stop(Exception):
        pass

    def service(model, **kw):
        seen.update(kw)
        raise Stop

    m = tiny_runner()
    m.warmup = lambda *a, **k: None
    monkeypatch.setattr(serve, "ModelRunner", lambda *a, **k: m)
    monkeypatch.setattr(serve, "InferenceService", service)
    monkeypatch.setattr(sys, "argv", ["serve.py", "--max-loras", "2", *flag])
    with pytest.raises(Stop):
        serve.main()
    assert seen["lora_quant"] == ("int8" if flag else None)
