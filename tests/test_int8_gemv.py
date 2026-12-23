"""server/kernels/int8_gemv.py on any machine: the dispatch, the config
table, the bound the kernel is checked against, and the paths that are not
the Triton kernel. The Triton code itself is checked in Triton's CPU
interpreter (tests/test_int8_gemv_interpret.py, Linux) and on CUDA (the
tests at the end of this file, skipped without a GPU)."""

from __future__ import annotations

import json

import pytest
import torch
import torch.nn as nn

from server.kernels import int8_gemv as ig
from server.weight_quant import Int8Linear, int8_quantize, quantize_model


def _case(M, N, K, bias=True, seed=0, dtype=torch.float16):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, K, generator=g).to(dtype)
    q = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8)
    scale = (torch.rand(N, generator=g) * 0.02 + 1e-3).to(dtype)
    b = (torch.randn(N, generator=g) * 0.1).to(dtype) if bias else None
    return x, q, scale, b


def test_the_reference_is_the_dequantized_product():
    x, q, s, b = _case(3, 37, 100)
    want = x.double() @ (q.double() * s.double()[:, None]).T + b.double()
    assert torch.allclose(ig.reference(x, q, s, b), want, rtol=0, atol=1e-12)
    assert torch.allclose(ig.reference(x, q, s), want - b.double(), rtol=0, atol=1e-12)


def test_the_tolerance_is_the_stated_bound():
    x, q, s, b = _case(2, 5, 64)
    ref = ig.reference(x, q, s, b).abs()
    mag = (x.double().abs() @ q.double().abs().T) * s.double() + b.double().abs()
    want = 2.0**-10 * ref + 66 * 2.0**-24 * mag + 2.0**-24
    assert torch.equal(ig.tolerance(x, q, s, b), want)
    cfg = {"block_k": 128, "split_k": 1}
    assert ig.additions(8960, cfg) == 127 + 70 + 0 + 2
    assert ig.additions(100, {"block_k": 64, "split_k": 3}) == 63 + 1 + 2 + 2
    assert ig.additions(8960, None) == 8962
    # an fp32 accumulation in blocks of 128 stays inside the kernel's bound;
    # the same blocks summed in fp16 do not
    x, q, s, b = _case(4, 64, 8960, seed=3)
    tol = ig.tolerance(x, q, s, b, cfg)
    ref = ig.reference(x, q, s, b)
    f32 = ((x.float() @ q.float().T) * s.float() + b.float()).half().double()
    assert bool(((f32 - ref).abs() <= tol).all())
    f16 = torch.zeros(4, 64, dtype=torch.float16)
    for k in range(0, 8960, 128):
        f16 += (x[:, k : k + 128].float() @ q[:, k : k + 128].float().T).half()
    f16 = (f16.double() * s.double() + b.double()).half().double()
    assert not bool(((f16 - ref).abs() <= tol).all())


def test_off_cuda_linear_is_torchs_int8pack_mm_bit_for_bit():
    for M, N, K, bias in [(1, 64, 128, True), (8, 256, 1536, False), (3, 37, 96, True)]:
        x, q, s, b = _case(M, N, K, bias, dtype=torch.float32)
        want = torch.ops.aten._weight_int8pack_mm(x, q, s)
        if b is not None:
            want = want + b
        calls = ig.KERNEL_CALLS
        got = ig.linear(x.reshape(1, M, K), q, s, b)
        assert got.shape == (1, M, N)
        assert torch.equal(got.reshape(M, N), want)
        assert ig.KERNEL_CALLS == calls


def test_int8linear_runs_the_gemv_dispatch_and_int8_aten_keeps_torchs_kernel():
    torch.manual_seed(0)
    lin = nn.Linear(96, 40, bias=True)
    a = Int8Linear(lin, torch.float32)
    t = Int8Linear(lin, torch.float32, "aten")
    assert (a.kernel, t.kernel) == ("gemv", "aten")
    x = torch.randn(2, 3, 96)
    assert torch.equal(a(x), t(x))  # off CUDA both are torch's kernel
    q, s = int8_quantize(lin.weight)
    assert torch.equal(a(x), ig.linear(x, q, s.float(), lin.bias.detach()))
    with pytest.raises(ValueError):
        Int8Linear(lin, torch.float32, "triton")


def test_quantize_model_modes_pick_the_kernel():
    from tests.tiny import tiny_runner

    for mode, kernel in (("int8", "gemv"), ("int8_aten", "aten")):
        m = tiny_runner()
        rep = quantize_model(m.model, mode, dtype=m.dtype)
        mods = [x for x in m.model.modules() if isinstance(x, Int8Linear)]
        assert rep["layers"] == len(mods) > 0 and not rep["skipped"]
        assert {x.kernel for x in mods} == {kernel}


def test_dequant_linear_is_the_exact_product_within_fp32_rounding():
    x, q, s, b = _case(40, 37, 100, dtype=torch.float32)
    got = ig.dequant_linear(x, q, s, b).double()
    assert torch.allclose(got, ig.reference(x, q, s, b), rtol=1e-5, atol=1e-5)


def test_the_config_table(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(
        json.dumps(
            {
                "entries": [
                    {"M": 1, "N": 256, "K": 1536, "cfg": {"block_n": 16}},
                    {"M": 4, "N": 256, "K": 1536, "cfg": {"block_n": 24}},
                    {"M": 8, "N": 256, "K": 1536, "cfg": {"block_n": 32}},
                ]
            }
        )
    )
    try:
        assert ig.load_table(str(p)) == 3
        assert ig.cfg_for(1, 256, 1536) == {"block_n": 16}
        assert ig.cfg_for(2, 256, 1536) == {"block_n": 24}  # nearest rows above
        assert ig.cfg_for(5, 256, 1536) == {"block_n": 32}
        assert ig.cfg_for(16, 256, 1536) == ig.default_cfg(16)
        assert ig.cfg_for(1, 1536, 1536) == ig.DEFAULT_CFG
    finally:
        assert ig.load_table(None) == 0
    assert ig.cfg_for(1, 256, 1536) == ig.DEFAULT_CFG
    assert [
        (ig.default_cfg(m)["block_n"], ig.default_cfg(m)["block_k"])
        for m in (1, 2, 4, 8, 16)
    ] == [(64, 128), (64, 128), (32, 128), (16, 128), (16, 64)]
    assert all(
        ig.block_m(m, False) * c["block_n"] * c["block_k"] <= ig.DEFAULT_TILE
        for m in range(1, ig.MAX_M + 1)
        for c in [ig.default_cfg(m)]
    )
    assert all(ig.fits(m, ig.default_cfg(m)) for m in range(1, ig.MAX_M + 1))
    # the config the first T4 profile could not compile is refused
    assert not ig.fits(32, ig.DEFAULT_CFG) and ig.MAX_M == 16
    with pytest.raises(ValueError):
        ig.int8_gemv(*_case(8, 64, 128)[:3], None, {**ig.DEFAULT_CFG, "block_n": 128})
    with pytest.raises(ValueError):
        ig.int8_gemv(*_case(17, 64, 128)[:3], None, ig.default_cfg(16))


def test_the_table_loads_once_from_the_environment(tmp_path, monkeypatch):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"entries": [{"M": 1, "N": 8, "K": 16, "cfg": {"x": 1}}]}))
    monkeypatch.setattr(ig, "_TABLE_ENV_READ", False)
    monkeypatch.setenv("NANOSERVE_INT8_GEMV_TABLE", str(p))
    try:
        assert ig.table_from_env() == 1 and ig.cfg_for(1, 8, 16) == {"x": 1}
        ig.load_table(None)
        assert ig.table_from_env() == 0  # read once per process
        monkeypatch.setattr(ig, "_TABLE_ENV_READ", False)
        monkeypatch.setenv("NANOSERVE_INT8_GEMV_TABLE", "off")
        assert ig.table_from_env() == 0
    finally:
        ig.load_table(None)


def test_the_kernel_path_needs_cuda_and_can_be_turned_off(monkeypatch):
    assert not ig.enabled(torch.zeros(1))
    monkeypatch.setattr(ig, "HAS_TRITON", True)
    meta = torch.zeros(1, device="meta")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert ig.enabled(meta)
    for off in ("0", "off", "false", "no"):
        monkeypatch.setenv("NANOSERVE_INT8_GEMV", off)
        assert not ig.enabled(meta)
    monkeypatch.setenv("NANOSERVE_INT8_GEMV", "1")
    assert ig.enabled(meta)


# --- CUDA ----------------------------------------------------------------------

_CUDA = pytest.mark.skipif(
    not (ig.HAS_TRITON and torch.cuda.is_available()), reason="needs CUDA and Triton"
)
# every Qwen2.5-1.5B projection, then odd shapes
SHAPES = [
    (1536, 1536, True),
    (256, 1536, True),
    (1536, 1536, False),
    (8960, 1536, False),
    (1536, 8960, False),
    (37, 100, True),
    (129, 257, False),
    (1, 31, True),
]


@_CUDA
@pytest.mark.parametrize("M", [1, 8, 16])
@pytest.mark.parametrize("N,K,bias", SHAPES)
def test_the_kernel_matches_torchs_cuda_kernel(M, N, K, bias):
    x, q, s, b = (t.cuda() if t is not None else None for t in _case(M, N, K, bias, M))
    tol = ig.tolerance(x, q, s, b, ig.cfg_for(M, N, K))
    ref = ig.reference(x, q, s, b)
    calls = ig.KERNEL_CALLS
    got = ig.linear(x, q, s, b)
    assert ig.KERNEL_CALLS == calls + 1
    t = torch.ops.aten._weight_int8pack_mm(x, q, s)
    t = (t + b) if b is not None else t
    assert bool(((got.double() - ref).abs() <= tol).all())
    both = tol + ig.tolerance(x, q, s, b)
    assert bool(((got.double() - t.double()).abs() <= both).all())


@_CUDA
def test_the_kernel_replays_in_a_cuda_graph():
    x, q, s, b = (t.cuda() for t in _case(8, 1536, 1536, True, 5))
    ig.linear(x, q, s, b)  # compile before capture
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = ig.linear(x, q, s, b)
    x.copy_(torch.randn_like(x))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y, ig.linear(x, q, s, b))


@_CUDA
def test_prefill_rows_take_the_dequantized_cublas_path():
    x, q, s, b = (t.cuda() for t in _case(64, 256, 1536, True, 6))
    calls = ig.KERNEL_CALLS
    got = ig.linear(x, q, s, b)
    assert ig.KERNEL_CALLS == calls
    ref = ig.reference(x, q, s, b)
    assert float((got.double() - ref).abs().max()) < 2e-2 * float(ref.abs().max())


@_CUDA
def test_int8linear_launches_the_kernel_once_per_decode_call_on_cuda():
    """W1 (docs/int8_gemv_t4.md, held for a GPU session): on CUDA a decode
    call through Int8Linear (kernel "gemv") launches the Triton kernel once,
    and kernel "aten" and a prefill-sized call launch none."""
    torch.manual_seed(7)
    lin = torch.nn.Linear(256, 128, bias=True).half().cuda()
    a = Int8Linear(lin, torch.float16, kernel="gemv")
    t = Int8Linear(lin, torch.float16, kernel="aten")
    x = torch.randn(1, 256, dtype=torch.float16, device="cuda")
    calls = ig.KERNEL_CALLS
    a(x)
    torch.cuda.synchronize()
    assert ig.KERNEL_CALLS == calls + 1
    t(x)
    a(torch.randn(ig.MAX_M + 1, 256, dtype=torch.float16, device="cuda"))
    torch.cuda.synchronize()
    assert ig.KERNEL_CALLS == calls + 1
