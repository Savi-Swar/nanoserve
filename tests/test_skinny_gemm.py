"""The Triton skinny GEMM against torch on CUDA, at the decode shapes of
Qwen2.5-1.5B and a few ragged ones: every M the graph buckets use, with and
without bias, split-K on and off. The kernel must be at least as close to
an fp32 reference as torch's fp16 GEMM is (plus one fp16 ulp of slack), and
deterministic run to run. Skipped without CUDA; runs in the Kaggle session
(scripts/kaggle_gemv.py)."""

from __future__ import annotations

import pytest
import torch

from server.kernels import skinny_gemm

cuda = torch.cuda.is_available() and skinny_gemm.HAS_TRITON
pytestmark = pytest.mark.skipif(not cuda, reason="needs CUDA and triton")

SHAPES = [
    (2048, 1536, True),  # merged qkv (Qwen2 has q/k/v biases)
    (256, 1536, True),  # k / v
    (1536, 1536, False),  # o
    (17920, 1536, False),  # merged gate/up
    (1536, 8960, False),  # down
    (1000, 1000, True),  # ragged N and K
]
CFGS = [
    {"block_n": 64, "block_k": 128, "split_k": 1, "num_warps": 4},
    {"block_n": 32, "block_k": 64, "split_k": 4, "num_warps": 4},
    {"block_n": 128, "block_k": 64, "split_k": 2, "num_warps": 8},
    # GEMV form (no tl.dot), small enough in registers for 32 rows
    {"block_n": 16, "block_k": 32, "split_k": 4, "num_warps": 4, "dot": False},
    {"block_n": 32, "block_k": 128, "split_k": 1, "num_warps": 4, "dot": False},
]


@pytest.mark.parametrize("M", [1, 2, 3, 4, 8, 16, 32])
@pytest.mark.parametrize("N,K,bias", SHAPES)
@pytest.mark.parametrize("ci", range(len(CFGS)))
def test_kernel_matches_torch(M, N, K, bias, ci):
    cfg = CFGS[ci]
    if K // cfg["split_k"] < cfg["block_k"]:
        pytest.skip("split smaller than a K step")
    rows = skinny_gemm.block_m(M, cfg.get("dot", True))
    if not cfg.get("dot", True) and rows * cfg["block_k"] * cfg["block_n"] > 16384:
        pytest.skip("GEMV tile too large for registers at this M")
    g = torch.Generator(device="cuda").manual_seed(M * 7 + N + K)
    x = torch.randn(M, K, device="cuda", dtype=torch.float16, generator=g)
    w = torch.randn(N, K, device="cuda", dtype=torch.float16, generator=g) / K**0.5
    b = (
        torch.randn(N, device="cuda", dtype=torch.float16, generator=g)
        if bias
        else None
    )
    ref = torch.nn.functional.linear(
        x.float(), w.float(), None if b is None else b.float()
    )
    want = torch.nn.functional.linear(x, w, b)
    calls = skinny_gemm.KERNEL_CALLS
    got = skinny_gemm.skinny_linear(x, w, b, cfg)
    assert skinny_gemm.KERNEL_CALLS == calls + 1
    assert got.shape == want.shape and got.dtype == torch.float16
    err_k = (got.float() - ref).abs().max().item()
    err_t = (want.float() - ref).abs().max().item()
    ulp = ref.abs().max().item() * 2**-10
    assert err_k <= err_t + ulp, (err_k, err_t)
    # fixed-order split-K reduction: bitwise the same on a rerun
    assert torch.equal(got, skinny_gemm.skinny_linear(x, w, b, cfg))


def test_dispatch_uses_the_table_only_for_listed_shapes():
    w = torch.randn(256, 1536, device="cuda", dtype=torch.float16)
    cfg = {"block_n": 32, "block_k": 128, "split_k": 4, "num_warps": 4}
    skinny_gemm.set_table({(8, 256, 1536): cfg})
    try:
        calls = skinny_gemm.KERNEL_CALLS
        skinny_gemm.linear(torch.randn(8, 1536, device="cuda").half(), w)
        assert skinny_gemm.KERNEL_CALLS == calls + 1
        skinny_gemm.linear(torch.randn(4, 1536, device="cuda").half(), w)
        skinny_gemm.linear(torch.randn(2, 4, 1536, device="cuda").half(), w)  # M=8
        assert skinny_gemm.KERNEL_CALLS == calls + 2
    finally:
        skinny_gemm.set_table(None)


def test_kernel_inside_a_cuda_graph():
    x = torch.randn(8, 1536, device="cuda", dtype=torch.float16)
    w = torch.randn(2048, 1536, device="cuda", dtype=torch.float16) / 40
    b = torch.randn(2048, device="cuda", dtype=torch.float16)
    cfg = {"block_n": 64, "block_k": 128, "split_k": 4, "num_warps": 4}
    want = skinny_gemm.skinny_linear(x, w, b, cfg)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        skinny_gemm.skinny_linear(x, w, b, cfg)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = skinny_gemm.skinny_linear(x, w, b, cfg)
    x.copy_(torch.randn_like(x))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, skinny_gemm.skinny_linear(x, w, b, cfg))
    assert not torch.equal(out, want)
