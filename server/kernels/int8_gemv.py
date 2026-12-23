"""Weight-only int8 decode GEMV: y = (x @ q^T) * scale + b, with q int8
[N, K] (symmetric, one scale per output channel; server/weight_quant.py).

Why: torch 2.15's CUDA kernel for aten._weight_int8pack_mm computes one
output element per thread, walking its weight row a byte at a time, and
casts x and the scales to fp32 on every call. On a T4 it decoded at 0.222
times fp16's tokens/s at concurrency 1 and 0.068 times at 8
(docs/weight_quant_t4.md, session 2). Decode reads every weight once per
step, so int8 should be a weight stream at 0.576 of fp16's bytes, not a
slowdown.

The kernel is server/kernels/skinny_gemm.py's GEMV form with int8 weights:
one program per (BLOCK_N output columns, K split) streams its [BLOCK_N,
K / SPLIT_K] slab of q once, K-contiguous, converts it to fp32 in
registers, multiplies it against the few x rows (fp16 in, fp32
accumulate) and reduces over K. The per-channel scale factors out of the
K sum, so it is applied once to the fp32 accumulator, before the bias
(SPLIT_K == 1) or before the partial is written (split-K partials are
summed by skinny_gemm's fixed-order reduce, deterministic run to run).

linear() is the dispatch Int8Linear calls: on CUDA with Triton, M <= MAX_M
rows run the kernel at cfg (the table entry for the shape if one is
loaded, else default_cfg(M)); more rows (prefill) dequantize q to x's dtype
and call F.linear, which reads the weights twice but runs on cuBLAS; CPU,
MPS, and a machine without Triton keep aten._weight_int8pack_mm.

reference() is the exact result in fp64 from the dequantized weights.
The Triton code is checked against it, and against torch's int8pack_mm
where that is right, in Triton's CPU interpreter
(tests/test_int8_gemv_interpret.py) and on CUDA.
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F

from .skinny_gemm import _cdiv, block_m, k_split_len

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # macOS dev box: no triton wheels
    HAS_TRITON = False

MAX_M = 16  # rows the kernel takes; more is prefill
# fp32 elements of a program's broadcast product [rows, block_n, block_k]:
# beyond this Triton spills or (32 x 64 x 128 on a T4) does not finish
# compiling in 8 minutes (the first profile session, docs/int8_gemv_t4.md)
MAX_TILE = 1 << 15
DEFAULT_TILE = 1 << 14  # default_cfg's target: half the bound, cheap to compile
DEFAULT_CFG = {"block_n": 64, "block_k": 128, "split_k": 1, "num_warps": 4}


def fits(M: int, cfg: dict) -> bool:
    """The config's tile at M rows is within MAX_TILE."""
    return block_m(M, False) * cfg["block_n"] * cfg["block_k"] <= MAX_TILE


def default_cfg(M: int) -> dict:
    """DEFAULT_CFG with block_n narrowed (to 16 at least), then block_k (to
    64 at least), until the tile at M rows is at most DEFAULT_TILE: 64
    columns up to 2 rows, 32 at 4, 16 at 8, and 16 by 64 at 16."""
    cfg = dict(DEFAULT_CFG)

    def tile():
        return block_m(M, False) * cfg["block_n"] * cfg["block_k"]

    while tile() > DEFAULT_TILE and cfg["block_n"] > 16:
        cfg["block_n"] //= 2
    while tile() > DEFAULT_TILE and cfg["block_k"] > 64:
        cfg["block_k"] //= 2
    return cfg


# (M, N, K) -> config; filled by load_table(), or on the first kernel call
# from the file NANOSERVE_INT8_GEMV_TABLE names
_TABLE: dict[tuple[int, int, int], dict] = {}
_TABLE_ENV_READ = False
# bumped on every launch of the Triton path, so tests can assert it ran
KERNEL_CALLS = 0


def reference(x, q, scale, bias=None) -> torch.Tensor:
    """The exact result in fp64: x [M, K], q int8 [N, K], scale [N]."""
    y = (x.double() @ q.double().T) * scale.double()
    if bias is not None:
        y = y + bias.double()
    return y


def additions(K: int, cfg: dict | None) -> int:
    """The longest chain of fp32 additions an output goes through, in any
    order inside a block: cfg None is a sum over K in any order (K - 1);
    the kernel sums BLOCK_K products per step (at most BLOCK_K - 1
    additions in any order), adds the steps of its split one at a time, and
    the split-K reduce adds the splits; then the scale multiply and the
    bias add."""
    if cfg is None:
        return K + 2
    S, BK = cfg["split_k"], cfg["block_k"]
    steps = k_split_len(K, S, BK) // BK
    return (BK - 1) + steps + (S - 1) + 2


def tolerance(x, q, scale, bias=None, cfg: dict | None = None) -> torch.Tensor:
    """A worst-case bound on the error per output element against
    reference(), in fp64, for a kernel that accumulates in fp32 as
    additions() describes. Each product x * q is exact in fp32 (an fp16
    times an 8-bit integer needs 19 significand bits), so the error is the
    additions, each off by at most 2^-24 of the sum of the magnitudes it
    covers, and the output's rounding to fp16 (half an ulp, 2^-11
    relative; 2^-10 is allowed, and 2^-24 absolute covers fp16's
    subnormals)."""
    ref = reference(x, q, scale, bias).abs()
    mag = (x.double().abs() @ q.double().abs().T) * scale.double().abs()
    if bias is not None:
        mag = mag + bias.double().abs()
    n = additions(x.shape[-1], cfg)
    return 2.0**-10 * ref + n * 2.0**-24 * mag + 2.0**-24


if HAS_TRITON:

    @triton.jit
    def _int8_gemv_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        b_ptr,
        y_ptr,
        ws_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_qn,
        stride_ym,
        K_SPLIT,
        HAS_BIAS: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        rm = tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        k_lo = pid_k * K_SPLIT
        m_ok = rm < M
        n_ok = rn < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K_SPLIT, BLOCK_K):
            kk = k_lo + k + rk
            k_ok = kk < K
            xt = tl.load(
                x_ptr + rm[:, None] * stride_xm + kk[None, :],
                mask=m_ok[:, None] & k_ok[None, :],
                other=0.0,
            ).to(tl.float32)
            # q is [N, K], K contiguous: a [BLOCK_N, BLOCK_K] slab per step
            qt = tl.load(
                q_ptr + rn[:, None] * stride_qn + kk[None, :],
                mask=n_ok[:, None] & k_ok[None, :],
                other=0,
            ).to(tl.float32)
            acc += tl.sum(xt[:, None, :] * qt[None, :, :], axis=2)
        scale = tl.load(s_ptr + rn, mask=n_ok, other=0.0).to(tl.float32)
        acc = acc * scale[None, :]
        out_ok = m_ok[:, None] & n_ok[None, :]
        if SPLIT_K == 1:
            if HAS_BIAS:
                bias = tl.load(b_ptr + rn, mask=n_ok, other=0.0).to(tl.float32)
                acc += bias[None, :]
            tl.store(
                y_ptr + rm[:, None] * stride_ym + rn[None, :],
                acc.to(y_ptr.dtype.element_ty),
                mask=out_ok,
            )
        else:
            tl.store(
                ws_ptr + (pid_k * M + rm[:, None]) * N + rn[None, :], acc, mask=out_ok
            )


def int8_gemv(x, q, scale, bias, cfg: dict, out=None) -> torch.Tensor:
    """x [M, K] (M <= MAX_M, K-contiguous, any row stride), q int8 [N, K]
    K-contiguous, scale [N], bias [N] or None; the Triton kernel at cfg.
    Returns [M, N] in x's dtype, written into out (an [M, N] view with a
    contiguous last dim) when given."""
    global KERNEL_CALLS
    if x.stride(-1) != 1:
        x = x.contiguous()
    M, K = x.shape
    N = q.shape[0]
    S, BN, BK = cfg["split_k"], cfg["block_n"], cfg["block_k"]
    if M > MAX_M or not fits(M, cfg):
        raise ValueError(f"{M} rows at {cfg}: more than MAX_M or MAX_TILE")
    from .skinny_gemm import _splitk_reduce

    y = torch.empty(M, N, dtype=x.dtype, device=x.device) if out is None else out
    ws = torch.empty(S, M, N, dtype=torch.float32, device=x.device) if S > 1 else y
    b = bias if bias is not None else scale
    _int8_gemv_kernel[(_cdiv(N, BN), S)](
        x,
        q,
        scale,
        b,
        y,
        ws,
        M,
        N,
        K,
        x.stride(0),
        q.stride(0),
        y.stride(0),
        k_split_len(K, S, BK),
        HAS_BIAS=bias is not None,
        SPLIT_K=S,
        BLOCK_M=block_m(M, False),
        BLOCK_N=BN,
        BLOCK_K=BK,
        num_warps=cfg.get("num_warps", 4),
        num_stages=cfg.get("num_stages", 2),
    )
    if S > 1:
        RB = 1024
        _splitk_reduce[(_cdiv(M * N, RB),)](
            ws,
            b,
            y,
            M,
            N,
            y.stride(0),
            HAS_BIAS=bias is not None,
            SPLIT_K=S,
            BLOCK=RB,
        )
    KERNEL_CALLS += 1
    return y


def dequant_linear(x, q, scale, bias=None) -> torch.Tensor:
    """Prefill rows: dequantize q to x's dtype and run F.linear (cuBLAS on
    CUDA). Reads the int8 weights and writes a dequantized copy, so it
    only makes sense where rows are many."""
    return F.linear(x, q.to(x.dtype) * scale[:, None].to(x.dtype), bias)


def load_table(path: str | None) -> int:
    """Load {"entries": [{"M":, "N":, "K":, "cfg": {...}}]}; returns the
    number of shapes. None or "" clears the table."""
    _TABLE.clear()
    if not path:
        return 0
    with open(path) as f:
        d = json.load(f)
    for e in d["entries"]:
        _TABLE[(e["M"], e["N"], e["K"])] = dict(e["cfg"])
    return len(_TABLE)


def table_from_env() -> int:
    """Once per process: load the table NANOSERVE_INT8_GEMV_TABLE names, if
    it names one; returns the number of shapes in the table."""
    global _TABLE_ENV_READ
    if not _TABLE_ENV_READ:
        _TABLE_ENV_READ = True
        path = os.environ.get("NANOSERVE_INT8_GEMV_TABLE", "")
        if path and path.lower() not in ("0", "off", "none"):
            load_table(path)
    return len(_TABLE)


def cfg_for(M: int, N: int, K: int) -> dict:
    """The table entry for the shape, else the nearest row count at or
    above M with the same N and K, else default_cfg(M)."""
    if (M, N, K) in _TABLE:
        return _TABLE[(M, N, K)]
    above = sorted(m for (m, n, k) in _TABLE if n == N and k == K and m >= M)
    return _TABLE[(above[0], N, K)] if above else default_cfg(M)


def enabled(x: torch.Tensor) -> bool:
    """The kernel path: CUDA, Triton, and not turned off
    (NANOSERVE_INT8_GEMV=0)."""
    off = os.environ.get("NANOSERVE_INT8_GEMV", "1").lower() in (
        "0",
        "off",
        "false",
        "no",
    )
    return HAS_TRITON and x.is_cuda and not off


def linear(x, q, scale, bias=None) -> torch.Tensor:
    """y = (x @ q^T) * scale + bias for x [..., K]; see the module doc for
    which path runs."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if x2.dtype != scale.dtype:
        x2 = x2.to(scale.dtype)
    M = x2.shape[0]
    if enabled(x2) and M <= MAX_M:
        table_from_env()
        y = int8_gemv(x2, q, scale, bias, cfg_for(M, q.shape[0], q.shape[1]))
    elif enabled(x2):
        y = dequant_linear(x2, q, scale, bias)
    else:
        y = torch.ops.aten._weight_int8pack_mm(x2.contiguous(), q, scale)
        if bias is not None:
            y = y + bias
    return y.reshape(*shape[:-1], q.shape[0])
