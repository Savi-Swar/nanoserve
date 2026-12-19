"""Skinny GEMM for decode: y = x @ W^T + b with few rows (M = batch, 1..32).

At decode a projection reads its whole weight matrix to produce M rows, so
the op is a weight stream: time is weight bytes over DRAM bandwidth, and
the kernel's job is to keep enough loads in flight on every SM. cuBLAS
picks its kernel for a general GEMM; on a T4 at batch 8 every projection
ran one cutlass 16x16 tile config (results/stepprof_t4_v7.json).

The kernel: one program per (BLOCK_N output columns, K split). Each program
streams its [BLOCK_N, K / SPLIT_K] slab of W once, multiplies it against
the (tiny, cache-resident) x rows, fp16 in and fp32 accumulate, and
either writes the fp16 result (SPLIT_K == 1, bias fused) or an fp32
partial. Split-K partials are summed by a second kernel in a fixed order,
so the result is deterministic run to run (no atomics). Two inner
products: tl.dot (tensor cores, rows padded to 16) and a GEMV form
(broadcast multiply and a reduction over K on the CUDA cores, rows padded
only to a power of two). On the T4 (sm75) with Triton 3.9 the tl.dot form
ran at ~40 GB/s against cuBLAS's ~235 (results/gemv_bench_t4_v1.json), so
the microbench tries it only on sm80 and newer.

Dispatch is a table, not a heuristic: bench/gemv_bench.py times every
(M, N, K) the model hits, torch against the best kernel config, with
interleaved repeats, and keeps the kernel only where its slowest repeat
beats torch's fastest. linear() looks the shape up and falls back to
F.linear for anything not in the table (prefill, CPU, other devices).

reference_skinny() is the same split-K partition in plain torch (fp32), so
the arithmetic of the partition is tested on CPU; the Triton code itself is
tested against torch.mm on CUDA (tests/test_skinny_gemm.py).
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # macOS dev box: no triton wheels
    HAS_TRITON = False

# (M, N, K) -> config dict; empty = every call goes to F.linear
_TABLE: dict[tuple[int, int, int], dict] = {}
# bumped on every launch of the Triton path, so tests can assert it ran
KERNEL_CALLS = 0


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def block_m(M: int, dot: bool = True) -> int:
    """Rows each program holds: tl.dot needs at least 16; the GEMV form
    holds the next power of two."""
    if not dot:
        return 1 << max(0, (M - 1).bit_length())
    return 16 if M <= 16 else 32


def k_split_len(K: int, split_k: int, block_k: int) -> int:
    """Elements of K each split covers: a multiple of block_k, and
    split_k * k_split_len >= K (the last split may run past K; its loads
    are masked)."""
    return _cdiv(_cdiv(K, split_k), block_k) * block_k


if HAS_TRITON:

    @triton.jit
    def _skinny_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        ws_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_wn,
        stride_ym,
        K_SPLIT,
        HAS_BIAS: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        rm = tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        k_lo = pid_k * K_SPLIT
        m_ok = rm[:, None] < M
        n_ok = rn[None, :] < N
        x_ptrs = x_ptr + rm[:, None] * stride_xm + (k_lo + rk)[None, :]
        # W is [N, K] with K contiguous; the tile is read as W^T [BLOCK_K, BLOCK_N]
        w_ptrs = w_ptr + rn[None, :] * stride_wn + (k_lo + rk)[:, None]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, K_SPLIT, BLOCK_K):
            kk = k_lo + k + rk
            k_ok = kk < K
            xt = tl.load(x_ptrs, mask=m_ok & k_ok[None, :], other=0.0)
            wt = tl.load(w_ptrs, mask=k_ok[:, None] & n_ok, other=0.0)
            if DOT:
                acc += tl.dot(xt, wt)
            else:
                # GEMV form: broadcast multiply, reduce over K in fp32 (no
                # tensor cores, rows padded to a power of two only)
                prod = xt.to(tl.float32)[:, :, None] * wt.to(tl.float32)[None, :, :]
                acc += tl.sum(prod, axis=1)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
        out_ok = m_ok & n_ok
        if SPLIT_K == 1:
            if HAS_BIAS:
                bias = tl.load(b_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)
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

    @triton.jit
    def _splitk_reduce(
        ws_ptr,
        b_ptr,
        y_ptr,
        M,
        N,
        stride_ym,
        HAS_BIAS: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = offs < M * N
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):  # fixed order: deterministic
            acc += tl.load(ws_ptr + s * M * N + offs, mask=ok, other=0.0)
        n = offs % N
        m = offs // N
        if HAS_BIAS:
            acc += tl.load(b_ptr + n, mask=ok, other=0.0).to(tl.float32)
        tl.store(y_ptr + m * stride_ym + n, acc.to(y_ptr.dtype.element_ty), mask=ok)


def skinny_linear(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, cfg: dict
) -> torch.Tensor:
    """x [..., K] fp16 on CUDA, w [N, K] K-contiguous, b [N] or None."""
    global KERNEL_CALLS
    K = x.shape[-1]
    x2 = x.reshape(-1, K)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M, N = x2.shape[0], w.shape[0]
    S, BN, BK = cfg["split_k"], cfg["block_n"], cfg["block_k"]
    dot = cfg.get("dot", True)
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)
    ws = torch.empty(S, M, N, dtype=torch.float32, device=x.device) if S > 1 else y
    bias = b if b is not None else w
    _skinny_kernel[(_cdiv(N, BN), S)](
        x2,
        w,
        bias,
        y,
        ws,
        M,
        N,
        K,
        x2.stride(0),
        w.stride(0),
        y.stride(0),
        k_split_len(K, S, BK),
        HAS_BIAS=b is not None,
        SPLIT_K=S,
        BLOCK_M=block_m(M, dot),
        BLOCK_N=BN,
        BLOCK_K=BK,
        DOT=dot,
        num_warps=cfg.get("num_warps", 4),
        num_stages=cfg.get("num_stages", 2),
    )
    if S > 1:
        RB = 1024
        _splitk_reduce[(_cdiv(M * N, RB),)](
            ws,
            bias,
            y,
            M,
            N,
            y.stride(0),
            HAS_BIAS=b is not None,
            SPLIT_K=S,
            BLOCK=RB,
            num_warps=4,
        )
    KERNEL_CALLS += 1
    return y.view(*x.shape[:-1], N)


def reference_skinny(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, cfg: dict
) -> torch.Tensor:
    """The kernel's split-K partition in plain torch, fp32: each split's
    K range, the masked tail, the fixed-order sum, bias last."""
    K = x.shape[-1]
    acc_t = torch.promote_types(x.dtype, torch.float32)
    x2 = x.reshape(-1, K).to(acc_t)
    wf = w.to(acc_t)
    S, BK = cfg["split_k"], cfg["block_k"]
    ks = k_split_len(K, S, BK)
    parts = []
    for s in range(S):
        lo, hi = min(s * ks, K), min((s + 1) * ks, K)
        parts.append(x2[:, lo:hi] @ wf[:, lo:hi].T)
    acc = parts[0]
    for p in parts[1:]:
        acc = acc + p
    if b is not None:
        acc = acc + b.to(acc_t)
    return acc.to(x.dtype).view(*x.shape[:-1], w.shape[0])


def candidate_configs(M: int, N: int, K: int, dot_ok: bool = True) -> list[dict]:
    """Configs the microbench tries for one shape: tiles of N, K steps and
    split counts that give at least one wave of programs on a 40-SM T4
    (and no more than ~50 when splitting) and leave every split at least
    one K step. GEMV-form tiles are bounded so the [rows, K step, N tile]
    product fits in registers; tl.dot tiles only when dot_ok (sm80+: on
    sm75 they measured ~6x slower than cuBLAS)."""
    out = []
    for dot in (False, True) if dot_ok else (False,):
        for bn in (16, 32, 64, 128):
            for bk in (32, 64, 128, 256):
                if bk > K or (dot and (bn < 32 or bk < 64)):
                    continue
                if not dot and block_m(M, False) * bk * bn > 16384:
                    continue
                for s in (1, 2, 4, 8, 16):
                    if _cdiv(K, s) < bk:
                        continue
                    progs = _cdiv(N, bn) * s
                    # wide shapes (lm_head) fill the card without splitting
                    if progs < 40 or (s > 1 and progs > 2048):
                        continue
                    for nw in (4, 8) if bn == 128 else (4,):
                        out.append(
                            {
                                "block_n": bn,
                                "block_k": bk,
                                "split_k": s,
                                "num_warps": nw,
                                "dot": dot,
                            }
                        )
    if not out:  # tiny shapes (tests): the smallest config that fits
        out.append(
            {"block_n": 16, "block_k": 32, "split_k": 1, "num_warps": 4, "dot": False}
        )
    return out


# --- dispatch ---------------------------------------------------------------


def set_table(entries: dict[tuple[int, int, int], dict] | None) -> None:
    _TABLE.clear()
    if entries:
        _TABLE.update(entries)


def table() -> dict[tuple[int, int, int], dict]:
    return dict(_TABLE)


def load_table(path: str, device_name: str | None = None) -> dict:
    """Read a dispatch table written by bench/gemv_bench.py. Entries whose
    `use` is false are dropped; a table measured on another GPU is refused
    (returns {}) when device_name is given and differs."""
    with open(path) as f:
        data = json.load(f)
    if device_name is not None and data.get("device") not in (None, device_name):
        print(
            f"[gemv] table {path} was measured on {data.get('device')}, "
            f"this is {device_name}: not using it",
            flush=True,
        )
        return {}
    out = {}
    for e in data["entries"]:
        if e.get("use", True):
            out[(int(e["M"]), int(e["N"]), int(e["K"]))] = dict(e["cfg"])
    return out


def _kernel_entry(x, w, b, cfg):
    return skinny_linear(x, w, b, cfg)


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    # the compiled-graph engine traces decoder layers with dynamo; the
    # kernel launch stays outside the traced graph (a graph break around a
    # GEMM costs nothing once the step is captured in a CUDA graph)
    _kernel_entry = torch.compiler.disable(_kernel_entry)


def linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None = None):
    """F.linear, or the skinny kernel when (M, N, K) is in the table."""
    if _TABLE and x.is_cuda and HAS_TRITON:
        K = x.shape[-1]
        cfg = _TABLE.get((x.numel() // K, w.shape[0], K))
        if cfg is not None and w.stride(-1) == 1 and x.dtype == w.dtype:
            return _kernel_entry(x, w, b, cfg)
    return F.linear(x, w, b)


# the repository root (server/kernels/ is two levels down)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# The table a CUDA device runs with when NANOSERVE_GEMV_TABLE is unset, by
# (device name, compute capability): only the card a table was measured and
# token-gated on (docs/gemv_c1.md, docs/gemv_default.md). Anything else gets
# no table by default.
DEFAULT_TABLES = {
    ("Tesla T4", (7, 5)): os.path.join(_ROOT, "results", "gemv_dispatch_t4.json"),
}
# NANOSERVE_GEMV_TABLE values that turn the table off, the default included
OFF = ("", "0", "off", "false", "no")


def env_unset() -> bool:
    return "NANOSERVE_GEMV_TABLE" not in os.environ


def table_path_from_env() -> str | None:
    """The table path NANOSERVE_GEMV_TABLE names, or None when it is unset
    or one of OFF."""
    v = os.environ.get("NANOSERVE_GEMV_TABLE")
    if v is None or v.strip().lower() in OFF:
        return None
    return v


def default_table(device_name: str, capability) -> str | None:
    """The committed table for this card, or None (no entry, or the file is
    not there, as in an installed package without results/)."""
    path = DEFAULT_TABLES.get((device_name, tuple(capability)))
    return path if path is not None and os.path.exists(path) else None
