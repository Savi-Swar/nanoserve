"""Per-row LoRA delta for decode in one launch, read straight from the bank.

server/lora.py adds  scale * (x A[slot]^T) B[slot]^T  to a projection's
output with two batched matmuls over per-row gathered copies of the adapter
weights (bmm, then baddbmm). At decode the math is tiny: per row, R x K
multiply-adds for the down projection and N x R for the up one (R = 16
against N, K = 1536). The cost measured on a T4 is the two cuBLAS batched
calls per projection, 112 projections a step, and the gathered copies that
have to be rebuilt whenever the batch's rows or the bank change
(results/lora_study_t4_6c406ad_r0.json: 20% of throughput with every row on
a different adapter, 25% while hot-swapping).

Here one Triton program per (row, slab of output columns) does both
products for its row:

- loads the row's slot and the slot's scale;
- t = A[slot] x, accumulated in fp32 over K in BLOCK_K chunks;
- for each BLOCK_N columns of its slab: y += scale * B[slot][cols] t, read,
  added in fp32 and stored back in y's dtype.

It indexes the bank by slot, so there is no gathered copy: a hot swap is
only the write into the bank, and a row changing adapter is one int. Slot 0
is the all-zero adapter with scale 0; its rows get y + 0, which rounds back
to the same y.

The arithmetic is not the bmm path's: that one rounds t to fp16 and adds in
fp16; this one keeps t and the sum in fp32 and rounds once. reference_delta
is this kernel's arithmetic in plain torch, used on devices without Triton
(so the wiring is tested on CPU) and as the oracle for the kernel on CUDA.

Behind NANOSERVE_LORA_KERNEL=1 (default off) until it is measured on a GPU.

int8 banks (LoRABank(quant="int8")): A and B held as int8 with one fp32
scale per rank component, for A over its K inputs and for B over its N
outputs (quantize_int8). Both scales are per rank index r, so the kernel
folds them into t (t_r *= a_scale[r] * b_scale[r]) and reads half the bytes
for the same products; reference_delta does the same in torch.
"""

from __future__ import annotations

import json
import os

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # macOS dev box: no triton wheels
    HAS_TRITON = False

# bumped on every launch of the Triton path, so tests can assert it ran
KERNEL_CALLS = 0
# calls that took the torch reference (no Triton, CPU, or an unsupported shape)
REFERENCE_CALLS = 0
# Triton launches on an int8 bank (a subset of KERNEL_CALLS)
INT8_CALLS = 0

DEFAULT_CFG = {"block_k": 256, "block_n": 256, "n_split": 0, "num_warps": 4}


def env_enabled() -> bool:
    return os.environ.get("NANOSERVE_LORA_KERNEL", "0") not in ("", "0")


def cfg_from_env() -> dict | None:
    """NANOSERVE_LORA_KERNEL_CFG: JSON overriding DEFAULT_CFG's keys (the
    microbench's best config for the card), or None."""
    raw = os.environ.get("NANOSERVE_LORA_KERNEL_CFG", "")
    if not raw:
        return None
    cfg = json.loads(raw)
    unknown = set(cfg) - set(DEFAULT_CFG)
    if unknown or not all(type(v) is int for v in cfg.values()):
        raise ValueError(f"NANOSERVE_LORA_KERNEL_CFG: bad config {raw!r}")
    # tl.arange needs power-of-two blocks; split_len divides by block_n
    for k in ("block_k", "block_n", "num_warps"):
        if k in cfg and not _pow2(cfg[k]):
            raise ValueError(f"NANOSERVE_LORA_KERNEL_CFG: {k} must be a power of two")
    if cfg.get("n_split", 0) < 0:
        raise ValueError("NANOSERVE_LORA_KERNEL_CFG: n_split must be 0 or more")
    return cfg


def _pow2(v: int) -> bool:
    return v > 0 and v & (v - 1) == 0


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def split_len(N: int, n_split: int, block_n: int) -> int:
    """Output columns each program covers: all of N when n_split is 0, else
    n_split rounded up to whole BLOCK_N blocks."""
    if n_split <= 0:
        return _cdiv(N, block_n) * block_n
    return _cdiv(n_split, block_n) * block_n


def quantize_int8(w: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int8 with one fp32 scale per slice along `dim`: returns
    (q, scale) with q int8 shaped as w, scale shaped as w without `dim`, and
    q * scale (scale broadcast back along `dim`) the dequantized w. A
    [.., R, K] takes dim -1 (a scale per rank row over K), B [.., N, R] dim
    -2 (a scale per rank column over N). An all-zero slice gets scale 0 and
    q 0, so a padded rank or the empty slot 0 adds exactly zero."""
    w = w.float()
    scale = w.abs().amax(dim=dim) / 127.0
    div = torch.where(scale > 0, scale, torch.ones_like(scale)).unsqueeze(dim)
    q = torch.round(w / div).clamp_(-127, 127).to(torch.int8)
    return q, scale


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor, dim: int) -> torch.Tensor:
    """quantize_int8's inverse, in fp32."""
    return q.float() * scale.unsqueeze(dim)


def reference_delta(
    y: torch.Tensor,
    x: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    scale: torch.Tensor,
    slots: torch.Tensor,
    a_scale: torch.Tensor | None = None,
    b_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """y [M, N] + scale[s] * B[s] (A[s] x) for each row's slot s, with the
    kernel's arithmetic: both products and the sum in fp32 (or wider), one
    rounding to y's dtype. x [M, K], A [S, R, K], B [S, N, R], scale [S],
    slots [M]. On an int8 bank a_scale and b_scale [S, R] multiply t, in
    the kernel's order: t = (A x) * scale * a_scale * b_scale."""
    acc = torch.promote_types(y.dtype, torch.float32)
    a = A.index_select(0, slots).to(acc)  # [M, R, K]
    b = B.index_select(0, slots).to(acc)  # [M, N, R]
    s = scale.index_select(0, slots).to(acc)
    t = torch.bmm(a, x.to(acc).unsqueeze(2)) * s[:, None, None]  # [M, R, 1]
    if a_scale is not None:
        t = t * a_scale.index_select(0, slots).to(acc)[:, :, None]
        t = t * b_scale.index_select(0, slots).to(acc)[:, :, None]
    return (y.to(acc) + torch.bmm(b, t).squeeze(2)).to(y.dtype)


if HAS_TRITON:

    @triton.jit
    def _lora_delta_kernel(
        y_ptr,
        x_ptr,
        a_ptr,
        b_ptr,
        scale_ptr,
        slot_ptr,
        as_ptr,
        bs_ptr,
        N,
        K,
        stride_ym,
        stride_xm,
        stride_as,
        stride_ar,
        stride_bs,
        stride_bn,
        N_SPLIT,
        R: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        QUANT: tl.constexpr = False,
    ):
        m = tl.program_id(0)
        pid_n = tl.program_id(1)
        slot = tl.load(slot_ptr + m)
        s = tl.load(scale_ptr + slot).to(tl.float32)
        rr = tl.arange(0, R)
        rk = tl.arange(0, BLOCK_K)
        rn = tl.arange(0, BLOCK_N)
        # t = A[slot] x: A[slot] is [R, K] with K contiguous
        a_rows = a_ptr + slot * stride_as + rr[:, None] * stride_ar
        x_row = x_ptr + m * stride_xm
        t = tl.zeros((R,), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            kk = k + rk
            k_ok = kk < K
            xv = tl.load(x_row + kk, mask=k_ok, other=0.0).to(tl.float32)
            av = tl.load(a_rows + kk[None, :], mask=k_ok[None, :], other=0.0)
            t += tl.sum(av.to(tl.float32) * xv[None, :], axis=1)
        t = t * s
        if QUANT:
            # int8 bank: A's and B's per-rank scales ([S, R], contiguous)
            t = t * tl.load(as_ptr + slot * R + rr)
            t = t * tl.load(bs_ptr + slot * R + rr)
        # y[cols] += B[slot][cols] t: B[slot] is [N, R] with R contiguous
        b_slot = b_ptr + slot * stride_bs
        y_row = y_ptr + m * stride_ym
        n_lo = pid_n * N_SPLIT
        for n in range(0, N_SPLIT, BLOCK_N):
            nn = n_lo + n + rn
            n_ok = nn < N
            bv = tl.load(
                b_slot + nn[:, None] * stride_bn + rr[None, :],
                mask=n_ok[:, None],
                other=0.0,
            )
            d = tl.sum(bv.to(tl.float32) * t[None, :], axis=1)
            yv = tl.load(y_row + nn, mask=n_ok, other=0.0).to(tl.float32)
            tl.store(y_row + nn, (yv + d).to(y_ptr.dtype.element_ty), mask=n_ok)


def kernel_ok(y, x, A, B, slots) -> bool:
    """Can the Triton kernel take these tensors? CUDA, a power-of-two rank,
    and the dimensions it walks with stride 1."""
    R = A.shape[1]
    return (
        HAS_TRITON
        and y.is_cuda
        and _pow2(R)
        and y.stride(-1) == 1
        and x.stride(-1) == 1
        and A.stride(-1) == 1
        and B.stride(-1) == 1
        and slots.dtype == torch.int64
        and A.dtype == B.dtype
    )


def check_shapes(y, x, A, B, scale, slots, a_scale=None, b_scale=None) -> None:
    """Raise on shapes that do not fit together. The kernel itself checks
    nothing and would read out of bounds; this looks at sizes only (no device
    sync). The slots' values are bounded where they are set
    (LoRABank.set_rows). An int8 bank needs both scales, contiguous
    [S, R] fp32; a float bank takes none."""
    M, N = y.shape
    S, R, K = A.shape
    if (A.dtype == torch.int8) != (a_scale is not None) or (a_scale is None) != (
        b_scale is None
    ):
        raise ValueError(
            f"lora_delta_: A {A.dtype} needs a_scale and b_scale exactly when int8"
        )
    want = {
        "x": ((M, K), tuple(x.shape)),
        "B": ((S, N, R), tuple(B.shape)),
        "scale": ((S,), tuple(scale.shape)),
        "slots": ((M,), tuple(slots.shape)),
    }
    for name, t in (("a_scale", a_scale), ("b_scale", b_scale)):
        if t is not None:
            want[name] = ((S, R), tuple(t.shape))
            if t.dtype != torch.float32 or not t.is_contiguous():
                raise ValueError(f"lora_delta_: {name} must be contiguous fp32")
    bad = {k: v for k, v in want.items() if v[0] != v[1]}
    if bad:
        detail = ", ".join(f"{k} {got} (want {w})" for k, (w, got) in bad.items())
        raise ValueError(f"lora_delta_: y {(M, N)}, A {(S, R, K)}; {detail}")


def lora_delta_(
    y: torch.Tensor,
    x: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    scale: torch.Tensor,
    slots: torch.Tensor,
    cfg: dict | None = None,
    a_scale: torch.Tensor | None = None,
    b_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """In place: y [M, N] += scale[s] * B[s] (A[s] x) for each row's slot s.
    x [M, K], A [S, R, K], B [S, N, R], scale [S] fp32, slots [M] int64.
    An int8 bank (A and B int8) passes its scales, a_scale and b_scale
    [S, R] fp32 (quantize_int8)."""
    global KERNEL_CALLS, REFERENCE_CALLS, INT8_CALLS
    check_shapes(y, x, A, B, scale, slots, a_scale, b_scale)
    if not kernel_ok(y, x, A, B, slots):
        REFERENCE_CALLS += 1
        y.copy_(reference_delta(y, x, A, B, scale, slots, a_scale, b_scale))
        return y
    quant = a_scale is not None
    c = {**DEFAULT_CFG, **(cfg or {})}
    M, N = y.shape
    K = x.shape[1]
    ns = split_len(N, c["n_split"], c["block_n"])
    _lora_delta_kernel[(M, _cdiv(N, ns))](
        y,
        x,
        A,
        B,
        scale,
        slots,
        a_scale if quant else scale,  # unread unless QUANT
        b_scale if quant else scale,
        N,
        K,
        y.stride(0),
        x.stride(0),
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        ns,
        R=A.shape[1],
        BLOCK_K=c["block_k"],
        BLOCK_N=c["block_n"],
        QUANT=quant,
        num_warps=c["num_warps"],
    )
    KERNEL_CALLS += 1
    INT8_CALLS += quant
    return y


# --- q, k and v in one launch -------------------------------------------
#
# q_proj, k_proj and v_proj read the same x. lora_qkv_delta_ adds all three
# deltas in one launch: program (row m, part p) is one of
#
#     p < Q_PARTS       q's columns [p * Q_LEN, (p + 1) * Q_LEN)
#     p == Q_PARTS      all of k's columns
#     p == Q_PARTS + 1  all of v's columns
#
# and does what _lora_delta_kernel does for that projection and column
# range, with the same arithmetic (fp32 t and sum, one rounding), so each
# output is bitwise what the per-projection launch writes at the same
# block_k, block_n and num_warps (per_projection_cfg; another block_k sums
# t's chunks in another order, so its last bit can differ). Against
# three launches it saves two launches per layer and puts three or more
# programs per row in one grid instead of one per row in each of three.

QKV_CALLS = 0  # Triton launches of the fused kernel
QKV_REFERENCE_CALLS = 0  # fused calls that fell back to per-projection deltas

QKV_DEFAULT_CFG = {"block_k": 256, "block_n": 256, "q_split": 0, "num_warps": 4}


def per_projection_cfg(qkv_cfg: dict | None) -> dict:
    """lora_delta_'s config with the fused config's reduction: the same
    block_k, block_n and num_warps, one program per row. Its outputs are the
    fused launch's bit for bit."""
    c = {**QKV_DEFAULT_CFG, **(qkv_cfg or {})}
    return {
        "block_k": c["block_k"],
        "block_n": c["block_n"],
        "n_split": 0,
        "num_warps": c["num_warps"],
    }


def qkv_cfg_from_env() -> dict | None:
    """NANOSERVE_LORA_QKV_CFG: JSON overriding QKV_DEFAULT_CFG's keys, or
    None. q_split is the q columns per program (0: all of q in one)."""
    raw = os.environ.get("NANOSERVE_LORA_QKV_CFG", "")
    if not raw:
        return None
    cfg = json.loads(raw)
    unknown = set(cfg) - set(QKV_DEFAULT_CFG)
    if unknown or not all(type(v) is int for v in cfg.values()):
        raise ValueError(f"NANOSERVE_LORA_QKV_CFG: bad config {raw!r}")
    for k in ("block_k", "block_n", "num_warps"):
        if k in cfg and not _pow2(cfg[k]):
            raise ValueError(f"NANOSERVE_LORA_QKV_CFG: {k} must be a power of two")
    if cfg.get("q_split", 0) < 0:
        raise ValueError("NANOSERVE_LORA_QKV_CFG: q_split must be 0 or more")
    return cfg


if HAS_TRITON:

    @triton.jit
    def _delta_part(
        y_row,
        x_row,
        a_slot,
        b_slot,
        s,
        N,
        K,
        stride_ar,
        stride_bn,
        n_lo,
        n_len,
        R: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # _lora_delta_kernel's body for one row, one projection and the
        # columns [n_lo, n_lo + n_len) clipped to N
        rr = tl.arange(0, R)
        rk = tl.arange(0, BLOCK_K)
        rn = tl.arange(0, BLOCK_N)
        a_rows = a_slot + rr[:, None] * stride_ar
        t = tl.zeros((R,), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            kk = k + rk
            k_ok = kk < K
            xv = tl.load(x_row + kk, mask=k_ok, other=0.0).to(tl.float32)
            av = tl.load(a_rows + kk[None, :], mask=k_ok[None, :], other=0.0)
            t += tl.sum(av.to(tl.float32) * xv[None, :], axis=1)
        t = t * s
        for n in range(0, n_len, BLOCK_N):
            nn = n_lo + n + rn
            n_ok = nn < N
            bv = tl.load(
                b_slot + nn[:, None] * stride_bn + rr[None, :],
                mask=n_ok[:, None],
                other=0.0,
            )
            d = tl.sum(bv.to(tl.float32) * t[None, :], axis=1)
            yv = tl.load(y_row + nn, mask=n_ok, other=0.0).to(tl.float32)
            tl.store(y_row + nn, (yv + d).to(y_row.dtype.element_ty), mask=n_ok)

    @triton.jit
    def _lora_qkv_kernel(
        yq_ptr,
        yk_ptr,
        yv_ptr,
        x_ptr,
        aq_ptr,
        ak_ptr,
        av_ptr,
        bq_ptr,
        bk_ptr,
        bv_ptr,
        scale_ptr,
        slot_ptr,
        NQ,
        NKV,
        K,
        stride_yq,
        stride_yk,
        stride_yv,
        stride_xm,
        stride_as,
        stride_ar,
        stride_bqs,
        stride_bkvs,
        stride_bn,
        Q_LEN,
        Q_PARTS,
        R: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        m = tl.program_id(0)
        p = tl.program_id(1)
        slot = tl.load(slot_ptr + m)
        s = tl.load(scale_ptr + slot).to(tl.float32)
        x_row = x_ptr + m * stride_xm
        a_off = slot * stride_as
        if p < Q_PARTS:
            _delta_part(
                yq_ptr + m * stride_yq,
                x_row,
                aq_ptr + a_off,
                bq_ptr + slot * stride_bqs,
                s,
                NQ,
                K,
                stride_ar,
                stride_bn,
                p * Q_LEN,
                Q_LEN,
                R,
                BLOCK_K,
                BLOCK_N,
            )
        elif p == Q_PARTS:
            _delta_part(
                yk_ptr + m * stride_yk,
                x_row,
                ak_ptr + a_off,
                bk_ptr + slot * stride_bkvs,
                s,
                NKV,
                K,
                stride_ar,
                stride_bn,
                0,
                NKV,
                R,
                BLOCK_K,
                BLOCK_N,
            )
        else:
            _delta_part(
                yv_ptr + m * stride_yv,
                x_row,
                av_ptr + a_off,
                bv_ptr + slot * stride_bkvs,
                s,
                NKV,
                K,
                stride_ar,
                stride_bn,
                0,
                NKV,
                R,
                BLOCK_K,
                BLOCK_N,
            )


def qkv_ok(ys, x, As, Bs, slots) -> bool:
    """Can the fused kernel take these? Each part as kernel_ok wants it, and
    the strides it passes once for all three the same in each: A's (one
    packed bank), B's per-row stride for k and v, and B's column stride. k
    and v the same width (one NKV)."""
    if not all(kernel_ok(y, x, A, B, slots) for y, A, B in zip(ys, As, Bs)):
        return False
    Aq, Ak, Av = As
    Bq, Bk, Bv = Bs
    return (
        len({(A.shape, A.stride()) for A in As}) == 1
        and len({A.dtype for A in As} | {B.dtype for B in Bs}) == 1
        and Bk.shape == Bv.shape
        and Bk.stride() == Bv.stride()
        and Bq.stride(1) == Bk.stride(1)
        and Bq.shape[2] == Bk.shape[2]
    )


def lora_qkv_delta_(ys, x, As, Bs, scale, slots, cfg: dict | None = None):
    """In place, for each of q, k, v: y += scale[s] * B[s] (A[s] x) per row.
    ys, As, Bs are (q, k, v) triples shaped as lora_delta_ takes them, all
    with the same x, scale and slots. One launch when qkv_ok holds, else
    one lora_delta_ per projection (same arithmetic either way)."""
    global QKV_CALLS, QKV_REFERENCE_CALLS
    for y, A, B in zip(ys, As, Bs):
        check_shapes(y, x, A, B, scale, slots)
    if not qkv_ok(ys, x, As, Bs, slots):
        QKV_REFERENCE_CALLS += 1
        for y, A, B in zip(ys, As, Bs):
            lora_delta_(y, x, A, B, scale, slots)
        return ys
    c = {**QKV_DEFAULT_CFG, **(cfg or {})}
    yq, yk, yv = ys
    Aq, Ak, Av = As
    Bq, Bk, Bv = Bs
    M, NQ = yq.shape
    NKV = yk.shape[1]
    K = x.shape[1]
    q_len = split_len(NQ, c["q_split"], c["block_n"])
    q_parts = _cdiv(NQ, q_len)
    _lora_qkv_kernel[(M, q_parts + 2)](
        yq,
        yk,
        yv,
        x,
        Aq,
        Ak,
        Av,
        Bq,
        Bk,
        Bv,
        scale,
        slots,
        NQ,
        NKV,
        K,
        yq.stride(0),
        yk.stride(0),
        yv.stride(0),
        x.stride(0),
        Aq.stride(0),
        Aq.stride(1),
        Bq.stride(0),
        Bk.stride(0),
        Bq.stride(1),
        q_len,
        q_parts,
        R=Aq.shape[1],
        BLOCK_K=c["block_k"],
        BLOCK_N=c["block_n"],
        num_warps=c["num_warps"],
    )
    QKV_CALLS += 1
    return ys


SIGNATURE = {
    "y_ptr": "*fp16",
    "x_ptr": "*fp16",
    "a_ptr": "*fp16",
    "b_ptr": "*fp16",
    "scale_ptr": "*fp32",
    "slot_ptr": "*i64",
    "as_ptr": "*fp32",
    "bs_ptr": "*fp32",
    "N": "i32",
    "K": "i32",
    "stride_ym": "i32",
    "stride_xm": "i32",
    "stride_as": "i32",
    "stride_ar": "i32",
    "stride_bs": "i32",
    "stride_bn": "i32",
    "N_SPLIT": "i32",
}


def compile_only(
    capability: int = 75, R: int = 16, cfg: dict | None = None, quant: bool = False
):
    """Compile the kernel for a CUDA target without a GPU (the T4 is sm_75):
    Triton lowers to PTX and assembles it with its bundled ptxas on the
    host. Returns the compiled kernel (asm["ptx"], asm["cubin"]). quant:
    the int8 bank's variant (int8 A and B, the scales read)."""
    from triton.backends.compiler import GPUTarget

    c = {**DEFAULT_CFG, **(cfg or {})}
    sig = dict(SIGNATURE)
    if quant:
        sig.update(a_ptr="*i8", b_ptr="*i8")
    src = triton.compiler.ASTSource(
        fn=_lora_delta_kernel,
        signature=sig,
        constexprs={
            "R": R,
            "BLOCK_K": c["block_k"],
            "BLOCK_N": c["block_n"],
            "QUANT": quant,
        },
    )
    return triton.compile(
        src,
        target=GPUTarget("cuda", capability, 32),
        options={"num_warps": c["num_warps"]},
    )


QKV_SIGNATURE = {
    **{f"y{p}_ptr": "*fp16" for p in "qkv"},
    "x_ptr": "*fp16",
    **{f"a{p}_ptr": "*fp16" for p in "qkv"},
    **{f"b{p}_ptr": "*fp16" for p in "qkv"},
    "scale_ptr": "*fp32",
    "slot_ptr": "*i64",
    **{
        k: "i32"
        for k in (
            "NQ",
            "NKV",
            "K",
            "stride_yq",
            "stride_yk",
            "stride_yv",
            "stride_xm",
            "stride_as",
            "stride_ar",
            "stride_bqs",
            "stride_bkvs",
            "stride_bn",
            "Q_LEN",
            "Q_PARTS",
        )
    },
}


def compile_qkv_only(capability: int = 75, R: int = 16, cfg: dict | None = None):
    """compile_only for the fused q/k/v kernel."""
    from triton.backends.compiler import GPUTarget

    c = {**QKV_DEFAULT_CFG, **(cfg or {})}
    src = triton.compiler.ASTSource(
        fn=_lora_qkv_kernel,
        signature=QKV_SIGNATURE,
        constexprs={"R": R, "BLOCK_K": c["block_k"], "BLOCK_N": c["block_n"]},
    )
    return triton.compile(
        src,
        target=GPUTarget("cuda", capability, 32),
        options={"num_warps": c["num_warps"]},
    )
