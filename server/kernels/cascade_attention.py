"""Cascade decode attention: the tokens every row of a batch shares are read
once per group of queries, not once per query.

With the prefix cache on, rows that start with the same preamble hold it in
the same physical blocks. The per-head fused kernel
(fused_rope_attention.py) still walks those blocks once for every (row,
head): at batch 32 with 12 query heads over 2 KV heads, each prefix tile is
loaded 192 times a layer. On a T4 that walk is 3.35 ms of a decode step at
a 320-token prefix (docs/prefix_ceiling_t4.md).

Two launches a layer here:

- the prefix pass: one program per (KV head, tile of MQ queries, split of
  the prefix). A tile holds MQ consecutive (row, head-in-group) queries of
  one KV head, from any rows: the prefix K/V is the same for all of them.
  The program applies rotary to its queries, then for each K/V tile of the
  prefix does scores = q @ k^T and acc += p @ v over the whole query tile
  (tl.dot products, or broadcast multiplies), and stores the online-softmax
  state (m, l, acc) per query and split;
- the row pass: the per-head fused kernel (rotary, the KV write, the row's
  own tokens through the block table), started from the merged prefix state
  instead of an empty one, over tokens [shared, len].

`shared` is a device tensor, so a captured CUDA graph follows it. With
shared = 0 the prefix pass stores empty states and the row pass does all
the work, at the cost of the extra launch.

Not bit-exact against the per-head kernel: the prefix sums run in another
order. Token agreement is measured, not assumed.

Nothing serves this yet. bench/fused_attn_bench.py times it (the cs_, cl_
and cb_ variants) and tests/test_cascade_kernel.py checks it against the
torch reference, on a card or through Triton's interpreter.
"""

from __future__ import annotations

import torch

from . import fused_rope_attention as fra
from .paged_attention_triton import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    _rope = fra._rope

# launches of the pair below
CASCADE_CALLS = 0

# defaults of the prefix pass: queries a tile, prefix tokens a K/V tile,
# programs along the prefix, warps
PREFIX_MQ = 16
PREFIX_L = 32
PREFIX_SPLITS = 10
PREFIX_WARPS = 4
# the prefix pass's two products (its MODE constexpr is the index)
MODES = ("dot", "low", "bcast")


def dot_tile_bytes(mq: int, block_l: int, d: int) -> int:
    """Shared memory the prefix pass's dots stage on a card without Triton's
    tensor-core path (a T4): there a dot runs as FMAs over both operands
    staged in shared memory as fp32. q [mq, d] stays staged across the
    loop; k [block_l, d] gives way to p [mq, block_l] and v [block_l, d],
    which are the larger pair. Compiled for sm_75 the kernel needs this
    plus at most 256 bytes (results/cascade_kernel_t4/compile_sm75.json);
    a T4 allows 65,536 a program."""
    return (mq * d + mq * block_l + block_l * d) * 4


if HAS_TRITON:

    @triton.jit
    def _cascade_prefix_kernel(
        q_ptr,
        cos_ptr,
        sin_ptr,
        kp_ptr,
        vp_ptr,
        tbl_ptr,
        shared_ptr,
        m_ptr,
        l_ptr,
        acc_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_cb,
        stride_cd,
        stride_sb,
        stride_sd,
        stride_ks,
        stride_kph,
        stride_kpd,
        stride_vs,
        stride_vph,
        stride_vpd,
        stride_tk,
        NQ,
        D,
        scale,
        H: tl.constexpr,
        HKV: tl.constexpr,
        GROUP: tl.constexpr,
        MQ: tl.constexpr,
        BS: tl.constexpr,
        SP: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
        MODE: tl.constexpr,
    ):
        """One program per (query tile, KV head, prefix split). NQ = rows x
        GROUP, the queries of one KV head. Reads the prefix through row 0's
        block table: every row's leading entries are the same blocks.
        MODE 0: fp32 dots. MODE 1: dots on the pool's dtype (tensor cores
        where Triton has them). MODE 2: no dot, broadcast multiplies with
        no operand staged in shared memory, so MQ may be under 16."""
        pid = tl.program_id(0)
        s = pid % SP
        t = pid // SP
        kvh = t % HKV
        qt = t // HKV

        qi = qt * MQ + tl.arange(0, MQ)
        q_valid = qi < NQ
        b = qi // GROUP
        h = kvh * GROUP + qi % GROUP

        d_offs = tl.arange(0, BLOCK_D)
        d_valid = d_offs < D
        half = D // 2
        r_offs = tl.where(d_offs < half, d_offs + half, d_offs - half)
        neg_first = d_offs < half

        qm = q_valid[:, None] & d_valid[None, :]
        cos = tl.load(
            cos_ptr + b[:, None] * stride_cb + d_offs[None, :] * stride_cd,
            mask=qm,
            other=0.0,
        ).to(tl.float32)
        sin = tl.load(
            sin_ptr + b[:, None] * stride_sb + d_offs[None, :] * stride_sd,
            mask=qm,
            other=0.0,
        ).to(tl.float32)
        qbase = q_ptr + b[:, None] * stride_qb + h[:, None] * stride_qh
        q = _rope(
            tl.load(qbase + d_offs[None, :] * stride_qd, mask=qm, other=0.0).to(
                tl.float32
            ),
            tl.load(qbase + r_offs[None, :] * stride_qd, mask=qm, other=0.0).to(
                tl.float32
            ),
            cos,
            sin,
            neg_first[None, :],
            q_ptr,
        )
        q = tl.where(qm, q, 0.0)
        if MODE == 1:
            q_lo = (q * scale).to(kp_ptr.dtype.element_ty)

        # this program's stretch of the prefix, in whole K/V tiles
        n_shared = tl.load(shared_ptr)
        chunk = tl.cdiv(tl.cdiv(n_shared, SP), BLOCK_L) * BLOCK_L
        t_start = s * chunk
        t_end = tl.minimum(t_start + chunk, n_shared)

        m_i = tl.full([MQ], value=float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([MQ], dtype=tl.float32)
        acc = tl.zeros([MQ, BLOCK_D], dtype=tl.float32)

        for start in range(t_start, t_end, BLOCK_L):
            t_offs = start + tl.arange(0, BLOCK_L)
            t_valid = t_offs < t_end
            blk = tl.load(tbl_ptr + (t_offs // BS) * stride_tk, mask=t_valid, other=0)
            slot = blk * BS + t_offs % BS
            ld_mask = t_valid[:, None] & d_valid[None, :]
            k = tl.load(
                kp_ptr
                + slot[:, None] * stride_ks
                + kvh * stride_kph
                + d_offs[None, :] * stride_kpd,
                mask=ld_mask,
                other=0.0,
            )
            if MODE == 1:
                sc = tl.dot(q_lo, tl.trans(k))
            elif MODE == 2:
                sc = (
                    tl.sum(q[:, None, :] * k.to(tl.float32)[None, :, :], axis=2) * scale
                )
            else:
                sc = (
                    tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee")
                    * scale
                )
            sc = tl.where(t_valid[None, :], sc, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.exp(sc - m_safe[:, None])
            alpha = tl.exp(m_i - m_safe)
            v = tl.load(
                vp_ptr
                + slot[:, None] * stride_vs
                + kvh * stride_vph
                + d_offs[None, :] * stride_vpd,
                mask=ld_mask,
                other=0.0,
            )
            if MODE == 1:
                pv = tl.dot(p.to(v.dtype), v)
            elif MODE == 2:
                pv = tl.sum(p[:, :, None] * v.to(tl.float32)[None, :, :], axis=1)
            else:
                pv = tl.dot(p, v.to(tl.float32), input_precision="ieee")
            acc = acc * alpha[:, None] + pv
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        # the row pass's layout: state (b*H + h)*SP + s
        part = (b * H + h) * SP + s
        tl.store(m_ptr + part, m_i, mask=q_valid)
        tl.store(l_ptr + part, l_i, mask=q_valid)
        tl.store(acc_ptr + part[:, None] * BLOCK_D + d_offs[None, :], acc, mask=qm)

    @triton.jit
    def _cascade_rows_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        cos_ptr,
        sin_ptr,
        kp_ptr,
        vp_ptr,
        tbl_ptr,
        lens_ptr,
        slots_ptr,
        shared_ptr,
        out_ptr,
        m_ptr,
        l_ptr,
        acc_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vd,
        stride_cb,
        stride_cd,
        stride_sb,
        stride_sd,
        stride_ks,
        stride_kph,
        stride_kpd,
        stride_vs,
        stride_vph,
        stride_vpd,
        stride_tb,
        stride_tk,
        stride_ob,
        stride_oh,
        stride_od,
        D,
        scale,
        H: tl.constexpr,
        GROUP: tl.constexpr,
        BS: tl.constexpr,
        SP: tl.constexpr,
        SP2: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """One program per (row, head): fused_rope_attention's per-head
        kernel with its loop started at the shared length, from the prefix
        pass's states for this query merged into one."""
        bh = tl.program_id(0)
        b = bh // H
        h = bh % H
        kvh = h // GROUP

        d_offs = tl.arange(0, BLOCK_D)
        d_valid = d_offs < D
        half = D // 2
        r_offs = tl.where(d_offs < half, d_offs + half, d_offs - half)
        neg_first = d_offs < half

        cos = tl.load(cos_ptr + b * stride_cb + d_offs * stride_cd, mask=d_valid).to(
            tl.float32
        )
        sin = tl.load(sin_ptr + b * stride_sb + d_offs * stride_sd, mask=d_valid).to(
            tl.float32
        )
        qrow = q_ptr + b * stride_qb + h * stride_qh
        q = _rope(
            tl.load(qrow + d_offs * stride_qd, mask=d_valid, other=0.0).to(tl.float32),
            tl.load(qrow + r_offs * stride_qd, mask=d_valid, other=0.0).to(tl.float32),
            cos,
            sin,
            neg_first,
            q_ptr,
        )
        krow = k_ptr + b * stride_kb + kvh * stride_kh
        k_new = _rope(
            tl.load(krow + d_offs * stride_kd, mask=d_valid, other=0.0).to(tl.float32),
            tl.load(krow + r_offs * stride_kd, mask=d_valid, other=0.0).to(tl.float32),
            cos,
            sin,
            neg_first,
            q_ptr,
        )
        v_new = tl.load(
            v_ptr + b * stride_vb + kvh * stride_vh + d_offs * stride_vd,
            mask=d_valid,
            other=0.0,
        )
        slot_w = tl.load(slots_ptr + b)
        tl.store(
            kp_ptr + slot_w * stride_ks + kvh * stride_kph + d_offs * stride_kpd,
            k_new.to(kp_ptr.dtype.element_ty),
            mask=d_valid,
        )
        tl.store(
            vp_ptr + slot_w * stride_vs + kvh * stride_vph + d_offs * stride_vpd,
            v_new.to(vp_ptr.dtype.element_ty),
            mask=d_valid,
        )
        tl.debug_barrier()

        # the prefix: SP states for this query, merged as split-K merges
        s_offs = tl.arange(0, SP2)
        s_valid = s_offs < SP
        part = bh * SP + s_offs
        m_p = tl.load(m_ptr + part, mask=s_valid, other=float("-inf"))
        l_p = tl.load(l_ptr + part, mask=s_valid, other=0.0)
        a_p = tl.load(
            acc_ptr + part[:, None] * BLOCK_D + d_offs[None, :],
            mask=s_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        m_0 = tl.max(m_p, axis=0)
        m_0safe = tl.where(m_0 == float("-inf"), 0.0, m_0)
        w = tl.exp(m_p - m_0safe)
        m_i = tl.zeros([1], dtype=tl.float32) + m_0
        l_i = tl.zeros([1], dtype=tl.float32) + tl.sum(l_p * w, axis=0)
        acc = tl.sum(a_p * w[:, None], axis=0)

        # the row's own tokens: the per-head kernel's loop, from the prefix on
        n_shared = tl.load(shared_ptr)
        t_end = tl.load(lens_ptr + b) + 1

        for start in range(n_shared, t_end, BLOCK_L):
            t_offs = start + tl.arange(0, BLOCK_L)
            t_valid = t_offs < t_end
            blk = tl.load(
                tbl_ptr + b * stride_tb + (t_offs // BS) * stride_tk,
                mask=t_valid,
                other=0,
            )
            slot = blk * BS + t_offs % BS
            ld_mask = t_valid[:, None] & d_valid[None, :]
            k = tl.load(
                kp_ptr
                + slot[:, None] * stride_ks
                + kvh * stride_kph
                + d_offs[None, :] * stride_kpd,
                mask=ld_mask,
                other=0.0,
            ).to(tl.float32)
            sc = tl.sum(q[None, :] * k, axis=1) * scale
            sc = tl.where(t_valid, sc, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc, axis=0))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.exp(sc - m_safe)
            alpha = tl.exp(m_i - m_safe)
            v = tl.load(
                vp_ptr
                + slot[:, None] * stride_vs
                + kvh * stride_vph
                + d_offs[None, :] * stride_vpd,
                mask=ld_mask,
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new

        l_safe = tl.where(l_i == 0.0, 1.0, l_i)
        out = acc / l_safe
        tl.store(
            out_ptr + b * stride_ob + h * stride_oh + d_offs * stride_od,
            out.to(out_ptr.dtype.element_ty),
            mask=d_valid,
        )


# argument types of a launch on fp16 pools, for compiling without a card
_PTR_TYPES = {
    **{f"{n}_ptr": "*fp16" for n in ("q", "k", "v", "cos", "sin", "kp", "vp", "out")},
    **{f"{n}_ptr": "*i64" for n in ("tbl", "lens", "slots", "shared")},
    **{f"{n}_ptr": "*fp32" for n in ("m", "l", "acc")},
}


def _compile_only(fn, constexprs: dict, num_warps: int, capability: int, types=None):
    """Compile one kernel for a CUDA target without a GPU (a T4 is sm_75),
    as lora_delta.compile_only does: Triton lowers to PTX and assembles it
    with its bundled ptxas. The compiled kernel: asm["ptx"], and
    metadata.shared, the shared memory a program needs, which the launch
    on a card compares with the card's limit."""
    from triton.backends.compiler import GPUTarget

    types = {**_PTR_TYPES, **(types or {})}
    sig = {
        name: types.get(name, "fp32" if name == "scale" else "i32")
        for name in fn.arg_names
        if name not in constexprs
    }
    src = triton.compiler.ASTSource(fn=fn, signature=sig, constexprs=constexprs)
    return triton.compile(
        src,
        target=GPUTarget("cuda", capability, 32),
        options={"num_warps": num_warps},
    )


def compile_prefix_only(
    capability: int = 75,
    shape: tuple[int, int, int] = (12, 2, 128),
    block_size: int = 16,
    mq: int = PREFIX_MQ,
    prefix_l: int = PREFIX_L,
    prefix_splits: int = PREFIX_SPLITS,
    prefix_warps: int = PREFIX_WARPS,
    mode: str = "dot",
):
    """The prefix pass as cascade_fused_attention launches it at a model
    shape (H, H_kv, D), compiled without a card."""
    H, Hkv, D = shape
    return _compile_only(
        _cascade_prefix_kernel,
        {
            "H": H,
            "HKV": Hkv,
            "GROUP": H // Hkv,
            "MQ": mq,
            "BS": block_size,
            "SP": prefix_splits,
            "BLOCK_L": prefix_l,
            "BLOCK_D": triton.next_power_of_2(D),
            "MODE": MODES.index(mode),
        },
        prefix_warps,
        capability,
    )


def compile_rows_only(
    capability: int = 75,
    shape: tuple[int, int, int] = (12, 2, 128),
    block_size: int = 16,
    prefix_splits: int = PREFIX_SPLITS,
    block_l: int = 256,
    num_warps: int = 4,
):
    """The row pass at a model shape, compiled without a card."""
    H, Hkv, D = shape
    return _compile_only(
        _cascade_rows_kernel,
        {
            "H": H,
            "GROUP": H // Hkv,
            "BS": block_size,
            "SP": prefix_splits,
            "SP2": triton.next_power_of_2(prefix_splits),
            "BLOCK_L": block_l,
            "BLOCK_D": triton.next_power_of_2(D),
        },
        num_warps,
        capability,
    )


def compile_grouped_bcast_only(
    capability: int = 75,
    shape: tuple[int, int, int] = (12, 2, 128),
    block_size: int = 16,
    block_l: int = fra.GQA_BLOCK_L,
    num_warps: int = 4,
):
    """The grouped kernel's broadcast form (fused_rope_kv_paged_attention
    with grouped and bcast, split 1) at a model shape, compiled without a
    card. At split 1 the launch passes the output for the three state
    pointers, so they are typed as it is."""
    H, Hkv, D = shape
    return _compile_only(
        fra._fused_rope_kv_attn_gqa_kernel,
        {
            "H": H,
            "HKV": Hkv,
            "GROUP": H // Hkv,
            "GP": triton.next_power_of_2(H // Hkv),
            "BS": block_size,
            "NUM_SPLITS": 1,
            "BLOCK_L": block_l,
            "BLOCK_D": triton.next_power_of_2(D),
            "TC": False,
            "BC": True,
        },
        num_warps,
        capability,
        types={f"{n}_ptr": "*fp16" for n in ("m", "l", "acc")},
    )


def cascade_fused_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    lens: torch.Tensor,
    slots: torch.Tensor,
    shared: torch.Tensor,
    block_size: int,
    scale: float | None = None,
    mq: int = PREFIX_MQ,
    prefix_l: int = PREFIX_L,
    prefix_splits: int = PREFIX_SPLITS,
    prefix_warps: int = PREFIX_WARPS,
    mode: str = "dot",
    block_l: int = 256,
    num_warps: int = 4,
) -> torch.Tensor:
    """Rotary + KV write + paged decode attention, the shared prefix through
    the prefix pass. Arguments as fused_rope_kv_paged_attention, plus
    shared: an integer tensor [1] on the device, the number of leading
    tokens every row of block_tables holds in the same blocks. It must be a
    multiple of block_size and at most every row's lens.

    mq, prefix_l, prefix_splits and prefix_warps shape the prefix pass:
    queries a tile, prefix tokens a K/V tile, programs along the prefix,
    warps. mode picks its two products: "dot" fp32 dots, "low" dots on the
    pool's dtype (as the tensor-core variant of the grouped kernel),
    "bcast" broadcast multiplies with no dot. Returns [B, H, D] in q's
    dtype."""
    global CASCADE_CALLS
    if not HAS_TRITON:
        raise RuntimeError("triton is not available on this machine")
    B, H, D = q.shape
    Hkv = k_pool.shape[1]
    assert H % Hkv == 0 and D % 2 == 0
    group = H // Hkv
    assert mode in MODES, mode
    floor = 1 if mode == "bcast" else 16  # tl.dot's smallest side
    assert mq >= floor and mq & (mq - 1) == 0, "a power of two, 16 up for a dot"
    assert prefix_l >= 16 and prefix_l & (prefix_l - 1) == 0
    assert block_l % block_size == 0 and prefix_splits >= 1
    assert shared.numel() == 1 and not shared.dtype.is_floating_point
    if scale is None:
        scale = D**-0.5
    SP = prefix_splits
    BD = triton.next_power_of_2(D)
    dev = q.device
    m_part = torch.empty(B * H * SP, device=dev, dtype=torch.float32)
    l_part = torch.empty(B * H * SP, device=dev, dtype=torch.float32)
    acc_part = torch.empty(B * H * SP, BD, device=dev, dtype=torch.float32)
    out = torch.empty_like(q)
    nq = B * group
    tiles = -(-nq // mq)
    _cascade_prefix_kernel[(tiles * Hkv * SP,)](
        q, cos, sin, k_pool, v_pool, block_tables, shared,
        m_part, l_part, acc_part,
        q.stride(0), q.stride(1), q.stride(2),
        cos.stride(0), cos.stride(1), sin.stride(0), sin.stride(1),
        k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
        v_pool.stride(0), v_pool.stride(1), v_pool.stride(2),
        block_tables.stride(1),
        nq,
        D,
        scale,
        H=H,
        HKV=Hkv,
        GROUP=group,
        MQ=mq,
        BS=block_size,
        SP=SP,
        BLOCK_L=prefix_l,
        BLOCK_D=BD,
        MODE=MODES.index(mode),
        num_warps=prefix_warps,
    )  # fmt: skip
    _cascade_rows_kernel[(B * H,)](
        q, k, v, cos, sin, k_pool, v_pool, block_tables, lens, slots, shared,
        out, m_part, l_part, acc_part,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        cos.stride(0), cos.stride(1), sin.stride(0), sin.stride(1),
        k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
        v_pool.stride(0), v_pool.stride(1), v_pool.stride(2),
        block_tables.stride(0), block_tables.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        D,
        scale,
        H=H,
        GROUP=group,
        BS=block_size,
        SP=SP,
        SP2=triton.next_power_of_2(SP),
        BLOCK_L=block_l,
        BLOCK_D=BD,
        num_warps=num_warps,
    )  # fmt: skip
    CASCADE_CALLS += 1
    return out


def reference_cascade_attention(
    q, k, v, cos, sin, k_pool, v_pool, block_tables, lens, slots, shared,
    block_size, scale=None, mq=PREFIX_MQ, prefix_l=PREFIX_L,
    prefix_splits=PREFIX_SPLITS,
):  # fmt: skip
    """A torch mirror of the two passes, state for state: the prefix pass's
    (m, l, acc) per query and split in fp32, their merge, then the row's own
    tokens as one more online-softmax step. Writes the pools as the kernel
    does. For CPU tests of the arithmetic; mq and prefix_l only shape the
    kernel's tiles, so they change nothing here."""
    B, H, D = q.shape
    Hkv = k_pool.shape[1]
    group = H // Hkv
    if scale is None:
        scale = D**-0.5
    qr = fra.unfused_rope_kv(q, k, v, cos, sin, k_pool, v_pool, slots).float()
    n = int(shared.reshape(-1)[0])
    SP = prefix_splits
    chunk = -(-(-(-n // SP)) // prefix_l) * prefix_l
    neg = float("-inf")
    out = torch.empty(B, H, D, dtype=torch.float32)
    pos0 = torch.arange(n)
    slot0 = block_tables[0][pos0 // block_size] * block_size + pos0 % block_size
    for b in range(B):
        t_end = int(lens[b]) + 1
        pos = torch.arange(n, t_end)
        own = block_tables[b][pos // block_size] * block_size + pos % block_size
        for h in range(H):
            kvh = h // group
            m_p = torch.full((SP,), neg)
            l_p = torch.zeros(SP)
            a_p = torch.zeros(SP, D)
            for s in range(SP):
                lo, hi = s * chunk, min(s * chunk + chunk, n)
                if lo >= hi:
                    continue
                sl = slot0[lo:hi]
                sc = (k_pool[sl, kvh].float() @ qr[b, h]) * scale
                m_p[s] = sc.max()
                p = torch.exp(sc - m_p[s])
                l_p[s] = p.sum()
                a_p[s] = p @ v_pool[sl, kvh].float()
            m0 = m_p.max()
            m0s = 0.0 if m0 == neg else m0
            w = torch.exp(m_p - m0s)
            m_i, l_i, acc = m0, (l_p * w).sum(), (a_p * w[:, None]).sum(0)
            if len(own):
                sc = (k_pool[own, kvh].float() @ qr[b, h]) * scale
                m_new = torch.maximum(m_i, sc.max())
                p = torch.exp(sc - m_new)
                alpha = torch.exp(m_i - m_new)
                acc = acc * alpha + p @ v_pool[own, kvh].float()
                l_i = l_i * alpha + p.sum()
            out[b, h] = acc / (1.0 if l_i == 0 else l_i)
    return out.to(q.dtype)
