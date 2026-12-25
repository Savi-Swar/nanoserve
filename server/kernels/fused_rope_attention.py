"""One launch per layer for the decode attention block: rotary on q and k,
the new token's K/V written into the paged pool, then paged decode attention.

The paged fused engines (paged_fused, paged_fused_graph, and the compiled
graph engine) otherwise run, per layer and step: about ten small elementwise
kernels for rotary (mul, neg, cat, mul, add, for q and for k), two
index_copy_ for the KV write, an add for lens + 1, and then the attention
kernel. At decode sizes each of those is a few microseconds of launch and
DRAM round trip for a few KB of data, times 28 layers.

Here one Triton program per (sequence, head) (times NUM_SPLITS with split-K)
does all of it:

- loads q, k (pre-rotary, straight from the projections) and cos/sin, and
  applies rotate_half rotary with the same fp16 roundings eager PyTorch
  makes (product rounded, product rounded, sum rounded), through mul.rn /
  add.rn so the compiler cannot contract them into an FMA; the rotated
  values are then bit-identical to the unfused path;
- stores the rotated k and v at the row's write slot (every program of the
  kv head stores the same bytes) and passes a block barrier, so its own
  tile loads see the new token;
- runs the unfused paged kernel's online-softmax loop unchanged, so the
  output is bit-identical too (checked on a T4 by bench.fused_attn_bench).

A first version took the new token's k/v from registers inside the loop
(a tl.where per tile) instead of the store + barrier; it cost 0.3 to 1.2 ms
per step over attention alone and lost at 8192 tokens.

NANOSERVE_FUSED_ATTN=2 selects a GQA-grouped variant instead: one program
per (sequence, kv head) runs the whole query group against each K/V tile
(fp32 tl.dot), so a tile is read once instead of GROUP times. Not
bit-exact against the per-head kernel; for long contexts.

NANOSERVE_FUSED_ATTN=3 serves the grouped kernel on tensor cores (tc=True:
the scaled query, K, V and the probabilities in fp16, fp32 accumulation)
with 32-token tiles and 4 warps for grouped-query models, and the per-head
kernel for models without grouping. On an L4 at the 7B shape it took 0.434
of the per-head kernel's time or less in every measured cell
(docs/l4_attn_sweep.md). Not bit-exact against the per-head kernel.

Split-K (NUM_SPLITS > 1) writes partials and reuses the existing merge
kernel: two launches. Chunk bounds come from the lens tensor on the device,
so a fixed split count is CUDA-graph safe; the graph engine still pins it to
1 (FORCE_NUM_SPLITS), matching the unfused path.

NANOSERVE_FUSED_ATTN=1, 2 or 3 turns it on for every caller of
use_triton_attention, and 0 turns it off: use_triton_attention installs
fused_attention_forward on each eligible attention module, and
restore_attention removes it. Without Triton (CPU tests) the same forward
runs a torch path with the unfused math, so the plumbing is tested in CI;
on MPS the module's own forward runs (the Metal kernel path).

With the variable unset, the single-device paged fused engines
(paged_fused, paged_fused_cpp, paged_fused_graph,
paged_fused_graph_compiled) turn the per-head kernel on for themselves when
the model is on CUDA and Triton is installed (engine_default,
docs/fused_default.md). Nothing else does: spec_graph, the tensor-parallel
and two-GPU pipeline engines and the benches that swap attention directly
stay unfused unless the variable asks.
"""

from __future__ import annotations

import os
import types

import torch

from . import paged_attention_triton as pat
from .paged_attention_triton import HAS_TRITON
from .paged_runtime import NanoPagedCache, PagedKV, gather_sdpa_fallback

if HAS_TRITON:
    import triton
    import triton.language as tl

# read once at import; tests and benches flip the module attributes.
# "1": the per-head kernel (bit-exact vs unfused); "2": the GQA-grouped one;
# "3": the grouped one on tensor cores for GQA models, per-head otherwise
_FLAG = os.environ.get("NANOSERVE_FUSED_ATTN", "0")
FUSED_ATTN = _FLAG in ("1", "2", "3")
# the variable is unset: the paged fused engines decide (engine_default)
FUSED_UNSET = "NANOSERVE_FUSED_ATTN" not in os.environ
FUSED_GROUPED = _FLAG == "2"
FUSED_TC = _FLAG == "3"
# the tensor-core configuration the L4 sweep chose (tc_L32_w4, split 1)
TC_BLOCK_L = 32
TC_WARPS = 4
# K/V tile of the grouped kernel (its [GP, D] x [D, BLOCK_L] dots keep a
# smaller tile than the per-head kernel's 256 in registers)
GQA_BLOCK_L = 64

# incremented on every Triton launch, so a test can tell the fused kernel
# actually ran rather than a fallback
FUSED_CALLS = 0
# the compiled attention kernel of the last launch (its .asm holds the
# ttgir), so the bench can show which dots a variant compiled to
LAST_KERNEL = None
# the no-Triton torch path through the same forward (CPU tests)
FALLBACK_CALLS = 0
# the part of FUSED_CALLS that warm_fused_kernels launched: compiles, not a
# forward of the model
WARM_CALLS = 0

# attention classes whose forward is: q/k/v Linear, rotate_half rotary with
# full-width cos/sin, cache.update, attention, o_proj (no q/k norms, no
# partial rotary). Anything else keeps its own forward.
ELIGIBLE = ("Qwen2Attention", "LlamaAttention", "MistralAttention")


# Triton's CPU interpreter (tests/test_fused_attn_interpret.py) runs no
# inline asm; there numpy's fp32 ops already round each result and never
# contract into an FMA, so plain ops give the same roundings
_INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"

if HAS_TRITON and _INTERPRET:

    @triton.jit
    def _mul_rn(a, b):
        return a * b

    @triton.jit
    def _add_rn(a, b):
        return a + b

elif HAS_TRITON:

    @triton.jit
    def _mul_rn(a, b):
        # mul.rn / add.rn: explicit rounding, which ptxas never contracts into
        # an FMA, and inline asm hides the ops from LLVM's fp16 narrowing too
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=r,r,r",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _add_rn(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;",
            "=r,r,r",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )


if HAS_TRITON:

    @triton.jit
    def _rope(x, xr, cos, sin, neg_first, like_ptr):
        """x*cos + rotate_half(x)*sin with eager's roundings: each fp16 op
        computes in fp32 and rounds to fp16 (an fp16*fp16 product is exact
        in fp32, so this is one correctly rounded result per op). Plain
        `*` and `+` here were contracted into one fp16 FMA (Triton 3.9
        defaults to FP fusion), one rounding instead of three: rotated k off
        by an ulp, measured on the first Kaggle run. like_ptr supplies the
        storage dtype."""
        ty = like_ptr.dtype.element_ty
        xr = tl.where(neg_first, -xr, xr)
        a = _mul_rn(x, cos).to(ty).to(tl.float32)
        b = _mul_rn(xr, sin).to(ty).to(tl.float32)
        return _add_rn(a, b).to(ty).to(tl.float32)

    @triton.jit
    def _fused_rope_kv_attn_kernel(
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
        NUM_SPLITS: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        s = pid % NUM_SPLITS
        bh = pid // NUM_SPLITS
        b = bh // H
        h = bh % H
        kvh = h // GROUP

        d_offs = tl.arange(0, BLOCK_D)
        d_valid = d_offs < D
        half = D // 2
        # rotate_half: first half pairs with -x[d + D/2], second with x[d - D/2]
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
        # every program of this (row, kv head) stores the same bytes at the
        # slot, then a block barrier makes its own store visible to its own
        # tile loads; other programs' stores of the slot are identical, so
        # whichever lands last changes nothing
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

        # from here on: the unfused paged kernel's loop, unchanged
        seq_len = tl.load(lens_ptr + b) + 1
        chunk = tl.cdiv(seq_len, NUM_SPLITS)
        t_start = s * chunk
        t_end = tl.minimum(t_start + chunk, seq_len)

        m_i = tl.full([1], value=float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([1], dtype=tl.float32)
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for start in range(t_start, t_end, BLOCK_L):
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

        if NUM_SPLITS == 1:
            l_safe = tl.where(l_i == 0.0, 1.0, l_i)
            out = acc / l_safe
            tl.store(
                out_ptr + b * stride_ob + h * stride_oh + d_offs * stride_od,
                out.to(out_ptr.dtype.element_ty),
                mask=d_valid,
            )
        else:
            part = bh * NUM_SPLITS + s
            one = tl.arange(0, 1)
            tl.store(m_ptr + part + one, m_i)
            tl.store(l_ptr + part + one, l_i)
            tl.store(acc_ptr + part * BLOCK_D + d_offs, acc, mask=d_valid)

    @triton.jit
    def _fused_rope_kv_attn_gqa_kernel(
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
        HKV: tl.constexpr,
        GROUP: tl.constexpr,
        GP: tl.constexpr,
        BS: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
        TC: tl.constexpr,
        BC: tl.constexpr,
    ):
        """GQA-grouped variant: one program per (row, kv head, split) runs all
        GROUP query heads against each K/V tile, so a tile is read from DRAM
        once instead of GROUP times. Scores and p@v are tl.dot over
        [GP, D] x [D, BLOCK_L]; GP pads GROUP to tl.dot's 16-row minimum.
        TC=False: fp32 dots (ieee) on K/V converted to fp32, CUDA cores.
        TC=True: the scaled q, K, V and p in the pool's dtype into tensor-core
        dots with fp32 accumulation, as FlashAttention decodes. Neither is
        bit-exact against the per-head kernel (other summation order, and TC
        rounds q and p to the pool dtype); token agreement is measured, not
        assumed. BC=True (not with TC) takes no dot: both products are
        broadcast multiplies, so GP need only pad GROUP to a power of two.
        A card without Triton's tensor-core path runs a dot as FMAs over
        operands staged in shared memory; this form stages no operand and
        uses shared memory only for its reductions."""
        pid = tl.program_id(0)
        s = pid % NUM_SPLITS
        bk = pid // NUM_SPLITS
        b = bk // HKV
        kvh = bk % HKV

        d_offs = tl.arange(0, BLOCK_D)
        d_valid = d_offs < D
        g_offs = tl.arange(0, GP)
        g_valid = g_offs < GROUP
        heads = kvh * GROUP + g_offs
        half = D // 2
        r_offs = tl.where(d_offs < half, d_offs + half, d_offs - half)
        neg_first = d_offs < half

        cos = tl.load(cos_ptr + b * stride_cb + d_offs * stride_cd, mask=d_valid).to(
            tl.float32
        )
        sin = tl.load(sin_ptr + b * stride_sb + d_offs * stride_sd, mask=d_valid).to(
            tl.float32
        )
        qm = g_valid[:, None] & d_valid[None, :]
        qbase = q_ptr + b * stride_qb + heads[:, None] * stride_qh
        q = _rope(
            tl.load(qbase + d_offs[None, :] * stride_qd, mask=qm, other=0.0).to(
                tl.float32
            ),
            tl.load(qbase + r_offs[None, :] * stride_qd, mask=qm, other=0.0).to(
                tl.float32
            ),
            cos[None, :],
            sin[None, :],
            neg_first[None, :],
            q_ptr,
        )
        q = tl.where(qm, q, 0.0)
        if TC:
            q_lo = (q * scale).to(kp_ptr.dtype.element_ty)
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

        seq_len = tl.load(lens_ptr + b) + 1
        chunk = tl.cdiv(seq_len, NUM_SPLITS)
        t_start = s * chunk
        t_end = tl.minimum(t_start + chunk, seq_len)

        m_i = tl.full([GP], value=float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([GP], dtype=tl.float32)
        acc = tl.zeros([GP, BLOCK_D], dtype=tl.float32)

        for start in range(t_start, t_end, BLOCK_L):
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
            )
            if TC:
                sc = tl.dot(q_lo, tl.trans(k))
            elif BC:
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
            if TC:
                pv = tl.dot(p.to(v.dtype), v)
            elif BC:
                pv = tl.sum(p[:, :, None] * v.to(tl.float32)[None, :, :], axis=1)
            else:
                pv = tl.dot(p, v.to(tl.float32), input_precision="ieee")
            acc = acc * alpha[:, None] + pv
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        om = g_valid[:, None] & d_valid[None, :]
        if NUM_SPLITS == 1:
            l_safe = tl.where(l_i == 0.0, 1.0, l_i)
            out = acc / l_safe[:, None]
            tl.store(
                out_ptr
                + b * stride_ob
                + heads[:, None] * stride_oh
                + d_offs[None, :] * stride_od,
                out.to(out_ptr.dtype.element_ty),
                mask=om,
            )
        else:
            # the merge kernel's layout: partial (b*H + h)*NUM_SPLITS + s
            part = (b * H + heads) * NUM_SPLITS + s
            tl.store(m_ptr + part, m_i, mask=g_valid)
            tl.store(l_ptr + part, l_i, mask=g_valid)
            tl.store(acc_ptr + part[:, None] * BLOCK_D + d_offs[None, :], acc, mask=om)


def fused_rope_kv_paged_attention(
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
    block_size: int,
    scale: float | None = None,
    block_l: int | None = None,
    num_warps: int = 4,
    num_splits: int | None = None,
    max_len: int | None = None,
    grouped: bool = False,
    tc: bool = False,
    num_stages: int | None = None,
    bcast: bool = False,
) -> torch.Tensor:
    """Rotary + KV write + paged decode attention in one launch (two with
    split-K). grouped=True runs the GQA-grouped kernel (one program per kv
    head, every query head of the group per K/V tile); tc=True (grouped
    only) runs its dots on tensor cores in the pool's dtype. block_l is the
    K/V tile, by default 256 per-head and GQA_BLOCK_L grouped; num_stages
    left None keeps Triton's default. bcast=True (grouped only, not with
    tc) runs the grouped kernel's products as broadcast multiplies in place
    of dots; nothing serves it, bench.fused_attn_bench times it (gb_).

    q [B, H, D], k and v [B, H_kv, D]: this step's projections, before
    rotary. cos, sin [B, D] (the model's rotary embedding at each row's
    position). k_pool, v_pool flat [n_slots, H_kv, D]; block_tables [B, w];
    lens [B] lengths BEFORE this token; slots [B] where each row's token
    lands. Writes rotated k and v into the pools and returns attention over
    lens + 1 tokens, [B, H, D] in q's dtype. max_len (length after this
    token) only sizes the split policy, as in paged_decode_attention."""
    global FUSED_CALLS, LAST_KERNEL
    LAST_KERNEL = None  # a path that returns without launching leaves none
    if not HAS_TRITON:
        raise RuntimeError("triton is not available on this machine")
    if (
        q.device.type == "cuda"
        and q.device.index is not None
        and q.device.index != torch.cuda.current_device()
    ):
        with torch.cuda.device(q.device):
            return fused_rope_kv_paged_attention(
                q, k, v, cos, sin, k_pool, v_pool, block_tables, lens, slots,
                block_size, scale, block_l, num_warps, num_splits, max_len,
                grouped, tc, num_stages, bcast,
            )  # fmt: skip
    B, H, D = q.shape
    Hkv = k_pool.shape[1]
    assert H % Hkv == 0 and D % 2 == 0
    assert grouped or not tc, "tc is the grouped kernel's option"
    assert (grouped and not tc) or not bcast, "bcast is the grouped fp32 kernel's"
    if block_l is None:
        block_l = GQA_BLOCK_L if grouped else 256
    assert block_l % block_size == 0, "BLOCK_L must be a multiple of block_size"
    if scale is None:
        scale = D**-0.5
    out = torch.empty_like(q)
    if pat.FORCE_NUM_SPLITS is not None:
        S = pat.FORCE_NUM_SPLITS
    elif num_splits is not None:
        S = num_splits
    else:
        T_est = max_len if max_len is not None else int(lens.max()) + 1
        S = pat._auto_splits(B, Hkv if grouped else H, T_est, block_l)
    BD = triton.next_power_of_2(D)
    if S > 1:
        m_part = torch.empty(B * H * S, device=q.device, dtype=torch.float32)
        l_part = torch.empty(B * H * S, device=q.device, dtype=torch.float32)
        acc_part = torch.empty(B * H * S, BD, device=q.device, dtype=torch.float32)
    else:
        m_part = l_part = acc_part = out  # dummies, never touched
    kern = _fused_rope_kv_attn_gqa_kernel if grouped else _fused_rope_kv_attn_kernel
    extra = {}
    if grouped:
        gp = triton.next_power_of_2(H // Hkv)
        extra = {
            "HKV": Hkv,
            "GP": gp if bcast else max(16, gp),
            "TC": tc,
            "BC": bcast,
        }
    if num_stages is not None:
        extra["num_stages"] = num_stages
    LAST_KERNEL = kern[((B * Hkv if grouped else B * H) * S,)](
        q, k, v, cos, sin, k_pool, v_pool, block_tables, lens, slots,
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
        GROUP=H // Hkv,
        BS=block_size,
        NUM_SPLITS=S,
        BLOCK_L=block_l,
        BLOCK_D=BD,
        num_warps=num_warps,
        **extra,
    )  # fmt: skip
    FUSED_CALLS += 1
    if S > 1:
        return pat._merge_on_device(m_part, l_part, acc_part, out, B, H, D, S, BD)
    return out


# ---------------------------------------------------------------------------
# torch paths: the unfused math, for references and the no-Triton fallback
# ---------------------------------------------------------------------------
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def torch_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """transformers' apply_rotary_pos_emb for one tensor: x [B, n, D],
    cos/sin [B, D], in x's dtype with eager's op order."""
    c, s = cos[:, None, :], sin[:, None, :]
    return (x * c) + (rotate_half(x) * s)


def unfused_rope_kv(q, k, v, cos, sin, k_pool, v_pool, slots):
    """The flag-off path's work before attention: rotary on q and k, the KV
    write (index_copy_ into the pool). Returns the rotated q."""
    qr, kr = torch_rope(q, cos, sin), torch_rope(k, cos, sin)
    k_pool.index_copy_(0, slots, kr)
    v_pool.index_copy_(0, slots, v)
    return qr


def reference_fused_rope_kv_attention(
    q, k, v, cos, sin, k_pool, v_pool, block_tables, lens, slots, block_size, scale=None
):
    """Pure-torch reference of the fused op: torch rotary, index_copy_ into
    the pools (in place, like the kernel), then the tiled torch mirror of
    the paged kernel over lens + 1 tokens. Slow; for correctness checks."""
    qr = unfused_rope_kv(q, k, v, cos, sin, k_pool, v_pool, slots)
    return pat.reference_paged_decode_attention(
        qr, k_pool, v_pool, block_tables, lens + 1, block_size, scale=scale
    )


# ---------------------------------------------------------------------------
# model integration: replace eligible attention modules' forward
# ---------------------------------------------------------------------------
def served_kernel_args(H: int, Hkv: int) -> dict:
    """The kernel options the flags select for a model with H query heads
    and Hkv kv heads: the served decode step and warm_fused_kernels both
    launch with these."""
    if FUSED_TC and H > Hkv:
        return {
            "grouped": True,
            "tc": True,
            "block_l": TC_BLOCK_L,
            "num_warps": TC_WARPS,
        }
    return {"grouped": FUSED_GROUPED}


def _on_triton(q) -> bool:
    return HAS_TRITON and q.is_cuda


@torch.compiler.disable
def _paged_block(mod, q, k, v, cos, sin, cache):
    """Everything between the projections and o_proj. Kept out of dynamo
    (the compiled graph engine): a cache object and a custom launch, the
    same break the unfused path takes at cache.update."""
    kf, vf, tables, lens, slots, bs, max_len = cache.fused_args(mod.layer_idx)
    if _on_triton(q):
        return fused_rope_kv_paged_attention(
            q, k, v, cos, sin, kf, vf, tables, lens, slots, bs,
            scale=mod.scaling, max_len=max_len,
            **served_kernel_args(q.shape[1], kf.shape[1]),
        )  # fmt: skip
    # CPU: the unfused math through the same plumbing, so CI pins the
    # module swap, the shapes and the cache arguments
    global FALLBACK_CALLS
    FALLBACK_CALLS += 1

    qr = unfused_rope_kv(q, k, v, cos, sin, kf, vf, slots)
    h = PagedKV(kf, vf, tables, lens + 1, bs, max_len)
    out = gather_sdpa_fallback(qr[:, :, None, :], h, scale=mod.scaling)
    return out[:, :, 0, :]


def fused_attention_forward(
    self,
    hidden_states,
    position_embeddings=None,
    attention_mask=None,
    cache=None,
    past_key_values=None,
    **kwargs,
):
    """Drop-in for Qwen2Attention.forward (and the Llama/Mistral twins). A
    single-token decode step over a NanoPagedCache takes the fused block;
    every other call (prefill, other caches, MPS) runs the class forward."""
    c = cache if cache is not None else past_key_values
    B, q_len = hidden_states.shape[0], hidden_states.shape[1]
    if (
        q_len != 1
        or not isinstance(c, NanoPagedCache)
        or hidden_states.device.type == "mps"
        or position_embeddings is None
    ):
        return type(self).forward(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=c,
            **kwargs,
        )
    D = self.head_dim
    q = self.q_proj(hidden_states).view(B, -1, D)
    k = self.k_proj(hidden_states).view(B, -1, D)
    v = self.v_proj(hidden_states).view(B, -1, D)
    cos, sin = position_embeddings
    out = _paged_block(self, q, k, v, cos[:, 0, :], sin[:, 0, :], c)
    return self.o_proj(out.reshape(B, 1, -1)), None


def _attention_modules(model):
    for mod in model.modules():
        if type(mod).__name__ in ELIGIBLE and getattr(mod, "sliding_window", None) in (
            None,
            0,
        ):
            yield mod


def _device_type(model) -> str | None:
    try:
        return next(model.parameters()).device.type
    except (AttributeError, StopIteration):
        return None


def engine_default(runner) -> bool:
    """Whether a paged fused engine turns the launch on for this ModelRunner
    when NANOSERVE_FUSED_ATTN is unset: one device, CUDA, Triton installed;
    the per-head kernel (bit-exact against the unfused path). Off the GPU
    the forward would only run the same math by another route, so it stays
    out. So does every runner no GPU run has served the launch on:

    - tensor parallel: the other ranks swap attention by the variable alone
      (tensor_parallel.worker_loop), and every rank has to run the same step;
    - a pipeline-sharded model (device="pipeline"): the layers sit on
      several cards, behind accelerate's hooks;
    - LoRA adapters loaded (runner.lora, set before the engine is built).

    The variable set to anything, the empty string included, is not unset:
    it then decides, and only 1, 2 and 3 turn the launch on."""
    return bool(
        FUSED_UNSET
        and HAS_TRITON
        and getattr(runner, "tp", None) is None
        and not getattr(runner, "pipeline", False)
        and getattr(runner, "lora", None) is None
        and _device_type(getattr(runner, "model", None)) == "cuda"
    )


def engine_flag(runner) -> str:
    """The NANOSERVE_FUSED_ATTN value a paged fused engine runs this
    ModelRunner with: the variable when it is set, else the engine's own
    default."""
    if FUSED_UNSET:
        return "1" if engine_default(runner) else "0"
    return _FLAG


def _is_fused(mod) -> bool:
    fwd = mod.__dict__.get("forward")
    return getattr(fwd, "__func__", None) is fused_attention_forward


def installed(model) -> bool:
    """Whether any attention module of the model runs the fused forward."""
    return any(_is_fused(mod) for mod in _attention_modules(model))


def served_flag(model) -> str:
    """The NANOSERVE_FUSED_ATTN value the model is serving with: "0" when no
    module runs the fused forward, else the kernel in use."""
    if not installed(model):
        return "0"
    return "3" if FUSED_TC else "2" if FUSED_GROUPED else "1"


def install_fused_attention(model) -> int:
    """Swap fused_attention_forward onto every eligible attention module.
    Returns how many were swapped."""
    n = 0
    for mod in _attention_modules(model):
        mod.forward = types.MethodType(fused_attention_forward, mod)
        n += 1
    return n


def uninstall_fused_attention(model) -> None:
    for mod in _attention_modules(model):
        if _is_fused(mod):
            del mod.__dict__["forward"]


def warm_fused_kernels(model, block_size: int = 16) -> None:
    """Compile the fused kernel's split specializations before serving
    (NUM_SPLITS is a constexpr), like warm_decode_kernels does for the
    unfused kernel."""
    try:
        p = next(model.parameters())
    except StopIteration:
        return
    if p.device.type != "cuda" or not HAS_TRITON:
        return
    cfg = model.config
    H = cfg.num_attention_heads
    KV = getattr(cfg, "num_key_value_heads", None) or H
    D = getattr(cfg, "head_dim", None) or cfg.hidden_size // H
    dev, dt = p.device, p.dtype
    T = 2 * block_size
    nb = T // block_size + 1
    q = torch.zeros(1, H, D, device=dev, dtype=dt)
    k = torch.zeros(1, KV, D, device=dev, dtype=dt)
    cs = torch.zeros(1, D, device=dev, dtype=dt)
    pool = torch.zeros(nb * block_size, KV, D, device=dev, dtype=dt)
    vpool = torch.zeros_like(pool)
    tables = torch.arange(nb, device=dev, dtype=torch.long).unsqueeze(0)
    lens = torch.tensor([T - 1], device=dev, dtype=torch.long)
    slots = torch.tensor([T - 1], device=dev, dtype=torch.long)
    global WARM_CALLS
    before = FUSED_CALLS
    for s in (1, 2, 4, 8):
        fused_rope_kv_paged_attention(
            q, k, k, cs, cs, pool, vpool, tables, lens, slots, block_size,
            num_splits=s, max_len=T, **served_kernel_args(H, KV),
        )  # fmt: skip
    WARM_CALLS += FUSED_CALLS - before
    torch.cuda.synchronize()
