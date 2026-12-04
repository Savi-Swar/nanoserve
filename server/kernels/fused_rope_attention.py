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
  makes (product rounded, product rounded, sum rounded), so the rotated
  values are bit-identical to the unfused path;
- the program with h % GROUP == 0 (and split 0) stores the rotated k and v
  at the row's write slot, so each (sequence, kv head) is written once;
- runs the same online-softmax loop as paged_decode_attention, except that
  the new token's position takes k/v from registers instead of the pool.
  Other programs of the same kv head may read that slot before its writer
  has stored it; substituting the register copy removes the race without a
  grid-wide barrier, and keeps the arithmetic identical to the unfused
  kernel (same tile, same reduction), which is what lets the fused path stay
  token-exact against it.

Split-K (NUM_SPLITS > 1) writes partials and reuses the existing merge
kernel: two launches. Chunk bounds come from the lens tensor on the device,
so a fixed split count is CUDA-graph safe; the graph engine still pins it to
1 (FORCE_NUM_SPLITS), matching the unfused path.

Behind NANOSERVE_FUSED_ATTN=1 (default off) for A/B runs: use_triton_attention
installs fused_attention_forward on each eligible attention module, and
restore_attention removes it. Without Triton (CPU tests) the same forward
runs a torch path with the unfused math, so the plumbing is tested in CI;
on MPS the module's own forward runs (the Metal kernel path).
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

# read once at import; tests and benches flip the module attribute
FUSED_ATTN = os.environ.get("NANOSERVE_FUSED_ATTN", "0") == "1"

# incremented on every Triton launch, so a test can tell the fused kernel
# actually ran rather than a fallback
FUSED_CALLS = 0
# the no-Triton torch path through the same forward (CPU tests)
FALLBACK_CALLS = 0

# attention classes whose forward is: q/k/v Linear, rotate_half rotary with
# full-width cos/sin, cache.update, attention, o_proj (no q/k norms, no
# partial rotary). Anything else keeps its own forward.
ELIGIBLE = ("Qwen2Attention", "LlamaAttention", "MistralAttention")


if HAS_TRITON:

    @triton.jit
    def _rope(x, xr, cos, sin, sign, like_ptr):
        """q*cos + rotate_half(q)*sin with eager's roundings: each fp16 op
        computes in fp32 and rounds to fp16 (an fp16*fp16 product is exact
        in fp32, so this is one correctly rounded result per op). like_ptr
        only supplies the storage dtype."""
        ty = like_ptr.dtype.element_ty
        a = (x * cos).to(ty).to(tl.float32)
        b = ((xr * sign) * sin).to(ty).to(tl.float32)
        return (a + b).to(ty).to(tl.float32)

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
        sign = tl.where(d_offs < half, -1.0, 1.0)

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
            sign,
            q_ptr,
        )
        krow = k_ptr + b * stride_kb + kvh * stride_kh
        k_new = _rope(
            tl.load(krow + d_offs * stride_kd, mask=d_valid, other=0.0).to(tl.float32),
            tl.load(krow + r_offs * stride_kd, mask=d_valid, other=0.0).to(tl.float32),
            cos,
            sin,
            sign,
            q_ptr,
        )
        v_new = tl.load(
            v_ptr + b * stride_vb + kvh * stride_vh + d_offs * stride_vd,
            mask=d_valid,
            other=0.0,
        ).to(tl.float32)

        old_len = tl.load(lens_ptr + b)
        seq_len = old_len + 1
        if (h % GROUP == 0) & (s == 0):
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

        chunk = tl.cdiv(seq_len, NUM_SPLITS)
        t_start = s * chunk
        t_end = tl.minimum(t_start + chunk, seq_len)

        m_i = tl.full([1], value=float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([1], dtype=tl.float32)
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for start in range(t_start, t_end, BLOCK_L):
            t_offs = start + tl.arange(0, BLOCK_L)
            t_valid = t_offs < t_end
            is_new = (t_offs == old_len)[:, None]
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
            k = tl.where(is_new, k_new[None, :], k)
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
            v = tl.where(is_new, v_new[None, :], v)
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
    block_l: int = 256,
    num_warps: int = 4,
    num_splits: int | None = None,
    max_len: int | None = None,
) -> torch.Tensor:
    """Rotary + KV write + paged decode attention in one launch (two with
    split-K).

    q [B, H, D], k and v [B, H_kv, D]: this step's projections, before
    rotary. cos, sin [B, D] (the model's rotary embedding at each row's
    position). k_pool, v_pool flat [n_slots, H_kv, D]; block_tables [B, w];
    lens [B] lengths BEFORE this token; slots [B] where each row's token
    lands. Writes rotated k and v into the pools and returns attention over
    lens + 1 tokens, [B, H, D] in q's dtype. max_len (length after this
    token) only sizes the split policy, as in paged_decode_attention."""
    global FUSED_CALLS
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
            )  # fmt: skip
    B, H, D = q.shape
    Hkv = k_pool.shape[1]
    assert H % Hkv == 0 and D % 2 == 0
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
        S = pat._auto_splits(B, H, T_est, block_l)
    BD = triton.next_power_of_2(D)
    if S > 1:
        m_part = torch.empty(B * H * S, device=q.device, dtype=torch.float32)
        l_part = torch.empty(B * H * S, device=q.device, dtype=torch.float32)
        acc_part = torch.empty(B * H * S, BD, device=q.device, dtype=torch.float32)
    else:
        m_part = l_part = acc_part = out  # dummies, never touched
    _fused_rope_kv_attn_kernel[(B * H * S,)](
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
@torch.compiler.disable
def _paged_block(mod, q, k, v, cos, sin, cache):
    """Everything between the projections and o_proj. Kept out of dynamo
    (the compiled graph engine): a cache object and a custom launch, the
    same break the unfused path takes at cache.update."""
    kf, vf, tables, lens, slots, bs, max_len = cache.fused_args(mod.layer_idx)
    if HAS_TRITON and q.is_cuda:
        return fused_rope_kv_paged_attention(
            q, k, v, cos, sin, kf, vf, tables, lens, slots, bs,
            scale=mod.scaling, max_len=max_len,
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
        if "forward" in mod.__dict__:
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
    for s in (1, 2, 4, 8):
        fused_rope_kv_paged_attention(
            q, k, k, cs, cs, pool, vpool, tables, lens, slots, block_size,
            num_splits=s, max_len=T,
        )  # fmt: skip
    torch.cuda.synchronize()
