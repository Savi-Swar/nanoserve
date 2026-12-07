"""Verify attention for speculative decoding over the paged pool.

spec_graph verifies a draft as "virtual rows": row i with last token t and
draft d_1..d_k becomes 1+k consecutive decode rows that share row i's block
table, row q attending over len_i + q + 1 tokens (server/spec_graph.py). The
plain paged kernel (paged_attention_triton._paged_decode_attn_kernel) runs one
program per (virtual row, head), so every virtual row of a sequence streams
the same K/V again: up to 9 rows times 6 query heads per KV head on
Qwen2.5-1.5B. On a T4 that made the verify step's attention 5.9 ms at batch 4
against 1.5 ms for a plain step (results/stepprof_t4_stepsplit.json).

Here one program per (segment, head) holds all of a segment's virtual rows as
a [QP, D] query tile and streams the K/V once, with a per-row length mask
(row q sees its own length, so causal attention inside the draft comes from
the lengths alone). The grid stays (rows x heads) so a captured CUDA graph
can replay it for any segment layout: `seg_cnt[r]` is the number of virtual
rows in the segment that starts at row r and 0 for rows inside a segment,
whose programs do no work. Every (row, head) output is written exactly once,
by its segment's program.

The scores are a tl.dot of the stored (fp16) query and keys with fp32
accumulation: each product of two fp16 values is exact in fp32, as in the
plain kernel, which upcasts before multiplying. P.V is an fp32 tl.dot with
IEEE precision, so the probabilities are not rounded to fp16. Only the
summation order differs from the plain kernel.
reference_verify_attention() is the CPU mirror of the algorithm.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # macOS dev box
    HAS_TRITON = False

# virtual rows per segment the kernel can hold: 1 + the longest draft (8)
MAX_SEG = 16

if HAS_TRITON:

    @triton.jit
    def _paged_verify_attn_kernel(
        q_ptr,
        kp_ptr,
        vp_ptr,
        tbl_ptr,
        lens_ptr,
        cnt_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_ks,
        stride_kh,
        stride_kd,
        stride_vs,
        stride_vh,
        stride_vd,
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
        QP: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = pid // H
        h = pid % H
        kvh = h // GROUP

        cnt = tl.load(cnt_ptr + r)
        q_rows = tl.arange(0, QP)
        row_ok = q_rows < cnt
        d_offs = tl.arange(0, BLOCK_D)
        d_ok = d_offs < D
        q = tl.load(
            q_ptr
            + (r + q_rows)[:, None] * stride_qb
            + h * stride_qh
            + d_offs[None, :] * stride_qd,
            mask=row_ok[:, None] & d_ok[None, :],
            other=0.0,
        )  # storage dtype: the score dot multiplies fp16 by fp16 exactly
        row_len = tl.load(lens_ptr + r + q_rows, mask=row_ok, other=0)
        hi = tl.max(row_len, axis=0)  # 0 for a row inside a segment: no work

        m_i = tl.full([QP], value=float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([QP], dtype=tl.float32)
        acc = tl.zeros([QP, BLOCK_D], dtype=tl.float32)

        for start in range(0, hi, BLOCK_L):
            t_offs = start + tl.arange(0, BLOCK_L)
            t_any = t_offs < hi
            blk = tl.load(
                tbl_ptr + r * stride_tb + (t_offs // BS) * stride_tk,
                mask=t_any,
                other=0,
            )
            slot = blk * BS + t_offs % BS
            ld = t_any[:, None] & d_ok[None, :]
            k = tl.load(
                kp_ptr
                + slot[:, None] * stride_ks
                + kvh * stride_kh
                + d_offs[None, :] * stride_kd,
                mask=ld,
                other=0.0,
            )
            s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
            seen = t_offs[None, :] < row_len[:, None]
            s = tl.where(seen, s, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.exp(s - m_safe[:, None])
            alpha = tl.exp(m_i - m_safe)

            v = tl.load(
                vp_ptr
                + slot[:, None] * stride_vs
                + kvh * stride_vh
                + d_offs[None, :] * stride_vd,
                mask=ld,
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        l_safe = tl.where(l_i == 0.0, 1.0, l_i)
        out = acc / l_safe[:, None]
        tl.store(
            out_ptr
            + (r + q_rows)[:, None] * stride_ob
            + h * stride_oh
            + d_offs[None, :] * stride_od,
            out.to(out_ptr.dtype.element_ty),
            mask=row_ok[:, None] & d_ok[None, :],
        )


def paged_verify_attention(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    lens: torch.Tensor,
    seg_cnt: torch.Tensor,
    block_size: int,
    scale: float | None = None,
    block_l: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> torch.Tensor:
    """Attention for R virtual rows over the paged pool.

    q [R, H, D]; k_pool, v_pool flat [n_slots, H_kv, D]; block_tables [R, w]
    (rows of one segment share a table; the kernel reads the segment's first
    row); lens [R] the number of tokens each row attends over; seg_cnt [R]
    the rows in the segment starting at each row, 0 inside a segment, at
    most MAX_SEG."""
    if not HAS_TRITON:
        raise RuntimeError("triton is not available on this machine")
    cfg = _CONFIG or CONFIGS[0]
    cfg = tuple(
        e if e is not None else d for e, d in zip((block_l, num_warps, num_stages), cfg)
    )
    return _launch(
        q, k_pool, v_pool, block_tables, lens, seg_cnt, block_size, scale, *cfg
    )


# (BLOCK_L, num_warps, num_stages) in order of preference; pick_config()
# keeps the first one that compiles and runs on this GPU
CONFIGS = [(32, 4, 2), (32, 4, 1), (16, 4, 1)]
_CONFIG: tuple | None = None


def pick_config(
    heads: int, kv_heads: int, head_dim: int, block_size: int, device, dtype
):
    """Run the kernel once per candidate config on a tiny verify step and keep
    the first that fits the GPU (a T4 has 64 KB of shared memory per SM).
    Called eagerly before graph capture, so the launch inside the captured
    and compiled step has no fallback logic in it."""
    global _CONFIG
    if _CONFIG is not None:
        return _CONFIG
    q = torch.zeros(2, heads, head_dim, device=device, dtype=dtype)
    kp = torch.zeros(4 * block_size, kv_heads, head_dim, device=device, dtype=dtype)
    tbl = torch.tensor([[1, 2], [1, 2]], device=device)
    lens = torch.tensor([3, 4], device=device)
    cnt = torch.tensor([2, 0], device=device)
    err = None
    for cfg in CONFIGS:
        try:
            _launch(q, kp, kp, tbl, lens, cnt, block_size, None, *cfg)
            torch.cuda.synchronize(device)
        except Exception as e:  # noqa: BLE001 - triton's OutOfResources and kin
            err = e
            continue
        _CONFIG = cfg
        return cfg
    raise RuntimeError(f"no verify attention config runs here: {err}")


def _launch(
    q,
    k_pool,
    v_pool,
    block_tables,
    lens,
    seg_cnt,
    block_size,
    scale,
    block_l,
    num_warps,
    num_stages,
):
    R, H, D = q.shape
    Hkv = k_pool.shape[1]
    assert H % Hkv == 0
    assert block_l % block_size == 0 or block_size % block_l == 0
    if scale is None:
        scale = D**-0.5
    out = torch.empty_like(q)
    _paged_verify_attn_kernel[(R * H,)](
        q,
        k_pool,
        v_pool,
        block_tables,
        lens,
        seg_cnt,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        v_pool.stride(0),
        v_pool.stride(1),
        v_pool.stride(2),
        block_tables.stride(0),
        block_tables.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        D,
        scale,
        H=H,
        GROUP=H // Hkv,
        BS=block_size,
        QP=MAX_SEG,
        BLOCK_L=block_l,
        BLOCK_D=triton.next_power_of_2(D),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def segments(src: list[int]) -> list[int]:
    """seg_cnt for a list of virtual-row source ids (rows of one source are
    consecutive): the run length at each run's first row, 0 elsewhere."""
    cnt = [0] * len(src)
    start = 0
    for i in range(1, len(src) + 1):
        if i == len(src) or src[i] != src[start]:
            cnt[start] = i - start
            start = i
    return cnt


def reference_verify_attention(
    q, k_pool, v_pool, block_tables, lens, seg_cnt, block_size, scale=None, block_l=32
):
    """Torch mirror of the kernel: per (segment, head), a [rows, D] query
    tile against K/V tiles read once through the segment's block table,
    online softmax with a per-row length mask. Rows inside a segment are
    written by their segment's program only."""
    R, H, D = q.shape
    Hkv = k_pool.shape[1]
    group = H // Hkv
    if scale is None:
        scale = D**-0.5
    out = torch.full_like(q, float("nan"))
    for r in range(R):
        c = int(seg_cnt[r])
        if c == 0:
            continue
        assert c <= MAX_SEG
        rl = lens[r : r + c].long()
        hi = int(rl.max())
        tbl = block_tables[r].long()
        for h in range(H):
            kvh = h // group
            qt = q[r : r + c, h, :].float()
            m = torch.full((c,), float("-inf"))
            l_ = torch.zeros(c)
            acc = torch.zeros(c, D)
            for start in range(0, hi, block_l):
                t = torch.arange(start, min(start + block_l, hi))
                slot = tbl[t // block_size] * block_size + t % block_size
                k = k_pool[slot, kvh, :].float()
                v = v_pool[slot, kvh, :].float()
                s = (qt @ k.T) * scale
                s = torch.where(t[None, :] < rl[:, None], s, float("-inf"))
                m_new = torch.maximum(m, s.max(dim=1).values)
                m_safe = torch.where(m_new == float("-inf"), 0.0, m_new)
                p = torch.exp(s - m_safe[:, None])
                alpha = torch.exp(m - m_safe)
                acc = acc * alpha[:, None] + p @ v
                l_ = l_ * alpha + p.sum(dim=1)
                m = m_new
            l_safe = torch.where(l_ == 0.0, 1.0, l_)
            out[r : r + c, h, :] = (acc / l_safe[:, None]).to(q.dtype)
    return out
