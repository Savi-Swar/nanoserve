"""Paged decode attention as a Metal kernel (Apple Silicon, MPS).

The Mac counterpart of the Triton kernel: one decode step's attention read
straight from the paged KV pool through the block table, so the gather that
materializes every sequence's whole KV each step never happens.

Layout (same as the Triton path, see paged_runtime.PagedKV):
    q        [B, H, D]        this step's queries (fp16)
    k_flat   [n_slots, Hkv, D] the pool, one row per token slot
    v_flat   [n_slots, Hkv, D]
    tables   [B, max_blocks]  int32 block ids per sequence
    lens     [B]              int32 tokens per sequence, this step's included
    out      [B, H, D]

One threadgroup per (sequence, query head), NSG simdgroups of 32 threads.
Simdgroup s takes tokens s, s + NSG, ...; within it each lane holds D/32
elements of q and of the running output, the q.k dot product is a simd_sum,
and the softmax is the online (running max / running sum) form, so there is
one pass over K and V. The NSG partial (max, sum, acc) triples merge through
threadgroup memory at the end. Accumulation is fp32.

Compiled once per process with torch.mps.compile_shader (torch 2.15).
"""

from __future__ import annotations

import math

import torch

NSG = 4  # simdgroups per threadgroup
MAX_D = 128  # head_dim up to 128 (Qwen2.5: 64 at 0.5B, 128 from 1.5B)

SOURCE = (
    r"""
#include <metal_stdlib>
using namespace metal;

constant constexpr uint NSG = __NSG__;
constant constexpr uint MAX_PER_LANE = __MAX_PER_LANE__;

kernel void paged_decode(
    device half*        out     [[buffer(0)]],
    device const half*  q       [[buffer(1)]],
    device const half*  k_flat  [[buffer(2)]],
    device const half*  v_flat  [[buffer(3)]],
    device const int*   tables  [[buffer(4)]],
    device const int*   lens    [[buffer(5)]],
    constant uint&      H       [[buffer(6)]],
    constant uint&      HKV     [[buffer(7)]],
    constant uint&      D       [[buffer(8)]],
    constant uint&      BS      [[buffer(9)]],
    constant uint&      MAXB    [[buffer(10)]],
    constant float&     scale   [[buffer(11)]],
    uint tg     [[threadgroup_position_in_grid]],
    uint sg     [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]])
{
    const uint b = tg / H;
    const uint h = tg % H;
    const uint kvh = h / (H / HKV);
    const uint per_lane = D / 32;
    const int L = lens[b];

    float qv[MAX_PER_LANE];
    float acc[MAX_PER_LANE];
    const device half* qp = q + (b * H + h) * D;
    for (uint i = 0; i < per_lane; ++i) {
        qv[i] = float(qp[lane + 32 * i]) * scale;
        acc[i] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;

    const device int* tbl = tables + b * MAXB;
    for (int t = int(sg); t < L; t += int(NSG)) {
        const uint slot = uint(tbl[uint(t) / BS]) * BS + uint(t) % BS;
        const device half* kp = k_flat + (slot * HKV + kvh) * D;
        float s = 0.0f;
        for (uint i = 0; i < per_lane; ++i) {
            s += qv[i] * float(kp[lane + 32 * i]);
        }
        s = simd_sum(s);
        const float m_new = max(m, s);
        const float corr = exp(m - m_new);
        const float p = exp(s - m_new);
        l = l * corr + p;
        const device half* vp = v_flat + (slot * HKV + kvh) * D;
        for (uint i = 0; i < per_lane; ++i) {
            acc[i] = acc[i] * corr + p * float(vp[lane + 32 * i]);
        }
        m = m_new;
    }

    // merge the NSG partials
    threadgroup float tm[NSG];
    threadgroup float tl[NSG];
    threadgroup float tacc[NSG * __MAX_D__];
    if (lane == 0) { tm[sg] = m; tl[sg] = l; }
    for (uint i = 0; i < per_lane; ++i) {
        tacc[sg * D + lane + 32 * i] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float gm = -INFINITY;
        for (uint j = 0; j < NSG; ++j) { gm = max(gm, tm[j]); }
        float gl = 0.0f;
        float w[NSG];
        for (uint j = 0; j < NSG; ++j) {
            w[j] = (tm[j] == -INFINITY) ? 0.0f : exp(tm[j] - gm);
            gl += tl[j] * w[j];
        }
        device half* op = out + (b * H + h) * D;
        for (uint i = 0; i < per_lane; ++i) {
            const uint d = lane + 32 * i;
            float o = 0.0f;
            for (uint j = 0; j < NSG; ++j) { o += tacc[j * D + d] * w[j]; }
            op[d] = half(o / gl);
        }
    }
}
""".replace("__NSG__", str(NSG))
    .replace("__MAX_PER_LANE__", str(MAX_D // 32))
    .replace("__MAX_D__", str(MAX_D))
)

_LIB = None
CALLS = 0


def available() -> bool:
    return torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(SOURCE)
    return _LIB


def paged_decode_attention_metal(
    q: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    tables: torch.Tensor,
    lens: torch.Tensor,
    block_size: int,
    scale: float | None = None,
) -> torch.Tensor:
    """q [B, H, D] fp16 on mps -> [B, H, D]. Every length must be >= 1."""
    global CALLS
    B, H, D = q.shape
    Hkv = k_flat.shape[1]
    if D % 32 or D > MAX_D:
        raise ValueError(f"head_dim {D} unsupported (multiple of 32, <= {MAX_D})")
    if H % Hkv:
        raise ValueError(f"{H} query heads not a multiple of {Hkv} kv heads")
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    out = torch.empty_like(q)
    _lib().paged_decode(
        out,
        q.contiguous(),
        k_flat,
        v_flat,
        tables.to(torch.int32).contiguous(),
        lens.to(torch.int32).contiguous(),
        H,
        Hkv,
        D,
        block_size,
        tables.shape[1],
        float(scale),
        threads=B * H * NSG * 32,
        group_size=NSG * 32,
    )
    CALLS += 1
    return out
