"""The Metal paged decode kernel against dense attention over the same KV.

Runs only on Apple Silicon (MPS with torch.mps.compile_shader); CI is Linux,
so this is a local oracle. Covers GQA, lengths that end mid-block, a length
of 1, scattered block ids, head_dim 64 and 128."""

from __future__ import annotations

import pytest
import torch

from server.kernels import paged_attention_metal as pm

pytestmark = pytest.mark.skipif(not pm.available(), reason="needs MPS compile_shader")


def _case(B, H, Hkv, D, BS, lens, seed=0):
    g = torch.Generator().manual_seed(seed)
    maxb = max((n + BS - 1) // BS for n in lens)
    n_blocks = B * maxb + 7
    perm = torch.randperm(n_blocks, generator=g)
    tables = perm[: B * maxb].view(B, maxb).to(torch.int32)
    k = torch.randn(n_blocks * BS, Hkv, D, generator=g).half()
    v = torch.randn(n_blocks * BS, Hkv, D, generator=g).half()
    q = torch.randn(B, H, D, generator=g).half()
    ref = torch.empty(B, H, D)
    for b, n in enumerate(lens):
        slots = torch.tensor([int(tables[b, i // BS]) * BS + i % BS for i in range(n)])
        kb = k[slots].float().repeat_interleave(H // Hkv, dim=1)  # [n, H, D]
        vb = v[slots].float().repeat_interleave(H // Hkv, dim=1)
        s = torch.einsum("hd,nhd->hn", q[b].float(), kb) / D**0.5
        ref[b] = torch.einsum("hn,nhd->hd", s.softmax(-1), vb)
    dev = torch.device("mps")
    out = pm.paged_decode_attention_metal(
        q.to(dev),
        k.to(dev),
        v.to(dev),
        tables.to(dev),
        torch.tensor(lens, dtype=torch.int32, device=dev),
        BS,
    )
    return out.float().cpu(), ref


@pytest.mark.parametrize(
    "B,H,Hkv,D,BS,lens",
    [
        (1, 14, 2, 64, 16, [1]),
        (3, 14, 2, 64, 16, [5, 16, 37]),
        (4, 12, 2, 128, 16, [129, 3, 64, 200]),
        (2, 16, 16, 128, 32, [33, 400]),
    ],
)
def test_metal_matches_dense(B, H, Hkv, D, BS, lens):
    out, ref = _case(B, H, Hkv, D, BS, lens)
    assert torch.isfinite(out).all()
    err = (out - ref).abs().max().item()
    assert err < 2e-2, err
