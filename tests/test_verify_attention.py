"""Verify attention (server/kernels/verify_attention_triton.py) computes, for
every virtual row, the same attention as the per-row paged kernel. The CPU
tests check the algorithm through its torch mirror against the per-row
reference; the CUDA tests check the Triton kernel against both."""

from __future__ import annotations

import random

import pytest
import torch

from server.kernels import paged_attention_triton as pat
from server.kernels import verify_attention_triton as vat


def _layout(seed: int, n_src: int, bs: int, H: int, Hkv: int, D: int, pad: int = 0):
    """A pool, block tables and the virtual rows of n_src sequences with
    random lengths and drafts (0..8 tokens), as spec_graph builds them, plus
    `pad` trailing pad rows (length 1 on a scratch block, their own
    segments)."""
    g = torch.Generator().manual_seed(seed)
    rnd = random.Random(seed)
    n_blocks = 64
    k_pool = torch.randn(n_blocks * bs, Hkv, D, generator=g)
    v_pool = torch.randn(n_blocks * bs, Hkv, D, generator=g)
    free = list(range(1, n_blocks))
    rnd.shuffle(free)
    width = 12
    tables, lens, src = [], [], []
    for i in range(n_src):
        ctx = rnd.randint(1, 120)
        draft = rnd.randint(0, 8)
        need = (ctx + draft + bs) // bs + 1
        blocks = [free.pop() for _ in range(need)]
        row = blocks + [0] * (width - len(blocks))
        for q in range(1 + draft):
            tables.append(row)
            lens.append(ctx + q + 1)  # the row's own token included
            src.append(i)
    for j in range(pad):
        tables.append([0] * width)
        lens.append(1)
        src.append(n_src + j)
    R = len(src)
    q = torch.randn(R, H, D, generator=g)
    return (
        q,
        k_pool,
        v_pool,
        torch.tensor(tables),
        torch.tensor(lens),
        torch.tensor(vat.segments(src)),
        src,
    )


def test_segments_marks_each_run_at_its_first_row():
    assert vat.segments([0, 0, 0, 1, 2, 2]) == [3, 0, 0, 1, 2, 0]
    assert vat.segments([]) == []
    assert vat.segments([5]) == [1]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("bs", [16, 32])
def test_reference_matches_the_per_row_paged_reference(seed, bs):
    q, kp, vp, tbl, lens, cnt, _ = _layout(
        seed, n_src=4, bs=bs, H=12, Hkv=2, D=64, pad=3
    )
    got = vat.reference_verify_attention(q, kp, vp, tbl, lens, cnt, bs)
    want = pat.reference_paged_decode_attention(q, kp, vp, tbl, lens, bs)
    assert not torch.isnan(got).any(), "a (row, head) was never written"
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_a_wrong_segment_count_is_caught():
    """Counts that split one sequence's rows still give right answers (each
    sub-segment uses its own first row's table); counts that leave a row
    uncovered leave NaN, which the test above would flag."""
    q, kp, vp, tbl, lens, cnt, _ = _layout(1, n_src=2, bs=16, H=4, Hkv=2, D=32)
    split = torch.ones_like(cnt)  # every row its own segment
    torch.testing.assert_close(
        vat.reference_verify_attention(q, kp, vp, tbl, lens, split, 16),
        pat.reference_paged_decode_attention(q, kp, vp, tbl, lens, 16),
        rtol=1e-5,
        atol=1e-5,
    )
    hole = cnt.clone()
    first = int(torch.nonzero(cnt > 1)[0])
    hole[first] = cnt[first] - 1
    out = vat.reference_verify_attention(q, kp, vp, tbl, lens, hole, 16)
    assert torch.isnan(out).any()


def test_launcher_refuses_without_triton(monkeypatch):
    monkeypatch.setattr(vat, "HAS_TRITON", False)
    q, kp, vp, tbl, lens, cnt, _ = _layout(0, n_src=1, bs=16, H=2, Hkv=1, D=16)
    with pytest.raises(RuntimeError):
        vat.paged_verify_attention(q, kp, vp, tbl, lens, cnt, 16)


cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and vat.HAS_TRITON), reason="needs CUDA + triton"
)


@cuda
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("n_src", [1, 4])
def test_kernel_matches_the_per_row_kernel(seed, n_src):
    q, kp, vp, tbl, lens, cnt, _ = _layout(
        seed, n_src, bs=16, H=12, Hkv=2, D=128, pad=2
    )
    dev = torch.device("cuda")
    vat.pick_config(12, 2, 128, 16, dev, torch.float16)
    args = [x.to(dev) for x in (q.half(), kp.half(), vp.half(), tbl, lens)]
    got = vat.paged_verify_attention(*args, cnt.to(dev), 16)
    prev = pat.FORCE_NUM_SPLITS
    pat.FORCE_NUM_SPLITS = 1
    try:
        want = pat.paged_decode_attention(*args, 16)
    finally:
        pat.FORCE_NUM_SPLITS = prev
    ref = vat.reference_verify_attention(
        *(x.float() for x in (q.half(), kp.half(), vp.half())), tbl, lens, cnt, 16
    )
    torch.testing.assert_close(
        got.float().cpu(), want.float().cpu(), rtol=2e-3, atol=2e-3
    )
    torch.testing.assert_close(got.float().cpu(), ref, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("B,rows", [(1, 5), (3, 9)])
def test_bench_shapes_and_sdpa_baseline_match_the_reference(B, rows):
    """bench/verify_attn_bench.py's layout is a valid verify step, and its
    SDPA baseline (pre-gathered K/V, per-row length mask) computes the same
    attention, checked on CPU in fp32."""
    import torch.nn.functional as F

    from bench import verify_attn_bench as vb

    q, kp, vp, tb, lens, cnt = vb.build(B, rows, 40, torch.device("cpu"))
    q, kp, vp = q.float(), kp.float(), vp.float()
    want = pat.reference_paged_decode_attention(q, kp, vp, tb, lens, vb.BS)
    got = vat.reference_verify_attention(q, kp, vp, tb, lens, cnt, vb.BS)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    qd, kd, vd, mask = vb.dense(q, kp, vp, tb, lens, B, rows)
    sd = F.scaled_dot_product_attention(qd, kd, vd, attn_mask=mask)
    sd_rows = sd.permute(0, 2, 1, 3).reshape(B * rows, vb.H, vb.D)
    torch.testing.assert_close(sd_rows, want, rtol=1e-4, atol=1e-4)
