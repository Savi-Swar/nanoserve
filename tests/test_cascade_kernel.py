"""The cascade attention kernels (server/kernels/cascade_attention.py)
against the torch reference: on a CUDA card, or on CPU through Triton's
interpreter (TRITON_INTERPRET=1 set before triton is imported;
tests/test_cascade_attention.py starts that run where there is no card,
on three of the seven cases unless RUN_SLOW=1).
Every test here needs the kernels, so on a card none may skip
(scripts/repro_t4.py's cuda part fails on a skip).

Covered: shared lengths 0, one block and many; rows that end exactly at the
prefix; a last query tile that is not full; split parts left empty; each
tile shape the micro benchmark times, with dots and with broadcast
multiplies; the shared length read from its tensor at every launch; the
prefix read through row 0's table. And the grouped kernel's broadcast form
(fused_rope_attention's bcast), which the same benchmark times.
"""

from __future__ import annotations

import os

import pytest
import torch

from bench import fused_attn_bench as fab
from bench.fused_attn_bench import BS, make_case
from server.kernels import cascade_attention as ca
from server.kernels import fused_rope_attention as fra
from server.kernels.paged_attention_triton import HAS_TRITON
from tests.test_cascade_attention import (
    CASES,
    FAST_CASES,
    GROUPB,
    SHAPE_IDS,
    SHAPES,
    _args,
    _dense,
)

INTERPRET = os.environ.get("TRITON_INTERPRET", "0") == "1"
KERNEL = HAS_TRITON and (torch.cuda.is_available() or INTERPRET)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

pytestmark = pytest.mark.skipif(
    not KERNEL, reason="needs Triton on CUDA, or TRITON_INTERPRET=1"
)
# the reference checks run every case on a card and with RUN_SLOW=1; the
# fast suite's interpreter run takes three (the others are minutes there)
RUN_CASES = (
    CASES
    if torch.cuda.is_available() or os.environ.get("RUN_SLOW") == "1"
    else FAST_CASES
)


def _id(c):
    return f"B{c[0]}H{c[1]}kv{c[2]}D{c[3]}s{c[5]}"


def _run(base, n, **cfg):
    c = {k: v.clone().to(DEV) for k, v in base.items()}
    out = ca.cascade_fused_attention(*_args(c), n.to(DEV), BS, **cfg)
    if DEV == "cuda":
        torch.cuda.synchronize()
    return out.cpu(), {k: v.cpu() for k, v in c.items()}


@pytest.mark.parametrize("case", RUN_CASES, ids=_id)
@pytest.mark.parametrize("shape", SHAPES, ids=SHAPE_IDS)
def test_kernel_matches_the_reference(case, shape):
    B, h, hkv, d, lens, shared = case
    base = make_case(B, h, hkv, d, lens, dtype=torch.float16, seed=21, shared=shared)
    want, ref = _dense(base)
    n = fab.shared_tokens(base)
    assert int(n) == shared
    before = ca.CASCADE_CALLS
    got, c = _run(base, n, **shape)
    assert ca.CASCADE_CALLS == before + 1
    assert got.dtype == base["q"].dtype and got.shape == base["q"].shape
    # the fp16 output's rounding, as bench.fused_attn_bench allows the others
    assert (want.float() - got.float()).abs().max().item() < 4e-3
    assert torch.equal(ref["k_pool"], c["k_pool"])
    assert torch.equal(ref["v_pool"], c["v_pool"])


def test_kernel_low_precision_dots_match_within_their_tolerance():
    B, h, hkv, d, lens, shared = CASES[0]
    base = make_case(B, h, hkv, d, lens, dtype=torch.float16, seed=22, shared=shared)
    want, ref = _dense(base)
    got, c = _run(base, fab.shared_tokens(base), mode="low")
    assert (want.float() - got.float()).abs().max().item() < 8e-3
    assert torch.equal(ref["k_pool"], c["k_pool"])


def test_kernel_shorter_declared_prefix_gives_the_same_attention():
    """The row pass covers whatever the prefix pass does not: declaring 0,
    one block or all 20 as shared is the same attention."""
    B, h, hkv, d, lens, shared = CASES[0]
    base = make_case(B, h, hkv, d, lens, dtype=torch.float16, seed=23, shared=shared)
    want, _ = _dense(base)
    for n in (0, 16, 160, 320):
        got, _ = _run(base, torch.tensor([n]))
        assert (want.float() - got.float()).abs().max().item() < 4e-3, n


def test_kernel_follows_the_shared_tensor_not_a_baked_value():
    """A CUDA graph replays the launch with whatever the tensor holds, so
    the count must be read on the device: change it in place between calls
    on the same tensor object."""
    B, h, hkv, d, lens, shared = CASES[1]
    base = make_case(B, h, hkv, d, lens, dtype=torch.float16, seed=24, shared=shared)
    want, _ = _dense(base)
    n = torch.tensor([shared], device=DEV)
    outs = []
    for value in (shared, 0, 16):
        n.fill_(value)
        c = {k: v.clone().to(DEV) for k, v in base.items()}
        outs.append(ca.cascade_fused_attention(*_args(c), n, BS).cpu())
    for got in outs:
        assert (want.float() - got.float()).abs().max().item() < 4e-3


def test_kernel_prefix_pass_reads_row_0s_table():
    """With the other rows' leading entries scrambled the output is the
    same: the prefix is read once, through row 0."""
    base = make_case(
        3, 12, 2, 128, [40, 50, 60], dtype=torch.float16, seed=25, shared=32
    )
    n = torch.tensor([32])
    a, _ = _run(base, n)
    scr = {k: v.clone() for k, v in base.items()}
    scr["tables"][1:, :2] = scr["tables"][1:, :2].flip(1)
    b, _ = _run(scr, n)
    assert torch.equal(a, b)


@pytest.mark.parametrize("case", RUN_CASES, ids=_id)
@pytest.mark.parametrize("cfg", GROUPB, ids=lambda g: f"L{g[0]}w{g[1]}s{g[2]}")
def test_kernel_grouped_broadcast_matches_the_reference(case, cfg):
    B, h, hkv, d, lens, shared = case
    tile, warps, splits = cfg
    base = make_case(B, h, hkv, d, lens, dtype=torch.float16, seed=31, shared=shared)
    want, ref = _dense(base)
    c = {k: v.clone().to(DEV) for k, v in base.items()}
    before = fra.FUSED_CALLS
    got = fra.fused_rope_kv_paged_attention(
        *_args(c), BS, grouped=True, bcast=True, block_l=tile, num_warps=warps,
        num_splits=splits,
    ).cpu()  # fmt: skip
    assert fra.FUSED_CALLS == before + 1
    assert (want.float() - got.float()).abs().max().item() < 4e-3
    assert torch.equal(ref["k_pool"], c["k_pool"].cpu())
    assert torch.equal(ref["v_pool"], c["v_pool"].cpu())


def test_kernel_bcast_is_the_grouped_fp32_kernels_option():
    c = make_case(1, 12, 2, 128, [40], dtype=torch.float16, seed=1)
    c = {k: v.to(DEV) for k, v in c.items()}
    for kw in ({"bcast": True}, {"grouped": True, "tc": True, "bcast": True}):
        with pytest.raises(AssertionError, match="grouped fp32 kernel"):
            fra.fused_rope_kv_paged_attention(*_args(c), BS, **kw)


def test_kernel_prefix_modes_take_different_paths():
    """A launcher that dropped mode would run one kernel for all three and
    pass every reference check: the dot and broadcast forms sum in another
    order, and the low form rounds q and p to fp16, so their outputs differ
    somewhere on a 320-token prefix."""
    B, h, hkv, d, lens, shared = CASES[0]
    base = make_case(B, h, hkv, d, lens, dtype=torch.float16, seed=33, shared=shared)
    n = fab.shared_tokens(base)
    outs = {m: _run(base, n, mode=m, mq=16)[0] for m in ca.MODES}
    assert not torch.equal(outs["dot"], outs["low"])
    with pytest.raises(AssertionError):
        _run(base, n, mode="tensor")
    with pytest.raises(AssertionError, match="16 up for a dot"):
        _run(base, n, mode="dot", mq=8)
