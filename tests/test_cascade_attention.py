"""Cascade decode attention (server/kernels/cascade_attention.py).

CPU, always: the torch mirror of the two passes (prefix states per query
and split, their merge, then the row's own tokens) equals the dense
reference over the whole history, and writes the same K/V; the benchmark's
variant names and its shared-length reader.

The kernels themselves are checked in tests/test_cascade_kernel.py, which
needs Triton (Linux only) and a card or the interpreter. Where Triton is
installed and there is no card, the last test here runs that file in a
child with the interpreter on (it must be on before triton is imported):
three of the seven cases in the fast suite, all of them with RUN_SLOW=1.
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys

import pytest
import torch

from bench import fused_attn_bench as fab
from bench.fused_attn_bench import BS, make_case
from server.kernels import cascade_attention as ca
from server.kernels import fused_rope_attention as fra
from server.kernels.paged_attention_triton import HAS_TRITON

ROOT = pathlib.Path(__file__).resolve().parents[1]
T4_SHARED = 65_536
KERNEL_TESTS = ROOT / "tests/test_cascade_kernel.py"

# (B, H, H_kv, D, lens before the step, shared tokens)
CASES = [
    (
        4,
        12,
        2,
        128,
        [330, 395, 320, 400],
        320,
    ),  # the 1.5B shape; one row ends at the prefix
    (3, 12, 2, 128, [40, 33, 32], 32),  # two blocks shared
    (5, 14, 2, 64, [16, 17, 47, 48, 100], 16),  # group 7, head dim 64, one block
    (3, 12, 2, 128, [5, 300, 1000], 0),  # nothing shared
    (2, 8, 8, 128, [700, 2047], 640),  # no grouping
    (6, 28, 4, 128, [352] * 6, 352),  # the 7B shape: 42 queries a KV head
    (1, 12, 2, 128, [333], 320),  # one row: 6 queries in a tile of 16
]
IDS = [f"B{c[0]}H{c[1]}kv{c[2]}D{c[3]}s{c[5]}" for c in CASES]
# the cases the kernel tests run through the interpreter in the fast suite:
# the 1.5B shape with a long prefix, a group of 7 at width 64, nothing
# shared. RUN_SLOW=1 (and a card) runs every case
FAST_CASES = [CASES[0], CASES[2], CASES[3]]


# the tile shapes the micro benchmark times, and two that leave a tile or a
# split part empty
SHAPES = [
    {"mq": 16, "prefix_l": 32, "prefix_splits": 10},
    {"mq": 32, "prefix_l": 32, "prefix_splits": 10},
    {"mq": 64, "prefix_l": 16, "prefix_splits": 20},
    {"mq": 16, "prefix_l": 32, "prefix_splits": 5},
    {"mq": 16, "prefix_l": 16, "prefix_splits": 3},
    {"mq": 32, "prefix_l": 16, "prefix_splits": 1},
    {"mode": "bcast", "mq": 8, "prefix_l": 32, "prefix_splits": 4},
    {"mode": "bcast", "mq": 16, "prefix_l": 16, "prefix_splits": 10},
    {"mode": "bcast", "mq": 2, "prefix_l": 64, "prefix_splits": 1},
]
SHAPE_IDS = [
    f"{s.get('mode', 'dot')}M{s['mq']}L{s['prefix_l']}p{s['prefix_splits']}"
    for s in SHAPES
]
# the grouped kernel without dots: (K/V tile, warps, splits)
GROUPB = [(16, 4, 1), (32, 4, 1), (64, 8, 1), (64, 4, 2)]


def _args(c):
    return (
        c["q"], c["k"], c["v"], c["cos"], c["sin"], c["k_pool"], c["v_pool"],
        c["tables"], c["lens"], c["slots"],
    )  # fmt: skip


def _dense(c):
    c = {k: v.clone().cpu() for k, v in c.items()}
    out = fra.reference_fused_rope_kv_attention(*_args(c), BS)
    return out, c


@pytest.mark.parametrize("case", CASES, ids=IDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("splits,tile", [(10, 32), (3, 16), (1, 64)])
def test_the_mirror_of_the_two_passes_is_dense_attention(case, dtype, splits, tile):
    B, h, hkv, d, lens, shared = case
    base = make_case(B, h, hkv, d, lens, dtype=dtype, seed=11, shared=shared)
    want, ref = _dense(base)
    got_c = {k: v.clone() for k, v in base.items()}
    n = fab.shared_tokens(got_c)
    assert int(n) == shared
    got = ca.reference_cascade_attention(
        *_args(got_c), n, BS, prefix_splits=splits, prefix_l=tile
    )
    tol = 1e-5 if dtype == torch.float32 else 1e-3
    assert (want.float() - got.float()).abs().max().item() < tol
    assert torch.equal(ref["k_pool"], got_c["k_pool"])
    assert torch.equal(ref["v_pool"], got_c["v_pool"])


def test_the_mirror_reads_the_prefix_through_row_0_only():
    """Scramble every other row's leading table entries: the result must not
    move, or the mirror (and the kernel it mirrors) is reading the prefix
    per row."""
    base = make_case(3, 12, 2, 128, [40, 50, 60], seed=5, shared=32)
    n = torch.tensor([32])
    a = {k: v.clone() for k, v in base.items()}
    b = {k: v.clone() for k, v in base.items()}
    b["tables"][1:, :2] = b["tables"][1:, :2].flip(1)
    out_a = ca.reference_cascade_attention(*_args(a), n, BS)
    out_b = ca.reference_cascade_attention(*_args(b), n, BS)
    assert torch.equal(out_a, out_b)
    # and with nothing declared shared the scrambled rows do change
    a2 = {k: v.clone() for k, v in base.items()}
    b2 = {k: v.clone() for k, v in base.items()}
    b2["tables"][1:, :2] = b2["tables"][1:, :2].flip(1)
    zero = torch.tensor([0])
    out_a2 = ca.reference_cascade_attention(*_args(a2), zero, BS)
    out_b2 = ca.reference_cascade_attention(*_args(b2), zero, BS)
    assert torch.equal(out_a2[0], out_b2[0]) and not torch.equal(out_a2[1:], out_b2[1:])


def test_shared_tokens_reads_whole_common_blocks():
    for lens, shared in (([330, 395, 320, 400], 320), ([5, 300, 1000], 0)):
        c = make_case(len(lens), 12, 2, 128, lens, seed=3, shared=shared)
        assert fab.shared_tokens(c).tolist() == [shared]
    # a row that ends inside the common blocks caps the count at its length
    c = make_case(3, 12, 2, 128, [40, 50, 60], seed=3, shared=32)
    c["lens"][0] = 20
    assert fab.shared_tokens(c).tolist() == [16]
    # rows that agree past the declared prefix count as shared too
    c = make_case(2, 12, 2, 128, [40, 50], seed=3, shared=16)
    c["tables"][1, 1] = c["tables"][0, 1]
    assert fab.shared_tokens(c).tolist() == [32]


def test_cascade_variant_names():
    assert fab.parse_cascade("cs_M16_L32_p10_w4") == {
        "mode": "dot",
        "mq": 16,
        "prefix_l": 32,
        "prefix_splits": 10,
        "prefix_warps": 4,
    }
    assert fab.parse_cascade("cl_M64_L32_p5_w8")["mode"] == "low"
    # the broadcast form takes no dot, so a tile may hold fewer than 16 queries
    assert fab.parse_cascade("cb_M8_L16_p4_w8") == {
        "mode": "bcast",
        "mq": 8,
        "prefix_l": 16,
        "prefix_splits": 4,
        "prefix_warps": 8,
    }
    assert set(fab.CASCADE_MODES.values()) == set(ca.MODES)
    for bad in ("cs_M8_L32_p10_w4", "cl_M8_L32_p10_w4", "cb_M12_L32_p4_w4",
                "cs_M16_L24_p10_w4", "cb_M8_L8_p4_w4", "cs_M16_L32_p0_w4",
                "cs_M16_L32_p10_w3", "cx_M16_L32_p10_w4", "ph_L64_w4"):  # fmt: skip
        with pytest.raises(AssertionError):
            fab.parse_cascade(bad)


def test_grouped_broadcast_variant_names():
    assert fab.parse_groupb("gb_L64_w8") == {
        "grouped": True,
        "bcast": True,
        "block_l": 64,
        "num_warps": 8,
    }
    for bad in ("gb_L24_w4", "gb_L8_w4", "gb_L64_w3", "gq_L64_w4", "gb_M8_L64_w4"):
        with pytest.raises(AssertionError):
            fab.parse_groupb(bad)
    # the existing families keep their parser and its keys
    assert "bcast" not in fab.parse_variant("gq_L64_w4")
    with pytest.raises(AssertionError):
        fab.parse_variant("gb_L64_w4")


def test_micro_kinds_takes_every_family_and_refuses_a_bad_name():
    kinds = fab.micro_kinds(
        [4], ("cs_M16_L32_p10_w4", "ph_L64_w4", "gb_L64_w4", "cb_M8_L32_p4_w4")
    )
    assert kinds == (
        "unfused",
        "fused",
        "cs_M16_L32_p10_w4",
        "ph_L64_w4",
        "gb_L64_w4",
        "cb_M8_L32_p4_w4",
        "fused_gqa",
        "attn_only",
    )
    for bad in ("cs_M8_L32_p10_w4", "gb_L24_w4", "zz_L64_w4"):
        with pytest.raises(AssertionError):
            fab.micro_kinds([4], (bad,))


def test_fused_passes_bcast_only_when_asked(monkeypatch):
    seen = []
    monkeypatch.setattr(
        fra, "fused_rope_kv_paged_attention", lambda *a, **kw: seen.append(kw)
    )
    c = make_case(2, 12, 2, 128, [40, 50], seed=1)
    fab.fused(c, 1)
    fab.fused(c, 1, **fab.parse_groupb("gb_L32_w8"))
    assert "bcast" not in seen[0]
    assert seen[1] == {
        "num_splits": 1,
        "grouped": True,
        "num_warps": 8,
        "block_l": 32,
        "tc": False,
        "bcast": True,
    }


def test_dot_tile_bytes_is_q_p_and_v_in_fp32():
    assert ca.dot_tile_bytes(16, 32, 128) == (16 * 128 + 16 * 32 + 32 * 128) * 4
    assert ca.dot_tile_bytes(ca.PREFIX_MQ, ca.PREFIX_L, 128) == 26_624
    # every dot shape the kernel tests run fits a T4
    for sh in SHAPES:
        if sh.get("mode", "dot") == "dot":
            assert ca.dot_tile_bytes(sh["mq"], sh["prefix_l"], 128) <= T4_SHARED, sh
    # a T4 refuses over its limit: session 1 of the prefix profile
    log = (ROOT / "results/prefix_ceiling_t4/s1/session/attn_sweep.log").read_text()
    assert f"shared memory, Required: 73728, Hardware limit: {T4_SHARED}" in log


def test_without_triton_the_launch_refuses():
    if HAS_TRITON:
        pytest.skip("Triton is installed")
    c = make_case(2, 12, 2, 128, [40, 50], seed=1, shared=32)
    with pytest.raises(RuntimeError, match="triton is not available"):
        ca.cascade_fused_attention(*_args(c), torch.tensor([32]), BS)


SLOW = os.environ.get("RUN_SLOW") == "1"
N_KERNEL_TESTS = len(CASES if SLOW else FAST_CASES) * (len(SHAPES) + len(GROUPB)) + 6


@pytest.mark.skipif(
    not HAS_TRITON or torch.cuda.is_available(),
    reason="Triton installs on Linux only; on a card the file runs directly",
)
def test_the_kernel_tests_pass_in_the_interpreter():
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-W", "ignore", "-p", "no:cacheprovider",
         str(KERNEL_TESTS)],
        env=env,
        capture_output=True,
        text=True,
        timeout=2400,
        cwd=ROOT,
    )  # fmt: skip
    assert r.returncode == 0, (r.stdout[-3000:], r.stderr[-2000:])
    last = r.stdout.strip().splitlines()[-1]
    assert "skipped" not in last and "failed" not in last, last
    assert int(re.search(r"(\d+) passed", last).group(1)) == N_KERNEL_TESTS, last
