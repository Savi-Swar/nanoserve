"""The fused decode-attention kernels run through Triton's CPU interpreter
(TRITON_INTERPRET=1) against the torch reference, so every kernel variant
is compiled and checked on a machine without a GPU. Triton installs on
Linux only: CI runs this, a Mac skips it. Timing means nothing here; the
L4 runs measure that."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("triton") is None, reason="Triton installs on Linux only"
)

# the interpreter must be switched on before triton is imported, so the
# kernels run in a child process
CHILD = r"""
import hashlib, json, os, sys
os.environ["TRITON_INTERPRET"] = "1"
import torch
from bench.fused_attn_bench import BS, make_case, reference
from server.kernels import fused_rope_attention as fra

CASES = [
    # (B, H, H_kv, D, lens before the step, shared prefix)
    (3, 14, 2, 64, [0, 15, 37], 0),  # group 7, a one-token row, a block edge
    (2, 28, 4, 128, [33, 70], 32),  # the 7B shape, rows sharing two blocks
    (2, 8, 8, 64, [16, 5], 0),  # MHA: a group of 1 padded to 16 rows
]
# (grouped, tc, block_l, num_warps, splits)
VARIANTS = [
    (False, False, None, 4, 1),
    (False, False, 64, 8, 2),
    (True, False, None, 4, 1),
    (True, True, None, 4, 1),
    (True, True, 32, 4, 2),
    (True, True, 32, 4, 1),
    (True, True, 128, 8, 1),
]
rows = []
for i, (B, h, hkv, d, lens, shared) in enumerate(CASES):
    base = make_case(B, h, hkv, d, lens, "cpu", torch.float16, seed=i, shared=shared)
    ref, ref_c = reference({k: v.clone() for k, v in base.items()})
    for grouped, tc, bl, nw, S in VARIANTS:
        c = {k: v.clone() for k, v in base.items()}
        out = fra.fused_rope_kv_paged_attention(
            c["q"], c["k"], c["v"], c["cos"], c["sin"], c["k_pool"], c["v_pool"],
            c["tables"], c["lens"], c["slots"], BS, block_l=bl, num_warps=nw,
            num_splits=S, grouped=grouped, tc=tc,
        )
        rows.append({
            "case": i, "grouped": grouped, "tc": tc, "block_l": bl, "splits": S,
            "dtype": str(out.dtype), "shape": list(out.shape),
            "max_abs": (out.float() - ref.float()).abs().max().item(),
            "out_hash": hashlib.sha1(out.numpy().tobytes()).hexdigest(),
            "k_pool_exact": bool(torch.equal(c["k_pool"], ref_c["k_pool"])),
            "v_pool_exact": bool(torch.equal(c["v_pool"], ref_c["v_pool"])),
        })
print(json.dumps(rows))
"""


@pytest.fixture(scope="module")
def rows():
    got = subprocess.run(
        [sys.executable, "-c", CHILD],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert got.returncode == 0, got.stderr[-3000:]
    return json.loads(got.stdout.strip().splitlines()[-1])


def test_every_variant_ran_on_every_case(rows):
    assert len(rows) == 3 * 7
    assert {(r["grouped"], r["tc"]) for r in rows} == {
        (False, False), (True, False), (True, True),
    }  # fmt: skip


def test_outputs_match_the_reference(rows):
    for r in rows:
        assert r["dtype"] == "torch.float16"
        # fp32 math stays within the fp16 output's rounding; the tensor-core
        # path also rounds the scaled q and the probabilities to fp16
        tol = 8e-3 if r["tc"] else 4e-3
        assert r["max_abs"] < tol, r


def test_the_kv_write_is_exact_in_every_variant(rows):
    assert all(r["k_pool_exact"] and r["v_pool_exact"] for r in rows)


def test_tc_is_the_grouped_kernels_option():
    from server.kernels import fused_rope_attention as fra

    if not fra.HAS_TRITON:
        pytest.skip("needs triton")
    import torch

    z = torch.zeros(1, 2, 64)
    with pytest.raises(AssertionError, match="grouped kernel's option"):
        fra.fused_rope_kv_paged_attention(
            z, z[:, :1], z[:, :1], z[:, 0], z[:, 0], z[:, :1], z[:, :1],
            torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.long), 16, tc=True,
        )  # fmt: skip


def test_tc_changes_the_arithmetic(rows):
    # the tensor-core path rounds q and p to fp16, so on the same tile and
    # split its output differs from the fp32 grouped kernel's: a launcher
    # that dropped tc would run the fp32 kernel and pass every check above
    def out(case, tc):
        (r,) = [
            r for r in rows
            if r["case"] == case and r["grouped"] and r["tc"] is tc
            and r["block_l"] is None and r["splits"] == 1
        ]  # fmt: skip
        return r["out_hash"]

    assert all(out(i, True) != out(i, False) for i in range(3))


def test_the_tile_reaches_the_grouped_kernel(rows):
    # case 1 has a 71-token row: tiles of 32, 64 (the default) and 128 split
    # it at different points, so the online softmax rescales differently and
    # the outputs differ; a launcher that ignored block_l would give one
    def out(bl):
        (r,) = [
            r for r in rows
            if r["case"] == 1 and r["tc"] and r["block_l"] == bl and r["splits"] == 1
        ]  # fmt: skip
        return r["out_hash"]

    assert len({out(32), out(None), out(128)}) == 3
