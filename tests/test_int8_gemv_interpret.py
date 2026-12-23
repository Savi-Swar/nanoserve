"""The int8 decode GEMV (server/kernels/int8_gemv.py) runs through Triton's
CPU interpreter (TRITON_INTERPRET=1) against the exact fp64 result and
against torch's aten._weight_int8pack_mm, so the kernel is checked on a
machine without a GPU, before any GPU time is spent on it. Triton installs
on Linux only: CI runs this, a Mac skips it.

The cases: every projection shape of Qwen/Qwen2.5-1.5B-Instruct's decoder
blocks (q and o 1536x1536, k and v 256x1536 with q, k and v biased, gate
and up 8960x1536, down 1536x8960) at 1 and 8 rows, and odd shapes (N and K
not multiples of any block, K not a multiple of 16, one output column, 16
rows, the most the kernel takes), at the default config and at split-K configs whose splits end
inside a block.

What makes each part of the kernel observable:
- the int8 weight ends at the last byte before a page with no access, so a
  weight load past its last row or past K on its last row (masks whose
  removal changes no stored value: the extra products meet a masked-off 0
  input or land in columns that are not stored) kills the process;
- x is a view into a wider buffer whose extra columns are NaN, so a load
  past K that is not masked turns the row's outputs into NaN (an fp16 NaN
  times a masked-off 0 weight is NaN);
- y is written into a view of a larger buffer filled with a sentinel, so a
  store past M rows or N columns changes the sentinel;
- the tolerance is the kernel's worst-case rounding bound for its
  config (int8_gemv.tolerance with cfg: fp32 sums of BLOCK_K products,
  steps and splits added one at a time), so a dropped K block, a wrong
  scale, or a wrong split offset is outside it. Against torch the bound is
  the kernel's plus torch's (a sum over K in any order).

torch's CPU int8pack_mm is not a reference for every shape: with K not a
multiple of 16 its output is wrong (a relative error of 0.1 to 0.3 at K =
100; NaN in fp32), so the comparison with torch covers the shapes whose K
is a multiple of 16, which are all of the model's. The CUDA test
(tests/test_int8_gemv.py) compares against torch's CUDA kernel on every
shape.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("triton") is None, reason="Triton installs on Linux only"
)

# Qwen2.5-1.5B: hidden 1536, 12 query heads and 2 kv heads of 128, MLP 8960
MODEL_SHAPES = [
    # (name, N, K, bias)
    ("q", 1536, 1536, True),
    ("k", 256, 1536, True),
    ("v", 256, 1536, True),
    ("o", 1536, 1536, False),
    ("gate", 8960, 1536, False),
    ("up", 8960, 1536, False),
    ("down", 1536, 8960, False),
]
SPLIT = {"block_n": 32, "block_k": 64, "split_k": 3, "num_warps": 4}
CASES = [(f"{n}-M{m}", m, N, K, b, None) for n, N, K, b in MODEL_SHAPES for m in (1, 8)]
CASES += [
    # odd shapes: (name, M, N, K, bias, cfg)
    ("odd-37x100", 3, 37, 100, True, None),
    ("odd-129x257", 5, 129, 257, False, None),
    ("odd-1x31", 1, 1, 31, True, None),
    ("odd-300x1000-M16", 16, 300, 1000, True, None),
    ("split-37x100", 3, 37, 100, True, SPLIT),
    ("split-129x257", 8, 129, 257, True, SPLIT),
    ("split-down-M8", 8, 1536, 8960, False, {**SPLIT, "block_k": 128}),
    ("split2-o-M1", 1, 1536, 1536, False, {**SPLIT, "split_k": 2, "block_k": 256}),
]

CHILD = r"""
import ctypes, json, mmap, os, sys, zlib
os.environ["TRITON_INTERPRET"] = "1"
import torch
from server.kernels import int8_gemv as ig

PAGE = mmap.PAGESIZE
libc = ctypes.CDLL(None, use_errno=True)
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
KEEP = []


def guarded(src):
    # a copy of int8 src ending at the last byte before a PROT_NONE page, so
    # a read past its end faults (the process dies with SIGSEGV)
    n = src.numel()
    pages = -(-n // PAGE)
    m = mmap.mmap(-1, (pages + 1) * PAGE)
    buf = (ctypes.c_char * len(m)).from_buffer(m)
    assert libc.mprotect(ctypes.addressof(buf) + pages * PAGE, PAGE, 0) == 0
    t = torch.frombuffer(m, dtype=torch.int8, count=n, offset=pages * PAGE - n)
    t = t.view(src.shape)
    t.copy_(src)
    KEEP.append((m, buf))
    return t


cases = json.loads(sys.argv[1])
SENT = 7.0
out = {}
for name, M, N, K, has_bias, cfg in cases:
    g = torch.Generator().manual_seed(zlib.crc32(name.encode()))
    xw = torch.full((M, K + 9), float("nan"), dtype=torch.float16)
    xw[:, :K] = torch.randn(M, K, generator=g).half()
    x = xw[:, :K]
    q = guarded(torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8))
    scale = (torch.rand(N, generator=g) * 0.02 + 1e-3).half()
    bias = (torch.randn(N, generator=g) * 0.1).half() if has_bias else None
    yw = torch.full((M + 2, N + 5), SENT, dtype=torch.float16)
    y = yw[:M, :N]
    calls = ig.KERNEL_CALLS
    cfg = cfg or ig.default_cfg(M)
    ig.int8_gemv(x, q, scale, bias, cfg, out=y)
    assert ig.KERNEL_CALLS == calls + 1, name
    pad = torch.ones_like(yw, dtype=torch.bool)
    pad[:M, :N] = False
    assert bool((yw[pad] == SENT).all()), f"{name}: wrote outside the output"
    ref = ig.reference(x, q, scale, bias)
    tol = ig.tolerance(x, q, scale, bias, cfg)
    tol_seq = ig.tolerance(x, q, scale, bias)  # torch's: a sum over K, any order
    err = (y.double() - ref).abs()
    assert bool(torch.isfinite(y).all()), f"{name}: non-finite output"
    r = {"max_err": float(err.max()), "worst_err_over_tol": float((err / tol).max()),
         "max_ref": float(ref.abs().max())}
    assert r["worst_err_over_tol"] <= 1.0, (name, r)
    if K % 16 == 0:
        t = torch.ops.aten._weight_int8pack_mm(x.contiguous(), q, scale).double()
        if bias is not None:
            t = t + bias.double()
        r["torch_err_over_tol"] = float(((t - ref).abs() / tol).max())
        r["vs_torch_over_tol"] = float(((y.double() - t).abs() / (tol + tol_seq)).max())
        assert r["vs_torch_over_tol"] <= 1.0, (name, r)
    out[name] = r
print("RESULT " + json.dumps(out, sort_keys=True))
print("interp ok")
"""


def run_child(cases) -> dict:
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    r = subprocess.run(
        [sys.executable, "-c", CHILD, json.dumps(cases)],
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stderr[-4000:]
    assert "interp ok" in r.stdout
    line = next(x for x in r.stdout.splitlines() if x.startswith("RESULT "))
    return json.loads(line[len("RESULT ") :])


def test_the_kernel_matches_the_exact_result_and_torch_in_the_interpreter():
    got = run_child(CASES)
    assert sorted(got) == sorted(c[0] for c in CASES)
    # every model shape was also compared with torch's int8pack_mm
    for name, *_ in CASES:
        if not name.startswith(("odd", "split-37", "split-129")):
            assert "vs_torch_over_tol" in got[name], name
    print(json.dumps(got, indent=1, sort_keys=True))


def test_the_bench_runs_end_to_end_in_the_interpreter(tmp_path):
    """The T4 profile's bench (bench/int8_gemv_bench.py), every part of it
    but the CUDA timing: its compile children (the real ones, each under its
    timeout), the tuning, the three arms, the numerics check and the table,
    on CPU through the interpreter. The profile has no third try
    (docs/int8_gemv_t4.md), so its harness runs here first."""
    shapes = [
        {"name": "qkv", "N": 48, "K": 128, "bias": True, "count": 3},
        {"name": "down", "N": 64, "K": 256, "bias": False, "count": 1},
    ]
    sj = tmp_path / "shapes.json"
    sj.write_text(json.dumps(shapes))
    out, table = tmp_path / "bench.json", tmp_path / "table.json"
    env = {**os.environ, "TRITON_INTERPRET": "1", "INT8_GEMV_DEVICE": "cpu"}
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "bench.int8_gemv_bench",
            "--shapes-json",
            str(sj),
            "--rows",
            "1",
            "4",
            "--repeats",
            "2",
            "--quick",
            "--compile-timeout",
            "120",
            "--compile-workers",
            "2",
            "--deadline",
            "600",
            "--out",
            str(out),
            "--table",
            str(table),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
        cwd=ROOT,
    )
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-3000:])
    d = json.loads(out.read_text())
    assert d["complete"] is True and d["device"] == "cpu"
    comp = d["compile"]
    assert comp["jobs"] == len(comp["done"]) > 0
    assert all("seconds" in v for v in comp["done"].values()), comp
    assert not comp["timeouts"] and not comp["errors"]
    assert [(x["shape"], x["M"]) for x in d["rows"]] == [
        ("qkv", 1),
        ("down", 1),
        ("qkv", 4),
        ("down", 4),
    ]
    for row in d["rows"]:
        assert row["best_cfg"] is not None and row["n_failed"] == 0
        assert set(row["ms"]) == {"fp16", "aten", "kernel"}
        assert row["numerics"]["ok"], row["numerics"]
    t = json.loads(table.read_text())
    assert len(t["entries"]) == 4
    assert set(d["step_ms"]) == {"1", "4"}
