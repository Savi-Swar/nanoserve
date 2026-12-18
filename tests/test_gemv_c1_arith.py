"""docs/gemv_c1.md's addendum: item 5's band by arithmetic, from the
per-shape benchmark's speedups and the 12-04 batch-1 step profile."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
H, INTER, KV, LAYERS = 1536, 8960, 256, 28
UNMERGED = {"q": (H, H), "k": (KV, H), "v": (KV, H), "o": (H, H),
            "gate": (INTER, H), "up": (INTER, H), "down": (H, INTER)}  # fmt: skip
MERGED = {"qkv": (H + 2 * KV, H), "gate_up": (2 * INTER, H), "o": (H, H),
          "down": (H, INTER)}  # fmt: skip


def _j(p):
    return json.loads((ROOT / p).read_text())


def _b1(variant):
    rows = _j("results/stepprof_t4_gemv_small.json")["results"]
    return [r for r in rows if r["B"] == 1 and r["variant"] == variant]


def _gemm(variant):
    return statistics.fmean(r["gemm_ms_per_step"] for r in _b1(variant))


def _lm_head_off():
    """cuBLAS's lm_head in the step: the one GEMV launched once a step."""
    return statistics.fmean(
        k["gpu_ms_per_step"]
        for r in _b1("off")
        for k in r["top_kernels"]
        if k["calls_per_step"] == 1.0 and "gemvx" in k["kernel"]
    )


def _saving(shapes, gemm_ms):
    cells = {
        (e["M"], e["shape"]): e for e in _j("results/gemv_dispatch_t4.json")["entries"]
    }
    lm = _lm_head_off()
    nbytes = {s: n * k * 2 * LAYERS for s, (n, k) in shapes.items()}
    total = sum(nbytes.values())
    out = {}
    for s, b in nbytes.items():
        e = cells[(1, s)]
        out[s] = (
            (gemm_ms - lm) * b / total * (1 - 1 / e["speedup_mean"])
            if e["use"]
            else 0.0
        )
    out["lm_head"] = lm * (1 - 1 / cells[(1, "lm_head")]["speedup_mean"])
    return out


def _bands():
    raw = sum(_saving(UNMERGED, _gemm("off")).values())
    scale = (_gemm("merge") - _gemm("merge_gemv")) / sum(
        _saving(MERGED, _gemm("merge")).values()
    )
    cells = _j("results/ttft_repeat/summary.json")["session"]["cells"]["1"]
    out = {}
    for name, s in (("raw", raw), ("scaled", raw * scale)):
        for o, x in cells.items():
            per = 128 / x["default"]["mean"]
            r = per / (per - 127 * s / 1000)
            out[(name, o)] = (r, r * x["default"]["mean"] / x["vllm"]["mean"], -s)
    return raw, scale, out


def test_the_shares_and_the_saving():
    assert _gemm("off") == pytest.approx(13.59, abs=0.005)
    assert _lm_head_off() == pytest.approx(2.25, abs=0.005)
    s = _saving(UNMERGED, _gemm("off"))
    got = {k: round(v, 2) for k, v in s.items() if v}
    assert got == {"lm_head": 1.21, "gate": 0.72, "up": 0.21, "q": 0.08, "o": 0.07}
    assert sum(s.values()) == pytest.approx(2.28, abs=0.005)
    m = sum(_saving(MERGED, _gemm("merge")).values())
    assert m == pytest.approx(1.74, abs=0.005)
    assert _gemm("merge") - _gemm("merge_gemv") == pytest.approx(1.05, abs=0.005)


def test_the_addendum_table():
    raw, scale, b = _bands()
    assert scale == pytest.approx(0.60, abs=0.005)
    assert raw * scale == pytest.approx(1.37, abs=0.005)
    for o in ("vllm_first", "nanoserve_first"):
        assert round(b[("raw", o)][0], 2) == 1.18
        assert 1.15 <= round(b[("raw", o)][1], 2) <= 1.16
        assert round(b[("scaled", o)][0], 2) == 1.10
        assert round(b[("scaled", o)][1], 2) == 1.08
    lo = min(v[1] for k, v in b.items() if k[0] == "scaled")
    hi = max(v[1] for k, v in b.items() if k[0] == "raw")
    assert (round(lo, 2), round(hi, 2)) == (1.08, 1.16)
    doc = " ".join((ROOT / "docs" / "gemv_c1.md").read_text().split())
    assert "the arithmetic band for item 5 is **1.08 to 1.16** of vLLM" in doc
    assert "item 4 1.10 to 1.18 of the default" in doc


def test_the_pushed_prediction_is_unchanged_above_the_addendum():
    import hashlib

    doc = (ROOT / "docs" / "gemv_c1.md").read_bytes()
    # the pushed doc (0c67b79) is the file's first 6,114 bytes
    assert hashlib.sha256(doc[:6114]).hexdigest()[:16] == "184fd757cdf898b4"
    assert doc[6114:].startswith(b"\n## 2026-12-18: addendum, the band by arithmetic\n")
