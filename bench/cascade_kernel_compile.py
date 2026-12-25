"""Compile every candidate of the T4 cascade-kernel session for the T4's
target without a GPU, and record the shared memory each kernel needs
(docs/cascade_kernel_t4.md). A launch on a card refuses a kernel whose need
is over the card's limit, 65,536 bytes a program on a T4; session 1 of the
prefix profile died on one such variant. Triton installs on Linux only.

    python -m bench.cascade_kernel_compile --out results/cascade_kernel_t4/compile_sm75.json

Exits 1 if a candidate does not compile or needs more than the limit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from bench import fused_attn_bench as fab
from bench.cascade_kernel_summary import CANDIDATES

ROOT = Path(__file__).resolve().parents[1]
CAPABILITY = 75  # a T4
LIMIT = 65_536  # bytes of shared memory a program may use on a T4
SHAPE = (12, 2, 128)  # Qwen2.5-1.5B: query heads, KV heads, head width
# the files that hold the kernels: a change to either makes the record stale
SOURCES = (
    "server/kernels/cascade_attention.py",
    "server/kernels/fused_rope_attention.py",
)


def source_hashes() -> dict:
    return {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in SOURCES}


def probe(kinds=CANDIDATES) -> dict:
    import triton

    shared, seconds, errors = {}, {}, {}
    for kind in kinds:
        t0 = time.time()
        try:
            shared[kind] = fab.compile_candidate(kind, CAPABILITY, SHAPE)
        except Exception as ex:  # noqa: BLE001
            errors[kind] = f"{type(ex).__name__}: {ex}"[:400]
        seconds[kind] = round(time.time() - t0, 1)
        print(kind, shared.get(kind) or errors[kind], seconds[kind], flush=True)
    return {
        "triton": triton.__version__,
        "capability": CAPABILITY,
        "limit": LIMIT,
        "shape": list(SHAPE),
        "sources": source_hashes(),
        "shared_bytes": shared,
        "errors": errors,
        "compile_seconds": seconds,
    }


def fits(rec: dict) -> bool:
    """Every candidate compiled and every kernel of it is within the limit."""
    return (
        not rec.get("errors")
        and list(rec.get("shared_bytes") or {}) == list(CANDIDATES)
        and all(
            0 <= n <= rec["limit"]
            for per in rec["shared_bytes"].values()
            for n in per.values()
        )
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rec = probe()
    text = json.dumps(rec, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text + "\n")
    print("===COMPILE===\n" + json.dumps(rec, separators=(",", ":")) + "\n===END===")
    return 0 if fits(rec) else 1


if __name__ == "__main__":
    raise SystemExit(main())
