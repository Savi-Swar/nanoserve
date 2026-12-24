"""Score the T4 prefix-attention profile (docs/prefix_ceiling_t4.md, "The
prediction"): how much of the shared-prefix decode step at batch 32 is
attention over the 320-token prefix, which is the most a cascade
(shared-prefix) attention kernel could take off the step.

    python -m bench.prefix_ceiling_summary <session OUT dir> --pinned <sha>

The directory is scripts/kaggle_prefix_ceiling_t4.py's OUT (repro_t4's part
files). Frozen with the prediction: the bands and the go rule below are the
prediction's, and a change after the push goes in a dated addendum.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SERVED = "fused_s1"  # the served per-head kernel, split 1, in the sweep
B, CTX_SHORT, CTX_LONG, SHARED = 32, 80, 396, 320
# item bands (docs/prefix_ceiling_t4.md)
SHARING_BAND = (0.0, 0.45)  # 2: share of the unshared kernel time sharing saves
CEILING_BAND = (1.2, 4.6)  # 3: kernel at 396 shared - kernel at 80, ms a step
STEP_BAND = (2.5, 6.5)  # 4: step at ctx 396 - step at ctx 80, ms
# the go rule: what 1.15x needs off each step (NEEDED_MS, from the committed
# 1.11x session) plus what a cascade kernel still spends on the prefix
NEEDED_MS = 0.94
GO_MS = 1.20


def _within(x, band) -> bool:
    return x is not None and band[0] <= x <= band[1]


def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def load_dir(path: str) -> dict:
    p = Path(path)
    names = ("setup", "cuda", "attn_sweep", "stepprof_f1")
    out = {f"{n}.result": _json(p / f"{n}.result.json") for n in names}
    for n in ("attn_sweep", "stepprof_f1"):
        out[n] = _json(p / f"{n}.json")
    return out


def kernel(sweep: dict | None, ctx: int, shared: int) -> dict | None:
    """The served kernel's time for one decode step at batch B."""
    for row in (sweep or {}).get("rows", []):
        if (row.get("ctx"), row.get("B"), row.get("shared")) == (ctx, B, shared):
            return (row.get("ms_per_step") or {}).get(SERVED)
    return None


def step(prof: dict | None, ctx: int) -> dict | None:
    for r in (prof or {}).get("results", []):
        if r.get("B") == B and r.get("ctx_tokens") == ctx:
            return r
    return None


def score(d: dict, pinned: str | None = None) -> dict:
    setup = d.get("setup.result") or {}
    clean = (
        bool(re.fullmatch(r"[0-9a-f]{40}", setup.get("sha") or ""))
        and setup.get("sha") == pinned
        and setup.get("dirty") == ""
        and setup.get("rc_checkout") == 0
        and setup.get("rc_sync") == 0
        and "T4" in (setup.get("nvidia_smi") or "")
    )
    ran = all(
        (d.get(f"{n}.result") or {}).get("rc") == 0
        for n in ("cuda", "attn_sweep", "stepprof_f1")
    )
    k80 = kernel(d.get("attn_sweep"), CTX_SHORT, 0)
    ku = kernel(d.get("attn_sweep"), CTX_LONG, 0)
    ks = kernel(d.get("attn_sweep"), CTX_LONG, SHARED)
    s80 = step(d.get("stepprof_f1"), CTX_SHORT)
    s396 = step(d.get("stepprof_f1"), CTX_LONG)
    have = all(x is not None for x in (k80, ku, ks, s80, s396))
    sharing = ceiling = step_delta = None
    if have:
        sharing = {
            "unshared_ms": ku["mean"],
            "shared_ms": ks["mean"],
            "saves_share": (ku["mean"] - ks["mean"]) / ku["mean"],
        }
        ceiling = {
            "ctx80_ms": k80["mean"],
            "ctx396_shared_ms": ks["mean"],
            "ms": ks["mean"] - k80["mean"],
            "apart": ks["min"] > k80["max"],
        }
        step_delta = {
            "ctx80_ms": s80["step_ms_mean"],
            "ctx396_ms": s396["step_ms_mean"],
            "ms": s396["step_ms_mean"] - s80["step_ms_mean"],
            "apart": s396["step_ms_min"] > s80["step_ms_max"],
        }
    items = {
        "1": clean and ran and have,
        "2": have and _within(sharing["saves_share"], SHARING_BAND),
        "3": have and _within(ceiling["ms"], CEILING_BAND) and ceiling["apart"],
        "4": have and _within(step_delta["ms"], STEP_BAND) and step_delta["apart"],
    }
    if not items["1"]:
        verdict = "void"
    elif (
        ceiling["ms"] >= GO_MS
        and ceiling["apart"]
        and step_delta["ms"] >= GO_MS
        and step_delta["apart"]
    ):
        verdict = "go"
    else:
        verdict = "no_go"
    return {
        "verdict": verdict,
        "items": items,
        "items_held": sum(items.values()),
        "sharing": sharing,
        "kernel_ceiling": ceiling,
        "step_delta": step_delta,
        "needed_ms": NEEDED_MS,
        "go_ms": GO_MS,
        "sha": setup.get("sha"),
        "pinned": pinned,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--pinned", required=True, help="the cleared commit, 40 hex")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    s = score(load_dir(a.dir), a.pinned)
    text = json.dumps(s, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
