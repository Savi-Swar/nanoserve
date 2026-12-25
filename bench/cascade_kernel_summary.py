"""Score the T4 cascade-kernel session (docs/cascade_kernel_t4.md, "The
prediction"): does any candidate attention kernel take what 1.15x needs off
a shared-prefix decode step at batch 32, timed alone.

    python -m bench.cascade_kernel_summary <session OUT dir> --pinned <sha>
    python -m bench.cascade_kernel_summary --pick <cascade_sweep.json>

The session times every candidate once (the sweep), picks one by the rule
in pick(), and times the pick again next to the served kernel in a new
process (the confirm part). Everything scored is read from the confirm
part, so the choice among candidates is not scored on the numbers that made
it. --pick prints the pick for the session's second part.

The directory is scripts/kaggle_cascade_kernel_t4.py's OUT (repro_t4's part
files). Frozen with the prediction: the candidates, the pick rule, the
bands and the go rule below are the prediction's, and a change after the
push goes in a dated addendum.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SERVED = "fused_s1"  # the served per-head kernel, split 1
B, CTX_SHORT, CTX_LONG, SHARED = 32, 80, 396, 320
# (shared, ctx) of the cells both parts time, at batch B
CELLS = ((0, CTX_SHORT), (0, CTX_LONG), (SHARED, CTX_LONG))
SCORED = (SHARED, CTX_LONG)
CONFIRM_REPEATS = 15
# the candidates, in sweep order (bench.fused_attn_bench's variant names):
# cs_ the cascade pair with fp32 dots in its prefix pass, cb_ the cascade
# pair with broadcast multiplies, gb_ the grouped kernel with broadcast
# multiplies (one launch, no cascade)
CANDIDATES = (
    "cs_M16_L32_p2_w4",
    "cs_M16_L32_p5_w4",
    "cs_M16_L32_p10_w4",
    "cs_M16_L64_p5_w4",
    "cs_M32_L32_p10_w4",
    "cs_M32_L64_p5_w4",
    "cs_M64_L32_p10_w4",
    "cb_M8_L32_p2_w4",
    "cb_M8_L32_p5_w4",
    "cb_M8_L64_p5_w8",
    "cb_M16_L16_p10_w4",
    "cb_M16_L32_p5_w8",
    "cb_M16_L32_p10_w8",
    "cb_M32_L16_p10_w8",
    "gb_L32_w4",
    "gb_L64_w4",
    "gb_L64_w8",
    "gb_L128_w8",
)
# a candidate's output against the per-head kernel's and the torch
# reference's: the fp16 output's rounding, as bench.fused_attn_bench allows
TOL = 4e-3
# item bands (docs/cascade_kernel_t4.md)
SAVING_BAND = (0.4, 2.0)  # 3: served - pick at 396 with 320 shared, ms a step
PICK_FAMILIES = ("cs", "cb")  # 4: the pick is a cascade pair
COST_BAND = (0.05, 0.9)  # 5: pick - served at ctx 80, nothing shared, ms a step
# the go rule: what 1.15x needs off each step (from the committed 1.11x
# session, as docs/prefix_ceiling_t4.md derives it); under NARROW_MS a go
# is a narrow one
NEEDED_MS = 0.94
NARROW_MS = 1.20


def _within(x, band) -> bool:
    return x is not None and band[0] <= x <= band[1]


def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def load_dir(path: str) -> dict:
    p = Path(path)
    names = ("setup", "cuda", "cascade_sweep", "cascade_confirm")
    out = {f"{n}.result": _json(p / f"{n}.result.json") for n in names}
    for n in ("cascade_sweep", "cascade_confirm"):
        out[n] = _json(p / f"{n}.json")
    return out


def cell(doc: dict | None, shared: int, ctx: int) -> dict | None:
    for row in (doc or {}).get("rows", []):
        if (row.get("shared"), row.get("ctx"), row.get("B")) == (shared, ctx, B):
            return row
    return None


def timed(row: dict | None, kind: str) -> dict | None:
    """{mean, min, max} of one kernel in one cell; None without all three."""
    name = kind if kind == SERVED else f"{kind}_s1"
    t = ((row or {}).get("ms_per_step") or {}).get(name)
    if not isinstance(t, dict):
        return None
    vals = [t.get(k) for k in ("mean", "min", "max")]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals):
        return None
    if not all(v == v and 0 < v < float("inf") for v in vals):
        return None
    return {"mean": vals[0], "min": vals[1], "max": vals[2]}


def checked(row: dict | None, kind: str) -> bool:
    """The candidate's correctness record in one cell passes: the same K/V
    written as the per-head kernel, and an output within TOL of the
    per-head kernel's and of the torch reference's."""
    c = ((row or {}).get("candidate_check") or {}).get(f"{kind}_s1")
    if not isinstance(c, dict) or c.get("pools_bitexact") is not True:
        return False
    for key in ("max_abs_vs_per_head", "max_abs_vs_torch_ref"):
        v = c.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        if not (v == v and 0 <= v <= TOL):
            return False
    return True


def pick(sweep: dict | None) -> str | None:
    """The candidate the confirm part times: the lowest mean in the sweep's
    scored cell among candidates timed there whose check passes there; the
    earlier name in CANDIDATES on a tie."""
    row = cell(sweep, *SCORED)
    best = None
    for kind in CANDIDATES:
        t = timed(row, kind)
        if t is None or not checked(row, kind):
            continue
        if best is None or t["mean"] < best[1]:
            best = (kind, t["mean"])
    return best[0] if best else None


def sweep_complete(sweep: dict | None) -> bool:
    """Every cell is there with the served kernel timed, and every candidate
    has a time or a recorded error in it, never both and never neither."""
    if list(((sweep or {}).get("args") or {}).get("variants") or []) != list(
        CANDIDATES
    ):
        return False
    for shared, ctx in CELLS:
        row = cell(sweep, shared, ctx)
        if row is None or timed(row, SERVED) is None:
            return False
        errors = row.get("candidate_errors") or {}
        for kind in CANDIDATES:
            if (timed(row, kind) is not None) == (f"{kind}_s1" in errors):
                return False
    return True


def confirm_complete(confirm: dict | None, picked: str | None) -> bool:
    args = (confirm or {}).get("args") or {}
    if picked is None or list(args.get("variants") or []) != [picked]:
        return False
    if args.get("repeats") != CONFIRM_REPEATS:
        return False
    for shared, ctx in CELLS:
        row = cell(confirm, shared, ctx)
        if timed(row, SERVED) is None or timed(row, picked) is None:
            return False
        if (row.get("candidate_errors") or {}) != {}:
            return False
    return True


def _delta(row: dict | None, kind: str) -> dict | None:
    """served - candidate in one cell: positive is a saving."""
    s, c = timed(row, SERVED), timed(row, kind)
    if s is None or c is None:
        return None
    return {
        "served_ms": s["mean"],
        "candidate_ms": c["mean"],
        "saves_ms": s["mean"] - c["mean"],
        "served_range": [s["min"], s["max"]],
        "candidate_range": [c["min"], c["max"]],
        # apart: every candidate run under every served run, or over
        "apart": c["max"] < s["min"] or c["min"] > s["max"],
    }


def table(sweep: dict | None) -> list[dict]:
    """Every candidate in the sweep's three cells: its saving against the
    served kernel there, or the error that kept it from being timed."""
    out = []
    for kind in CANDIDATES:
        rec = {"kind": kind}
        for shared, ctx in CELLS:
            row = cell(sweep, shared, ctx)
            key = f"shared{shared}_ctx{ctx}"
            d = _delta(row, kind)
            err = ((row or {}).get("candidate_errors") or {}).get(f"{kind}_s1")
            rec[key] = (
                {"error": err}
                if d is None
                else {
                    "ms": d["candidate_ms"],
                    "saves_ms": d["saves_ms"],
                    "check": checked(row, kind),
                }
            )
        out.append(rec)
    return out


def others(doc: dict | None) -> dict:
    """The kernels the benchmark times next to the candidates in each cell:
    the unfused path, the grouped kernel with dots, attention alone."""
    out = {}
    for shared, ctx in CELLS:
        row = cell(doc, shared, ctx)
        out[f"shared{shared}_ctx{ctx}"] = {
            k: (timed(row, k) or {}).get("mean")
            for k in (SERVED, "unfused", "fused_gqa", "attn_only")
        }
    return out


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
        for n in ("cuda", "cascade_sweep", "cascade_confirm")
    )
    sweep, confirm = d.get("cascade_sweep"), d.get("cascade_confirm")
    picked = pick(sweep)
    have = sweep_complete(sweep) and confirm_complete(confirm, picked)
    valid = clean and ran and have
    saving = cost = cost_long = None
    correct = False
    if have:
        saving = _delta(cell(confirm, *SCORED), picked)
        cost = _delta(cell(confirm, 0, CTX_SHORT), picked)
        cost_long = _delta(cell(confirm, 0, CTX_LONG), picked)
        correct = all(checked(cell(confirm, *c), picked) for c in CELLS)
    family = picked.split("_")[0] if picked else None
    items = {
        "1": valid,
        "2": have and correct,
        "3": have and _within(saving["saves_ms"], SAVING_BAND) and saving["apart"],
        "4": have and family in PICK_FAMILIES,
        "5": have and _within(-cost["saves_ms"], COST_BAND),
    }
    if not valid:
        verdict = "void"
    elif correct and saving["saves_ms"] >= NEEDED_MS and saving["apart"]:
        verdict = "go"
    else:
        verdict = "no_go"
    return {
        "verdict": verdict,
        "narrow": verdict == "go" and saving["saves_ms"] < NARROW_MS,
        "items": items,
        "items_held": sum(bool(v) for v in items.values()),
        "pick": picked,
        "pick_family": family,
        "saving": saving,
        "cost_unshared_ctx80": cost,
        "cost_unshared_ctx396": cost_long,
        "pick_in_sweep": _delta(cell(sweep, *SCORED), picked) if picked else None,
        "candidates": table(sweep),
        "others": {"sweep": others(sweep), "confirm": others(confirm)},
        "needed_ms": NEEDED_MS,
        "narrow_ms": NARROW_MS,
        "sha": setup.get("sha"),
        "pinned": pinned,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--pinned", help="the cleared commit, 40 hex")
    ap.add_argument("--pick", help="a cascade_sweep.json: print the pick, exit")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.pick:
        picked = pick(_json(Path(a.pick)))
        if picked is None:
            print("no candidate was timed and passed its check", file=sys.stderr)
            return 1
        print(picked)
        return 0
    if not a.dir or not a.pinned:
        ap.error("a session directory and --pinned, or --pick")
    s = score(load_dir(a.dir), a.pinned)
    text = json.dumps(s, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
