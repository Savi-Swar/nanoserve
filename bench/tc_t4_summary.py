"""Score the T4 tensor-core attention session (docs/tc_t4.md, "The
prediction"): the tensor-core grouped kernel (NANOSERVE_FUSED_ATTN=3)
against the default per-head kernel and vLLM on the shared-prefix row.

    python -m bench.tc_t4_summary <session OUT dir> --out summary.json

The directory is scripts/kaggle_tc_t4.py's OUT (repro_t4's part files).
Frozen with the prediction: the bands below are the prediction's, and a
change after the push goes in a dated addendum.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

VLLM = "vllm/cuda"
PH = "nanoserve/paged_fused_graph_compiled+prefix"
TC = PH + "+fused3"
ORDERS = ("vllm_first", "nanoserve_first")
SERVERS = {"vllm_first": (VLLM, PH, TC), "nanoserve_first": (TC, PH, VLLM)}
CONCURRENCY = (8, 32)
RUNS = 3
MAX_TOKENS = 128
N_PROMPTS = 32
SERVED_TC, SERVED_PH = "tc_L32_w4_s1", "fused_s1"
# item bands (docs/tc_t4.md)
KERNEL_BAND = (0.25, 0.70)  # 2: tc / per-head attention, ctx 396, B 32, shared 320
STEP_SAVES_BAND = (0.8, 5.0)  # 3: per-head step - tc step, ms, B 32, ctx 396
TC_VS_PH_BAND = (1.02, 1.15)  # 4: c32, each order
TC_VS_VLLM_BAND = (1.13, 1.30)  # 5: c32, each order
TARGET = 1.15  # 6: the roadmap's target, c32, each order, ranges apart
PH_VS_VLLM_BAND = (1.05, 1.17)  # 7: the per-head arm reproduces the 1.11x row
C8_BAND = (0.97, 1.08)  # 8: tc / vLLM at c8, each order
AGREE_MIN = 8  # 9: c32 prompts with one text across tc and per-head runs


def _within(x, band) -> bool:
    return x is not None and band[0] <= x <= band[1]


def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def load_dir(path: str) -> dict:
    p = Path(path)
    names = ("setup", "cuda", "attn_correct", "attn_sweep", "stepprof_f1")
    names += ("stepprof_f3",) + tuple(f"headline_tcab_{o}" for o in ORDERS)
    out = {f"{n}.result": _json(p / f"{n}.result.json") for n in names}
    for n in ("attn_correct", "attn_sweep", "stepprof_f1", "stepprof_f3"):
        out[n] = _json(p / f"{n}.json")
    for o in ORDERS:
        out[f"headline_tcab_{o}"] = _json(p / f"headline_tcab_{o}.json")
    return out


def _cell(doc: dict | None, server: str, c: int) -> dict | None:
    for cell in (doc or {}).get("cells", []):
        if cell.get("server") == server and cell.get("concurrency") == c:
            return cell
    return None


def _tps(cell: dict | None) -> list[float]:
    return [r["tokens_per_s"] for r in (cell or {}).get("runs", [])]


def _ratio(a: list[float], b: list[float]) -> dict | None:
    """Mean over mean, and whether the min-max ranges are apart with a
    above b."""
    if len(a) != RUNS or len(b) != RUNS:
        return None
    return {
        "ratio": (sum(a) / RUNS) / (sum(b) / RUNS),
        "apart_above": min(a) > max(b),
        "apart_below": max(a) < min(b),
    }


def _complete(doc: dict | None, order: str) -> bool:
    if not doc or doc.get("complete") is not True:
        return False
    for srv in SERVERS[order]:
        for c in CONCURRENCY:
            cell = _cell(doc, srv, c)
            if cell is None or len(cell.get("runs", [])) != RUNS:
                return False
            if any(
                r.get("completion_tokens") != N_PROMPTS * MAX_TOKENS or r.get("errors")
                for r in cell["runs"]
            ):
                return False
    order_seen = [x.get("server") for x in doc["cells"] if x.get("concurrency") == 8]
    return order_seen == list(SERVERS[order])


def agreement(doc: dict | None, a: str, b: str, c: int) -> int | None:
    """Prompts whose text is the same in every run of both servers."""
    ca, cb = _cell(doc, a, c), _cell(doc, b, c)
    if ca is None or cb is None:
        return None
    texts: dict[int, set] = {}
    for cell in (ca, cb):
        for r in cell["runs"]:
            for s in r.get("samples", []):
                texts.setdefault(s["prompt_id"], set()).add(s["text_sha"])
    return sum(1 for v in texts.values() if len(v) == 1)


def kernel_ratio(sweep: dict | None, shared: int = 320) -> dict | None:
    for row in (sweep or {}).get("rows", []):
        if (row["ctx"], row["B"], row["shared"]) == (396, 32, shared):
            t = row.get("ms_per_step", {}).get(SERVED_TC)
            f = row.get("ms_per_step", {}).get(SERVED_PH)
            if t is None or f is None:
                return None
            return {
                "tc_ms": t["mean"],
                "per_head_ms": f["mean"],
                "ratio": t["mean"] / f["mean"],
                "apart": t["max"] < f["min"],
            }
    return None


def _step(prof: dict | None, B: int = 32, ctx: int = 396) -> dict | None:
    for r in (prof or {}).get("results", []):
        if r.get("B") == B and r.get("ctx_tokens") == ctx:
            return r
    return None


def step_saves(f1: dict | None, f3: dict | None) -> dict | None:
    a, b = _step(f1), _step(f3)
    if a is None or b is None:
        return None
    return {
        "per_head_ms": a["step_ms_mean"],
        "tc_ms": b["step_ms_mean"],
        "saves_ms": a["step_ms_mean"] - b["step_ms_mean"],
        "apart": b["step_ms_max"] < a["step_ms_min"],
    }


def score(d: dict, pinned: str | None = None) -> dict:
    setup = d.get("setup.result") or {}
    correct = (d.get("cuda.result") or {}).get("rc") == 0 and bool(
        (d.get("attn_correct") or {}).get("all_pass")
    )
    kr = kernel_ratio(d.get("attn_sweep"))
    ss = step_saves(d.get("stepprof_f1"), d.get("stepprof_f3"))
    per = {}
    for o in ORDERS:
        doc = d.get(f"headline_tcab_{o}")
        per[o] = {
            "complete": _complete(doc, o),
            "tc_vs_vllm_32": _ratio(
                _tps(_cell(doc, TC, 32)), _tps(_cell(doc, VLLM, 32))
            ),
            "tc_vs_ph_32": _ratio(_tps(_cell(doc, TC, 32)), _tps(_cell(doc, PH, 32))),
            "ph_vs_vllm_32": _ratio(
                _tps(_cell(doc, PH, 32)), _tps(_cell(doc, VLLM, 32))
            ),
            "tc_vs_vllm_8": _ratio(_tps(_cell(doc, TC, 8)), _tps(_cell(doc, VLLM, 8))),
            "agree_tc_ph_32": agreement(doc, TC, PH, 32),
            "agree_tc_vllm_32": agreement(doc, TC, VLLM, 32),
        }

    def each(key, test):
        return all(per[o][key] is not None and test(per[o][key]) for o in ORDERS)

    clean = (
        bool(re.fullmatch(r"[0-9a-f]{40}", setup.get("sha") or ""))
        and setup.get("sha") == pinned
        and setup.get("dirty") == ""
        and setup.get("rc_checkout") == 0
        and setup.get("rc_sync") == 0
        and setup.get("rc_vllm") == 0
    )
    complete = clean and all(per[o]["complete"] for o in ORDERS)
    items = {
        "1": correct,
        "2": kr is not None and _within(kr["ratio"], KERNEL_BAND) and kr["apart"],
        "3": ss is not None
        and _within(ss["saves_ms"], STEP_SAVES_BAND)
        and ss["apart"],
        "4": each(
            "tc_vs_ph_32",
            lambda r: _within(r["ratio"], TC_VS_PH_BAND) and r["apart_above"],
        ),
        "5": each("tc_vs_vllm_32", lambda r: _within(r["ratio"], TC_VS_VLLM_BAND)),
        "6": each("tc_vs_vllm_32", lambda r: r["ratio"] >= TARGET and r["apart_above"]),
        "7": each("ph_vs_vllm_32", lambda r: _within(r["ratio"], PH_VS_VLLM_BAND)),
        "8": each("tc_vs_vllm_8", lambda r: _within(r["ratio"], C8_BAND)),
        "9": all(
            per[o]["agree_tc_ph_32"] is not None
            and per[o]["agree_tc_ph_32"] >= AGREE_MIN
            for o in ORDERS
        ),
        "10": complete,
    }
    if not (correct and complete):
        verdict = "void"
    elif items["6"]:
        verdict = "met"
    else:
        verdict = "missed"
    return {
        "verdict": verdict,
        "items": items,
        "items_held": sum(items.values()),
        "kernel_396_b32_shared": kr,
        "kernel_396_b32_unshared": kernel_ratio(d.get("attn_sweep"), shared=0),
        "step_b32_ctx396": ss,
        "orders": per,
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
