"""Score the skinny-GEMM table at concurrency 1 (docs/gemv_c1.md): the T4
dispatch table served on the compiled engine against the engine's defaults
and vLLM, for the roadmap's 100%-of-vLLM row at concurrency 1.

Reads one scripts/t4_gemv_c1.py output directory (setup, the gemv gate,
then vLLM, the default and the default with the table in two orders).

    python -m bench.gemv_c1_summary results/gemv_c1/session \\
        --ref <the wrapper's REF> --out results/gemv_c1/summary.json
"""

from __future__ import annotations

import argparse
import json
import os

from bench.gprefill_default_summary import _in, _info, _load, _mean
from bench.repro_summary import apart, gpu_during, runs_of, same_text, stats, tps

ORDERS = ("vllm_first", "nanoserve_first")
CONCURRENCY = (1, 8)
RUNS = 3
ENGINE = "nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle"
ARMS = {"vllm": "vllm/cuda", "default": ENGINE, "gemv": ENGINE + "+gemv"}
VLLM_VERSION = "0.34.0"
SETUP_RCS = ("rc_checkout", "rc_sync", "rc_vllm")
# engine switches the compare process must not carry (the table reaches the
# one server that takes it through that server's own environment)
VARS = (
    "NANOSERVE_GRAPH_PREFILL",
    "NANOSERVE_FUSED_ATTN",
    "NANOSERVE_MERGE_PROJ",
    "NANOSERVE_GEMV_TABLE",
)
GATE = "gemv_gate"
GATE_ENGINE = "paged_fused_graph_compiled"
GATE_BATCHES = (1, 2, 4, 8)

# --- the card check ------------------------------------------------------------
# vLLM's tokens/s against the 2026-12-16 session's (docs/ttft_repeat.md), by
# cell and order, and the mean loaded SM clock of every arm at concurrency 1
REFERENCE = "results/ttft_repeat/summary.json"
PRED_VLLM_VS_REF = (0.96, 1.04)
CARD_CLOCK_MIN_MHZ = 1000.0

# --- the prediction (docs/gemv_c1.md, "Prediction") ----------------------------
# tokens/s at concurrency 1, table over default
PRED_C1_GEMV_OVER_DEFAULT = (1.04, 1.12)
# tokens/s at concurrency 1, table over vLLM
PRED_C1_GEMV_OVER_VLLM = (1.02, 1.10)
# time per output token p50 at concurrency 1, table minus default, ms
PRED_C1_TPOT_DELTA_MS = (-1.8, -0.6)
# tokens/s at concurrency 8, table over default
PRED_C8_GEMV_OVER_DEFAULT = (0.98, 1.02)

# --- the row ---------------------------------------------------------------------
TARGET_C1 = 1.00


def arm(d: dict | None, name: str, c: int) -> dict | None:
    runs = runs_of(d, ARMS[name], c)
    if not runs:
        return None
    info = _info(d, ARMS[name], c)
    return stats(tps(runs)) | {
        "ttft_p50_ms": _mean(runs, "ttft_p50_ms"),
        "tpot_p50_ms": _mean(runs, "tpot_p50_ms"),
        "errors": sum(r.get("errors", 0) for r in runs),
        "decode_gemm": info.get("decode_gemm"),
        "graph_prefill": info.get("graph_prefill"),
        "fused_attn": info.get("fused_attn"),
        "gpu": gpu_during(runs),
    }


def cell(d: dict | None, c: int) -> dict | None:
    a = {n: arm(d, n, c) for n in ARMS}
    if any(v is None for v in a.values()):
        return None
    g, dflt, vllm = a["gemv"], a["default"], a["vllm"]
    return a | {
        "gemv_over_default": g["mean"] / dflt["mean"],
        "gemv_default_apart": apart(g, dflt),
        "gemv_over_vllm": g["mean"] / vllm["mean"],
        "gemv_vllm_apart": apart(g, vllm),
        "default_over_vllm": dflt["mean"] / vllm["mean"],
        "tpot_delta_ms": g["tpot_p50_ms"] - dflt["tpot_p50_ms"],
        "ttft_delta_ms": g["ttft_p50_ms"] - dflt["ttft_p50_ms"],
        "gemv_default_text": same_text(
            runs_of(d, ARMS["gemv"], c), runs_of(d, ARMS["default"], c)
        ),
    }


def session(directory: str) -> dict:
    files = {o: _load(os.path.join(directory, f"short_gemv_{o}.json")) for o in ORDERS}
    cells = {
        str(c): {o: cell(files[o], c) for o in ORDERS if cell(files[o], c)}
        for c in CONCURRENCY
    }
    envs = {o: (d or {}).get("environment", {}) for o, d in files.items()}
    rcs = {
        o: (_load(os.path.join(directory, f"short_gemv_{o}.result.json")) or {}).get(
            "rc"
        )
        for o in ORDERS
    }
    return {
        "setup": _load(os.path.join(directory, "setup.result.json")),
        "gate_rc": (_load(os.path.join(directory, f"{GATE}.result.json")) or {}).get(
            "rc"
        ),
        "gate": _load(os.path.join(directory, f"{GATE}.json")),
        "rc": rcs,
        "git": {o: e.get("git") for o, e in envs.items()},
        "git_dirty": {o: e.get("git_dirty") for o, e in envs.items()},
        "vllm": {o: e.get("vllm") for o, e in envs.items()},
        "gpu": {o: e.get("gpu") for o, e in envs.items()},
        "variables_in_env": {
            o: sorted(v for v in VARS if v in (e.get("nanoserve_env") or {}))
            for o, e in envs.items()
        },
        "complete": {o: bool((files[o] or {}).get("complete")) for o in ORDERS},
        "cells": cells,
    }


def _each(s: dict, c: int):
    return [s["cells"][str(c)].get(o) for o in ORDERS]


def _all_cells(s: dict):
    return [x for c in CONCURRENCY for x in _each(s, c)]


def _table_on(dg: dict | None) -> bool:
    return bool(
        dg and dg.get("gemv_table_entries", 0) > 0 and dg.get("gemv_modules", 0) > 0
    )


def _table_off(dg: dict | None) -> bool:
    return bool(
        dg
        and dg.get("gemv_table_entries") == 0
        and dg.get("gemv_modules") == 0
        and dg.get("merged_groups") == 0
    )


def gate_rows(s: dict) -> list[dict]:
    return [
        r
        for r in ((s.get("gate") or {}).get("results") or [])
        if r.get("engine") == GATE_ENGINE
    ]


def gate_ok(s: dict) -> bool:
    """Item 2: the gate ran rc 0 on a T4, one row per batch, three runs of
    each variant, the table loaded in every gemv row and nothing applied in
    every off row."""
    g = s.get("gate") or {}
    rows = gate_rows(s)
    return bool(
        s.get("gate_rc") == 0
        and "T4" in str(g.get("gpu", ""))
        and sorted(r.get("batch") for r in rows) == list(GATE_BATCHES)
        and all(
            set(r["variants"]) == {"off", "gemv"}
            and all(len(v["tok_s"]["runs"]) == RUNS for v in r["variants"].values())
            and _table_on(r["variants"]["gemv"]["decode_gemm"])
            and _table_off(r["variants"]["off"]["decode_gemm"])
            for r in rows
        )
    )


def gate_exact(s: dict) -> list:
    """Item 7: rows token-exact against off, per gate batch."""
    out = []
    for B in GATE_BATCHES:
        r = next((r for r in gate_rows(s) if r.get("batch") == B), None)
        a = ((r or {}).get("variants", {}).get("gemv") or {}).get("vs_off")
        out.append([a["rows_token_exact"], a["rows"]] if a else None)
    return out


def valid(s: dict, ref: str) -> bool:
    """Item 1: the pinned commit with a clean tree; setup and both compare
    parts rc 0 and complete; vLLM 0.34.0 on a T4; three runs and no failed
    request in every cell; none of the engine variables in the compare
    process; the default server serving no table and no merged projections,
    the table's server the table; both on the captured prefill and the fused
    launch."""
    cells = _all_cells(s)
    if not ref or any(x is None for x in cells):
        return False
    shas = set(s["git"].values())
    setup = s.get("setup") or {}
    sha = str(setup.get("sha", ""))
    return bool(
        len(shas) == 1
        and None not in shas
        and sha.startswith(ref)
        and sha.startswith(next(iter(shas)))
        and not setup.get("dirty")
        and all(setup.get(k) == 0 for k in SETUP_RCS)
        and not any(s["git_dirty"].values())
        and all(v == VLLM_VERSION for v in s["vllm"].values())
        and all("T4" in (g or "") for g in s["gpu"].values())
        and all(rc == 0 for rc in s["rc"].values())
        and all(s["complete"].values())
        and not any(s["variables_in_env"].values())
        and all(
            x[n]["runs"] == RUNS and x[n]["errors"] == 0 for x in cells for n in ARMS
        )
        and all(_table_off(x["default"]["decode_gemm"]) for x in cells)
        and all(_table_on(x["gemv"]["decode_gemm"]) for x in cells)
        and all(x[n]["graph_prefill"] for x in cells for n in ("default", "gemv"))
        and all(x[n]["fused_attn"] == "1" for x in cells for n in ("default", "gemv"))
    )


def reference(path: str | None) -> dict | None:
    d = _load(path) if path else None
    if not d:
        return None
    cells = (d.get("session") or d)["cells"]
    return {
        c: {o: cells[c][o]["vllm"]["mean"] for o in ORDERS if cells[c].get(o)}
        for c in cells
    }


def card(s: dict, base: dict | None) -> dict:
    """Item 3: vLLM within 4% of its 2026-12-16 tokens/s in every cell and
    order, and every arm at concurrency 1 at a mean loaded SM clock of at
    least CARD_CLOCK_MIN_MHZ."""
    vs = None
    if base:
        vs = {
            str(c): [
                x["vllm"]["mean"] / base[str(c)][o]
                if x and base.get(str(c), {}).get(o)
                else None
                for x, o in zip(_each(s, c), ORDERS)
            ]
            for c in CONCURRENCY
        }
    gpus = [
        ((x or {}).get(n) or {}).get("gpu") or {} for x in _each(s, 1) for n in ARMS
    ]
    mhz = [g.get("sm_mhz_mean_loaded") for g in gpus]
    return {
        "vllm_vs_reference": vs,
        "c1_mhz": mhz,
        "ok": vs is not None
        and all(_in(v, PRED_VLLM_VS_REF) for g in vs.values() for v in g)
        and len(mhz) == len(ARMS) * len(ORDERS)
        and all(m is not None and m >= CARD_CLOCK_MIN_MHZ for m in mhz),
    }


def _got(s: dict, key: str, c: int) -> list:
    return [x[key] if x else None for x in _each(s, c)]


def _band(s: dict, key: str, c: int, band: tuple[float, float]) -> dict:
    got = _got(s, key, c)
    return {
        "got": got,
        "hit": len(got) == len(ORDERS) and all(_in(v, band) for v in got),
    }


def met(s: dict) -> bool:
    got = _got(s, "gemv_over_vllm", 1)
    return len(got) == len(ORDERS) and all(
        v is not None and v >= TARGET_C1 for v in got
    )


def predict(s: dict, ref: str, base: dict | None) -> dict:
    exact = gate_exact(s)
    c = card(s, base)
    return {
        "1": {"hit": valid(s, ref)},
        "2": {"hit": gate_ok(s)},
        "3": {"got": c, "hit": c["ok"]},
        "4": _band(s, "gemv_over_default", 1, PRED_C1_GEMV_OVER_DEFAULT),
        "5": _band(s, "gemv_over_vllm", 1, PRED_C1_GEMV_OVER_VLLM),
        "6": _band(s, "tpot_delta_ms", 1, PRED_C1_TPOT_DELTA_MS),
        "7": {
            "got": exact,
            "hit": all(e is not None and e[1] > 0 and e[0] == e[1] for e in exact),
        },
        "8": _band(s, "gemv_over_default", 8, PRED_C8_GEMV_OVER_DEFAULT),
        "9": {"got": _got(s, "gemv_over_vllm", 1), "hit": met(s)},
    }


def row(s: dict, ref: str, base: dict | None) -> dict:
    """The rule written before the run: the row is decided only by a valid
    run whose gate passed on a card that passed its check; then it is met
    with the table when the table's tokens/s at concurrency 1 is at least
    vLLM's in each order, and missed otherwise."""
    if not (valid(s, ref) and gate_ok(s)):
        return {"row": "void", "why": "the run or the gate"}
    if not card(s, base)["ok"]:
        return {"row": "void", "why": "the card check"}
    return {"row": "met" if met(s) else "missed", "why": None}


def reported(s: dict) -> dict:
    """Numbers the outcome states but did not predict."""
    return {
        "c1_default_over_vllm": _got(s, "default_over_vllm", 1),
        "c8_gemv_over_vllm": _got(s, "gemv_over_vllm", 8),
        "c1_ttft_delta_ms": _got(s, "ttft_delta_ms", 1),
        "c1_text": _got(s, "gemv_default_text", 1),
        "gate_tok_s": {
            str(r["batch"]): {
                v: r["variants"][v]["tok_s"]["mean"] for v in r["variants"]
            }
            for r in gate_rows(s)
        },
    }


def summarize(directory: str, ref: str, base_path: str | None = REFERENCE) -> dict:
    s = session(directory)
    base = reference(base_path)
    return {
        "session": s,
        "items": predict(s, ref, base),
        "reported": reported(s),
        "row": row(s, ref, base),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("session")
    p.add_argument("--ref", required=True, help="the commit the wrapper pins")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = summarize(a.session, a.ref)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps({"items": out["items"], "row": out["row"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
