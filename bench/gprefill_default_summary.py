"""Score the captured-prefill default's T4 session (docs/gprefill_default.md).

Reads one scripts/t4_gprefill_default.py output directory: the exactness
gate, then the two short-prompt sessions (vLLM, nanoserve with the engine's
defaults, and the same with NANOSERVE_GRAPH_PREFILL=0), and scores the
prediction's items and its decision rule.

    python -m bench.gprefill_default_summary results/gprefill_default/session \\
        --out results/gprefill_default/summary.json

Every band below is the prediction's, written before the session ran; the
doc quotes them and tests/test_gprefill_default.py holds the two together.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

from bench.repro_summary import apart, gpu_during, runs_of, same_text, stats, tps

ORDERS = ("vllm_first", "nanoserve_first")
CONCURRENCY = (1, 8, 32)
RUNS = 3
ENGINE = "nanoserve/paged_fused_graph_compiled+prefill_first+skip_idle"
ARMS = {"vllm": "vllm/cuda", "default": ENGINE, "eager": ENGINE + "+eagerprefill"}
VLLM_VERSION = "0.34.0"
GATE_CELLS = 6
VAR = "NANOSERVE_GRAPH_PREFILL"

# --- the prediction (docs/gprefill_default.md, "Prediction") -----------------
# time to first token p50, default minus eager, ms
PRED_TTFT_DELTA_C1_MS = (-16.0, -10.0)
PRED_TTFT_DELTA_C8_MS = (-30.0, -5.0)
# time to first token p50 at concurrency 1, default over vLLM
PRED_TTFT_C1_OVER_VLLM = (0.92, 1.08)
# time per output token p50, default minus eager, ms
PRED_TPOT_DELTA_MS = {1: (-0.3, 0.3), 8: (-0.6, 0.2), 32: (-0.6, 0.2)}
# tokens/s, default over eager
PRED_DEFAULT_OVER_EAGER = {1: (1.000, 1.015), 8: (0.995, 1.030), 32: (0.990, 1.030)}
# vLLM's tokens/s against the 2026-12-14 fused-default session's, by cell
PRED_VLLM_VS_1214 = (0.96, 1.04)
VLLM_1214 = "results/fused_default/summary.json"

# --- the scoreboard's targets ------------------------------------------------
TARGET_C8 = 0.90
TARGET_C1 = 1.00
TARGET_TTFT = 1.10


def _load(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _mean(runs: list[dict], key: str) -> float | None:
    v = [r[key] for r in runs if r.get(key) is not None]
    return statistics.fmean(v) if v else None


def _in(x: float | None, band: tuple[float, float]) -> bool:
    return x is not None and band[0] <= x <= band[1]


def _info(d: dict | None, server: str, c: int) -> dict:
    for cell in (d or {}).get("cells", []):
        if cell["server"] == server and cell["concurrency"] == c:
            return cell.get("server_info") or {}
    return {}


def arm(d: dict | None, name: str, c: int) -> dict | None:
    runs = runs_of(d, ARMS[name], c)
    if not runs:
        return None
    info = _info(d, ARMS[name], c)
    return stats(tps(runs)) | {
        "ttft_p50_ms": _mean(runs, "ttft_p50_ms"),
        "tpot_p50_ms": _mean(runs, "tpot_p50_ms"),
        "errors": sum(r.get("errors", 0) for r in runs),
        # the (batch, length) buckets it captured; None when off
        "graph_prefill": info.get("graph_prefill"),
        "fused_attn": info.get("fused_attn"),
        "gpu": gpu_during(runs),
        "self_text": same_text(runs, runs),
    }


def cell(d: dict | None, c: int) -> dict | None:
    a = {n: arm(d, n, c) for n in ARMS}
    if any(v is None for v in a.values()):
        return None
    dflt, eager, vllm = a["default"], a["eager"], a["vllm"]
    return a | {
        "default_over_eager": dflt["mean"] / eager["mean"],
        "default_eager_apart": apart(dflt, eager),
        "default_over_vllm": dflt["mean"] / vllm["mean"],
        "eager_over_vllm": eager["mean"] / vllm["mean"],
        "ttft_delta_ms": dflt["ttft_p50_ms"] - eager["ttft_p50_ms"],
        "tpot_delta_ms": dflt["tpot_p50_ms"] - eager["tpot_p50_ms"],
        "ttft_default_over_vllm": dflt["ttft_p50_ms"] / vllm["ttft_p50_ms"],
        "default_eager_text": same_text(
            runs_of(d, ARMS["default"], c), runs_of(d, ARMS["eager"], c)
        ),
    }


def session(directory: str) -> dict:
    files = {o: _load(os.path.join(directory, f"short_gp_{o}.json")) for o in ORDERS}
    cells = {
        str(c): {o: cell(files[o], c) for o in ORDERS if cell(files[o], c)}
        for c in CONCURRENCY
    }
    envs = {o: (d or {}).get("environment", {}) for o, d in files.items()}
    rcs = {
        o: (_load(os.path.join(directory, f"short_gp_{o}.result.json")) or {}).get("rc")
        for o in ORDERS
    }
    return {
        "setup": _load(os.path.join(directory, "setup.result.json")),
        "gate_rc": (_load(os.path.join(directory, "gp_gate.result.json")) or {}).get(
            "rc"
        ),
        "gate": _load(os.path.join(directory, "gp_gate.json")),
        "rc": rcs,
        "git": {o: e.get("git") for o, e in envs.items()},
        "git_dirty": {o: e.get("git_dirty") for o, e in envs.items()},
        "vllm": {o: e.get("vllm") for o, e in envs.items()},
        "gpu": {o: e.get("gpu") for o, e in envs.items()},
        "variable_in_env": {
            o: VAR in (e.get("nanoserve_env") or {}) for o, e in envs.items()
        },
        "complete": {o: bool((files[o] or {}).get("complete")) for o in ORDERS},
        "cells": cells,
    }


def _each(s: dict, c: int):
    return [s["cells"][str(c)].get(o) for o in ORDERS]


def _all_cells(s: dict):
    return [x for c in CONCURRENCY for x in _each(s, c)]


def gate_ok(s: dict) -> bool:
    """Item 2: the gate ran with the variable unset and every cell passed."""
    g = s.get("gate") or {}
    cells = g.get("cells") or []
    return bool(
        s.get("gate_rc") == 0
        and g.get("all_pass") is True
        and g.get("variable_unset") is True
        and len(cells) == GATE_CELLS
        and all(c.get("pass") is True for c in cells)
    )


def valid(s: dict) -> bool:
    """Item 1: one clean commit, vLLM 0.34.0, a T4, both sessions complete
    with rc 0, three runs and no errors in every cell, the variable in no
    environment, the default server reporting captured buckets and the
    eager one none, both serving the fused launch."""
    cells = _all_cells(s)
    if any(x is None for x in cells):
        return False
    shas = set(s["git"].values())
    setup = s.get("setup") or {}
    return bool(
        len(shas) == 1
        and None not in shas
        and str(setup.get("sha", "")).startswith(next(iter(shas)))
        and not setup.get("dirty")
        and not any(s["git_dirty"].values())
        and all(v == VLLM_VERSION for v in s["vllm"].values())
        and all("T4" in (g or "") for g in s["gpu"].values())
        and all(rc == 0 for rc in s["rc"].values())
        and all(s["complete"].values())
        and not any(s["variable_in_env"].values())
        and all(
            x[n]["runs"] == RUNS and x[n]["errors"] == 0 for x in cells for n in ARMS
        )
        and all(x["default"]["graph_prefill"] for x in cells)
        and all(x["eager"]["graph_prefill"] is None for x in cells)
        and all(x[n]["fused_attn"] == "1" for x in cells for n in ("default", "eager"))
    )


def _got(s: dict, key: str, cs=CONCURRENCY) -> dict:
    return {str(c): [x[key] if x else None for x in _each(s, c)] for c in cs}


def _band(s: dict, key: str, bands: dict) -> dict:
    got = _got(s, key, tuple(bands))
    return {
        "got": got,
        "hit": all(_in(v, bands[c]) for c in bands for v in got[str(c)]),
    }


def _vllm_1214(path: str | None) -> dict | None:
    d = _load(path) if path else None
    if not d:
        return None
    cells = (d.get("session") or d)["cells"]
    return {
        c: {o: cells[c][o]["vllm"]["mean"] for o in ORDERS if cells[c].get(o)}
        for c in cells
    }


def predict(s: dict, vllm_1214: dict | None = None) -> dict:
    c1 = _each(s, 1)
    items = {
        "1": {"hit": valid(s)},
        "2": {"hit": gate_ok(s)},
        "3": _band(s, "ttft_delta_ms", {1: PRED_TTFT_DELTA_C1_MS}),
        "4": _band(s, "ttft_default_over_vllm", {1: PRED_TTFT_C1_OVER_VLLM}),
        "5": _band(s, "ttft_delta_ms", {8: PRED_TTFT_DELTA_C8_MS}),
        "6": _band(s, "tpot_delta_ms", PRED_TPOT_DELTA_MS),
        "7": _band(s, "default_over_eager", PRED_DEFAULT_OVER_EAGER),
    }
    text = [x["default_eager_text"] if x else None for x in c1]
    items["8"] = {
        "got": text,
        "hit": all(t and t["prompts"] > 0 and t["same"] == t["prompts"] for t in text),
    }
    board = scoreboard(s)
    items["9"] = {
        "got": board,
        "hit": board["ttft_c1"]["met"]
        and board["c8"]["met"]
        and not board["c1"]["met"],
    }
    if vllm_1214:
        got = {
            str(c): [
                (x["vllm"]["mean"] / vllm_1214[str(c)][o])
                if x and vllm_1214.get(str(c), {}).get(o)
                else None
                for x, o in zip(_each(s, c), ORDERS)
            ]
            for c in CONCURRENCY
        }
        items["10"] = {
            "got": got,
            "hit": all(_in(v, PRED_VLLM_VS_1214) for g in got.values() for v in g),
        }
    else:
        items["10"] = {"got": None, "hit": False}
    return items


def scoreboard(s: dict) -> dict:
    def row(key, c, ok):
        got = [x[key] if x else None for x in _each(s, c)]
        return {"got": got, "met": all(v is not None and ok(v) for v in got)}

    return {
        "c8": row("default_over_vllm", 8, lambda v: v >= TARGET_C8),
        "c1": row("default_over_vllm", 1, lambda v: v >= TARGET_C1),
        "ttft_c1": row("ttft_default_over_vllm", 1, lambda v: v <= TARGET_TTFT),
    }


def decide(s: dict) -> dict:
    """The rule written before the run: the default goes back off if the gate
    fails, if the default's time to first token at concurrency 1 is higher
    than eager's in each order, or if at some concurrency it is slower in
    tokens/s with the ranges apart in each order. Otherwise it stays."""
    if not gate_ok(s):
        return {"default": "off", "why": "the gate did not pass"}
    c1 = _each(s, 1)
    if all(x and x["ttft_delta_ms"] > 0 for x in c1):
        return {"default": "off", "why": "slower first token at concurrency 1"}
    for c in CONCURRENCY:
        xs = _each(s, c)
        if all(
            x and x["default_eager_apart"] and x["default_over_eager"] < 1 for x in xs
        ):
            return {"default": "off", "why": f"slower at concurrency {c}"}
    return {"default": "stays", "why": None}


def summarize(directory: str, vllm_1214_path: str | None = VLLM_1214) -> dict:
    s = session(directory)
    return {
        "session": s,
        "items": predict(s, _vllm_1214(vllm_1214_path)),
        "scoreboard": scoreboard(s),
        "decision": decide(s),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("session")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = summarize(a.session)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps({"items": out["items"], "decision": out["decision"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
