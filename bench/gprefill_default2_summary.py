"""Score the captured-prefill default's T4 session against its second
prediction (docs/gprefill_default_2.md), after the first gate failed.

Reads one scripts/t4_gprefill_default.py output directory: the new gate
(bench.gprefill_diag --gate), then the two short-prompt sessions (vLLM,
nanoserve with the engine's defaults, and the same with
NANOSERVE_GRAPH_PREFILL=0).

    python -m bench.gprefill_default2_summary results/gprefill_default/session \\
        --ref <the wrapper's REF> --out results/gprefill_default/summary.json

The timing bands are the first prediction's (bench.gprefill_default_summary),
unchanged; the doc quotes them and tests/test_gprefill_default2.py holds
the two together.
"""

from __future__ import annotations

import argparse
import json
import os

from bench.gprefill_default_summary import (
    ARMS,
    CONCURRENCY,
    ORDERS,
    PRED_DEFAULT_OVER_EAGER,
    PRED_TPOT_DELTA_MS,
    PRED_TTFT_C1_OVER_VLLM,
    PRED_TTFT_DELTA_C1_MS,
    PRED_TTFT_DELTA_C8_MS,
    PRED_VLLM_VS_1214,
    RUNS,
    VLLM_1214,
    VLLM_VERSION,
    _each,
    _in,
    _load,
    _vllm_1214,
    cell,
    scoreboard,
)
from bench.gprefill_diag import GATE_CELLS, SMALL_MARGIN_ULPS

VARS = ("NANOSERVE_GRAPH_PREFILL", "NANOSERVE_FUSED_ATTN")
SETUP_RCS = ("rc_checkout", "rc_sync", "rc_vllm")
GATE = "gp_gate2"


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
        "gate_rc": (_load(os.path.join(directory, f"{GATE}.result.json")) or {}).get(
            "rc"
        ),
        "gate": (_load(os.path.join(directory, f"{GATE}.json")) or {}).get("gate"),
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


def _all_cells(s: dict):
    return [x for c in CONCURRENCY for x in _each(s, c)]


def gate_ok(s: dict) -> bool:
    """Item 2: the new gate ran with the variable unset, rc 0, and all six
    cells passed."""
    g = s.get("gate") or {}
    cells = g.get("cells") or []
    return bool(
        s.get("gate_rc") == 0
        and g.get("all_pass") is True
        and g.get("variable_unset") is True
        and len(cells) == GATE_CELLS
        and all(c.get("pass") is True for c in cells)
    )


def valid(s: dict, ref: str) -> bool:
    """Item 1: the pinned commit with a clean tree; setup and both compare
    parts rc 0 and complete; vLLM 0.34.0 on a T4; three runs and no failed
    request in every cell; neither variable in the servers' environment;
    the default server reporting captured buckets and the eager one none;
    both serving the fused launch."""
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
        and all(x["default"]["graph_prefill"] for x in cells)
        and all(x["eager"]["graph_prefill"] is None for x in cells)
        and all(x[n]["fused_attn"] == "1" for x in cells for n in ("default", "eager"))
    )


def _band(s: dict, key: str, bands: dict) -> dict:
    """A band item: every order at every concurrency it names."""
    got = {str(c): [x[key] if x else None for x in _each(s, c)] for c in bands}
    return {
        "got": got,
        "hit": all(_in(v, bands[c]) for c in bands for v in got[str(c)]),
    }


def predict(s: dict, ref: str, vllm_1214: dict | None) -> dict:
    flips = (s.get("gate") or {}).get("flips_vs_eager")
    margins = [f.get("ref_margin_ulps") for f in flips or []]
    board = scoreboard(s)
    items = {
        "1": {"hit": valid(s, ref)},
        "2": {"hit": gate_ok(s)},
        "3": _band(s, "ttft_delta_ms", {1: PRED_TTFT_DELTA_C1_MS}),
        "4": _band(s, "ttft_default_over_vllm", {1: PRED_TTFT_C1_OVER_VLLM}),
        "5": _band(s, "ttft_delta_ms", {8: PRED_TTFT_DELTA_C8_MS}),
        "6": _band(s, "tpot_delta_ms", PRED_TPOT_DELTA_MS),
        "7": _band(s, "default_over_eager", PRED_DEFAULT_OVER_EAGER),
        "8": {
            "got": margins,
            "hit": flips is not None
            and all(m is not None and m <= SMALL_MARGIN_ULPS for m in margins),
        },
        "9": {
            "got": board,
            "hit": board["ttft_c1"]["met"]
            and board["c8"]["met"]
            and not board["c1"]["met"],
        },
    }
    got10 = None
    if vllm_1214:
        got10 = {
            str(c): [
                (x["vllm"]["mean"] / vllm_1214[str(c)][o])
                if x and vllm_1214.get(str(c), {}).get(o)
                else None
                for x, o in zip(_each(s, c), ORDERS)
            ]
            for c in CONCURRENCY
        }
    items["10"] = {
        "got": got10,
        "hit": got10 is not None
        and all(_in(v, PRED_VLLM_VS_1214) for g in got10.values() for v in g),
    }
    return items


def reported(s: dict) -> dict:
    """Not predicted: whether default and eager returned the same text, per
    concurrency and order (the gate shows the default is not token-identical
    to the eager path)."""
    return {
        str(c): [x["default_eager_text"] if x else None for x in _each(s, c)]
        for c in CONCURRENCY
    }


def decide(s: dict) -> dict:
    """The rule written before the run: the default goes back off if the
    gate fails, if its time to first token p50 at concurrency 1 is higher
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


def summarize(directory: str, ref: str, vllm_1214_path: str | None = VLLM_1214) -> dict:
    s = session(directory)
    return {
        "session": s,
        "items": predict(s, ref, _vllm_1214(vllm_1214_path)),
        "reported": reported(s),
        "scoreboard": scoreboard(s),
        "decision": decide(s),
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
    print(json.dumps({"items": out["items"], "decision": out["decision"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
