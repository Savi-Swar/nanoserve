"""Score the fused-launch default's T4 session (docs/fused_default.md).

Reads one scripts/t4_fused_default.py output directory: the kernel tests and
the exactness gate, then the two short-prompt sessions (vLLM, nanoserve with
the engine's defaults, and the same with NANOSERVE_FUSED_ATTN=0), and scores
the prediction's items and its decision rule.

    python -m bench.fused_default_summary results/fused_default/session \\
        --out results/fused_default/summary.json --md results/fused_default/summary.md

Every band below is the prediction's, written before the session ran; the
doc quotes them and tests/test_fused_default_doc.py holds the two together.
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
ARMS = {"vllm": "vllm/cuda", "default": ENGINE, "unfused": ENGINE + "+unfused"}
# what each nanoserve arm's server must report it serves with
FLAGS = {"default": "1", "unfused": "0"}
VLLM_VERSION = "0.34.0"
GATE_CELLS = 9

# --- the prediction (docs/fused_default.md, "Prediction") --------------------
# tokens/s, the default over the same engine with the launch off
PRED_DEFAULT_OVER_UNFUSED = {1: (1.04, 1.11), 8: (1.03, 1.10), 32: (1.02, 1.07)}
# tokens/s, the launch-off engine over vLLM
PRED_UNFUSED_OVER_VLLM = {1: (0.93, 0.98), 8: (0.87, 0.92), 32: (0.88, 0.94)}
# tokens/s, the default over vLLM
PRED_DEFAULT_OVER_VLLM = {1: (0.98, 1.07), 8: (0.91, 0.98), 32: (0.91, 0.97)}
# time per output token p50, default minus launch-off, ms
PRED_TPOT_DELTA_MS = (-1.5, -0.7)
# time to first token p50 at concurrency 1: default minus launch-off, ms,
# and the default over vLLM
PRED_TTFT_C1_DELTA_MS = (-3.0, 3.0)
PRED_TTFT_C1_OVER_VLLM = (1.20, 1.45)
# vLLM's tokens/s against the 12-08 session's mean, by concurrency
PRED_VLLM_VS_1208 = (0.96, 1.04)
VLLM_1208 = "results/plain_t4_summary.json"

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
    return stats(tps(runs)) | {
        "ttft_p50_ms": _mean(runs, "ttft_p50_ms"),
        "tpot_p50_ms": _mean(runs, "tpot_p50_ms"),
        "errors": sum(r.get("errors", 0) for r in runs),
        "fused_attn": _info(d, ARMS[name], c).get("fused_attn"),
        "gpu": gpu_during(runs),
        "self_text": same_text(runs, runs),
    }


def cell(d: dict | None, c: int) -> dict | None:
    a = {n: arm(d, n, c) for n in ARMS}
    if any(v is None for v in a.values()):
        return None
    dflt, unf, vllm = a["default"], a["unfused"], a["vllm"]
    return a | {
        "default_over_unfused": dflt["mean"] / unf["mean"],
        "default_unfused_apart": apart(dflt, unf),
        "default_over_vllm": dflt["mean"] / vllm["mean"],
        "default_vllm_apart": apart(dflt, vllm),
        "unfused_over_vllm": unf["mean"] / vllm["mean"],
        "tpot_delta_ms": dflt["tpot_p50_ms"] - unf["tpot_p50_ms"],
        "ttft_delta_ms": dflt["ttft_p50_ms"] - unf["ttft_p50_ms"],
        "ttft_default_over_vllm": dflt["ttft_p50_ms"] / vllm["ttft_p50_ms"],
        "default_unfused_text": same_text(
            runs_of(d, ARMS["default"], c), runs_of(d, ARMS["unfused"], c)
        ),
    }


def session(directory: str) -> dict:
    files = {o: _load(os.path.join(directory, f"short_fd_{o}.json")) for o in ORDERS}
    cells = {
        str(c): {o: cell(files[o], c) for o in ORDERS if cell(files[o], c)}
        for c in CONCURRENCY
    }
    envs = {o: (d or {}).get("environment", {}) for o, d in files.items()}
    rcs = {
        o: (_load(os.path.join(directory, f"short_fd_{o}.result.json")) or {}).get("rc")
        for o in ORDERS
    }
    return {
        "setup": _load(os.path.join(directory, "setup.result.json")),
        "cuda": _load(os.path.join(directory, "cuda.result.json")),
        "gate_rc": (_load(os.path.join(directory, "fused_gate.result.json")) or {}).get(
            "rc"
        ),
        "gate": _load(os.path.join(directory, "fused_gate.json")),
        "rc": rcs,
        "git": {o: e.get("git") for o, e in envs.items()},
        "git_dirty": {o: e.get("git_dirty") for o, e in envs.items()},
        "vllm": {o: e.get("vllm") for o, e in envs.items()},
        "gpu": {o: e.get("gpu") for o, e in envs.items()},
        "variable_in_env": {
            o: "NANOSERVE_FUSED_ATTN" in (e.get("nanoserve_env") or {})
            for o, e in envs.items()
        },
        "complete": {o: bool((files[o] or {}).get("complete")) for o in ORDERS},
        "cells": cells,
    }


def _each(s: dict, c: int):
    return [s["cells"][str(c)].get(o) for o in ORDERS]


def _all_cells(s: dict):
    return [x for c in CONCURRENCY for x in _each(s, c)]


def gate_ok(s: dict) -> bool:
    """The kernel tests ran on the card without a skip and every gate cell
    passed, in this session at the measured commit."""
    g, cuda = s.get("gate") or {}, s.get("cuda") or {}
    cells = g.get("cells") or []
    return bool(
        cuda.get("rc") == 0
        and cuda.get("tests", 0) > 0
        and not cuda.get("skipped")
        and s.get("gate_rc") == 0
        and g.get("all_pass") is True
        and g.get("variable_unset") is True
        and len(cells) == GATE_CELLS
        and all(c.get("pass") is True for c in cells)
    )


def valid(s: dict) -> bool:
    """Item 1: one clean commit, vLLM 0.34.0, a T4, both sessions complete
    with rc 0, three runs and no errors in every cell, the variable in no
    environment, and each nanoserve arm reporting the flag it should."""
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
        and all(x[n]["fused_attn"] == f for x in cells for n, f in FLAGS.items())
    )


def _band_item(s: dict, key: str, bands: dict) -> dict:
    got = {str(c): [x[key] if x else None for x in _each(s, c)] for c in CONCURRENCY}
    return {
        "measured": got,
        "hit": all(_in(v, bands[c]) for c in CONCURRENCY for v in got[str(c)]),
    }


def predict(s: dict, vllm_1208: dict | None = None) -> dict:
    """The prediction's items against the session. An item is hit only when
    it holds in each order; `complete` is False while any cell is missing,
    and then nothing is scored."""
    complete = all(x is not None for x in _all_cells(s))
    if not complete:
        return {"complete": False, "items": {}, "hits": None}
    items: dict = {
        "1": {"hit": valid(s)},
        "2": {"hit": gate_ok(s)},
        "3": _band_item(s, "default_over_unfused", PRED_DEFAULT_OVER_UNFUSED),
        "4": _band_item(s, "unfused_over_vllm", PRED_UNFUSED_OVER_VLLM),
        "5": _band_item(s, "default_over_vllm", PRED_DEFAULT_OVER_VLLM),
        "6": _band_item(
            s, "tpot_delta_ms", {c: PRED_TPOT_DELTA_MS for c in CONCURRENCY}
        ),
    }
    items["3"]["apart_at_8"] = [x["default_unfused_apart"] for x in _each(s, 8)]
    items["3"]["hit"] = items["3"]["hit"] and all(items["3"]["apart_at_8"])
    c1 = _each(s, 1)
    items["7"] = {
        "measured": {
            "delta_ms": [x["ttft_delta_ms"] for x in c1],
            "default_over_vllm": [x["ttft_default_over_vllm"] for x in c1],
        },
        "hit": all(
            _in(x["ttft_delta_ms"], PRED_TTFT_C1_DELTA_MS)
            and _in(x["ttft_default_over_vllm"], PRED_TTFT_C1_OVER_VLLM)
            for x in c1
        ),
    }
    text = [x["default_unfused_text"] for x in c1]
    items["8"] = {
        "measured": text,
        "hit": all(t["prompts"] > 0 and t["same"] == t["prompts"] for t in text),
    }
    rows = scoreboard(s)
    items["9"] = {
        "measured": {k: rows[k]["met"] for k in ("c8", "ttft")},
        "hit": rows["c8"]["met"] is True and rows["ttft"]["met"] is False,
    }
    if vllm_1208 is not None:
        ref = vllm_1208["cells"]["short"]
        got = {
            str(c): [
                x["vllm"]["mean"] / ref[o]["vllm"][str(c)]["mean"]
                for o, x in zip(ORDERS, _each(s, c))
            ]
            for c in CONCURRENCY
        }
        items["10"] = {
            "measured": got,
            "hit": all(_in(v, PRED_VLLM_VS_1208) for vs in got.values() for v in vs),
        }
    return {
        "complete": True,
        "items": items,
        "hits": sum(1 for i in items.values() if i["hit"]),
    }


def scoreboard(s: dict) -> dict:
    """The three roadmap rows this workload decides, each met only when it
    is met in each order with the engine's defaults."""
    c8 = [x["default_over_vllm"] for x in _each(s, 8)]
    c1 = [x["default_over_vllm"] for x in _each(s, 1)]
    ttft = [x["ttft_default_over_vllm"] for x in _each(s, 1)]
    return {
        "c8": {"target": TARGET_C8, "measured": c8, "met": min(c8) >= TARGET_C8},
        "c1": {"target": TARGET_C1, "measured": c1, "met": min(c1) >= TARGET_C1},
        "ttft": {
            "target": TARGET_TTFT,
            "measured": ttft,
            "met": max(ttft) <= TARGET_TTFT,
        },
    }


def decide(s: dict) -> dict:
    """The rule written with the prediction. The default is reverted when
    the gate fails, or when at some concurrency the default is slower than
    the launch-off engine with the ranges apart in each order. A gain is
    claimed at a concurrency only where the default is faster with the
    ranges apart in each order."""
    if any(x is None for x in _all_cells(s)):
        return {"complete": False}
    lost, gained = [], []
    for c in CONCURRENCY:
        xs = _each(s, c)
        if all(x["default_unfused_apart"] for x in xs):
            if all(x["default_over_unfused"] < 1 for x in xs):
                lost.append(c)
            if all(x["default_over_unfused"] > 1 for x in xs):
                gained.append(c)
    ok = gate_ok(s)
    return {
        "complete": True,
        "gate": ok,
        "slower_in_each_order_at": lost,
        "gain_claimed_at": gained,
        "default": "stays" if ok and not lost else "reverted",
    }


def summarize(directory: str, vllm_1208_path: str | None = VLLM_1208) -> dict:
    s = session(directory)
    ref = _load(vllm_1208_path) if vllm_1208_path else None
    done = all(x is not None for x in _all_cells(s))
    return {
        "session": s,
        "predict": predict(s, ref),
        "decide": decide(s),
        "scoreboard": scoreboard(s) if done else None,
    }


def _r(v, n=3):
    return "n/a" if v is None else f"{v:.{n}f}"


def render(out: dict) -> str:
    s = out["session"]
    lines = [
        "| Concurrency | Order | vLLM tok/s | default tok/s | launch off tok/s "
        "| default/off | apart | default/vLLM | off/vLLM | TPOT default − off, ms "
        "| TTFT default, off, vLLM, ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in CONCURRENCY:
        for o in ORDERS:
            x = s["cells"][str(c)].get(o)
            if not x:
                lines.append(f"| {c} | {o.replace('_', ' ')} | missing |||||||||")
                continue
            lines.append(
                f"| {c} | {o.replace('_', ' ')} | {_r(x['vllm']['mean'], 1)} "
                f"| {_r(x['default']['mean'], 1)} | {_r(x['unfused']['mean'], 1)} "
                f"| {_r(x['default_over_unfused'])} "
                f"| {'yes' if x['default_unfused_apart'] else 'no'} "
                f"| {_r(x['default_over_vllm'])} | {_r(x['unfused_over_vllm'])} "
                f"| {_r(x['tpot_delta_ms'], 2)} "
                f"| {_r(x['default']['ttft_p50_ms'], 1)}, "
                f"{_r(x['unfused']['ttft_p50_ms'], 1)}, "
                f"{_r(x['vllm']['ttft_p50_ms'], 1)} |"
            )
    p = out["predict"]
    lines += ["", "| Item | Verdict |", "|---|---|"]
    for k, i in p["items"].items():
        lines.append(f"| {k} | {'hit' if i['hit'] else 'miss'} |")
    lines += ["", "decision: " + json.dumps(out["decide"])]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("directory")
    p.add_argument("--out")
    p.add_argument("--md")
    a = p.parse_args(argv)
    out = summarize(a.directory)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    md = render(out)
    if a.md:
        with open(a.md, "w") as f:
            f.write(md)
    print(md)
    return 0 if out["predict"]["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
