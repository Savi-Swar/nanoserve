"""The draft-length sweep (docs/draftk.md): the k curve, the frozen picks, the score.

Three steps, each from committed bench.compare JSON:

- ``curve``: the tuning pass (two files, one run each per server and length).
  For every server family (vLLM n-gram, nanoserve spec_graph), concurrency
  and draft length k: tokens/s per run, accepted tokens, verify steps per
  request and the wall time of one verify step, so the step-cost-vs-k
  mechanism is visible whatever the verdict.
- ``pick``: each server's k per concurrency, by the rule written before the
  tuning pass ran: the k with the highest mean tokens/s over its two tuning
  runs.
- ``score``: the fresh runs at the frozen picks, both server orders, against
  the prediction's verdict rule.

Verify steps come from the speculation counters. nanoserve cuts every draft
to the tokens a request may still emit, so a step commits its accepted
tokens plus one and steps = output tokens - requests (each request's first
token comes from prefill) - accepted, exactly. vLLM does not cut the last
drafts of a request, so its accepted counter also counts tokens past
max_tokens (in results/beat_policy_t4_*.json that formula gives 53.1 steps
per request against 56.3 drafts); its steps are its drafts counter
(vllm:spec_decode_num_drafts_total), which equals bench/draft_sim.py's
replay of vLLM's lookup there (1,803 per run). A vLLM step with no draft is
not counted, so that is a lower bound; the accepted-based count is kept
beside it. Step time is a request's decode time (first token to last) over
its verify steps, averaged over requests, from the per-request samples, with
a request's steps taken as its share of the run's.

    python -m bench.draftk_summary curve PASS_A.json PASS_B.json --out OUT.json --md OUT.md
    python -m bench.draftk_summary score C1_VF.json C1_NF.json C4_VF.json C4_NF.json --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from typing import Any

ACCEPTED = {
    "vllm": "vllm:spec_decode_num_accepted_tokens_total",
    "nanoserve": "nanoserve_spec_accepted_tokens_total",
}
VLLM_DRAFTS = "vllm:spec_decode_num_drafts_total"
# the target of the roadmap: nanoserve at 1.15x vLLM's tokens/s
TARGET = 1.15


def family(server: str) -> str:
    return "vllm" if server.startswith("vllm") else "nanoserve"


def draft_k(server: str) -> int:
    """'vllm/cuda+ngram+k12' -> 12; 'nanoserve/spec_graph+k16+earliest2-6' -> 16."""
    m = re.search(r"\+k(\d+)(?:\+|$)", server)
    if not m:
        raise ValueError(f"no +kN in server name {server!r}")
    return int(m.group(1))


def load_cells(paths: list[str]) -> list[dict[str, Any]]:
    cells = []
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        for c in d["cells"]:
            cells.append({**c, "file": p})
    return cells


def _step_ms(run: dict[str, Any], steps_per_token: float) -> float:
    """Mean over requests of decode time / own verify steps. Steps are not
    counted per request, so a request's are its output tokens after the
    first times the cell's steps per committed token."""
    vals = []
    for s in run["samples"]:
        if s.get("error") or s["completion_tokens"] < 2:
            continue
        steps = (s["completion_tokens"] - 1) * steps_per_token
        if steps > 0:
            vals.append(1000 * (s["t_end"] - s["t_first"]) / steps)
    return statistics.mean(vals)


def cell_row(c: dict[str, Any]) -> dict[str, Any]:
    """One server, length and concurrency, over its runs in one file."""
    fam = family(c["server"])
    runs = c["runs"]
    ctr = c.get("spec_counters") or {}
    acc = ctr.get(ACCEPTED[fam])
    if acc is None or (fam == "vllm" and VLLM_DRAFTS not in ctr):
        raise ValueError(f"{c['server']} c{c['concurrency']}: no speculation counters")
    out = sum(r["completion_tokens"] for r in runs)
    reqs = sum(r["requests"] for r in runs)
    committed = out - reqs  # tokens after each request's first
    by_accepted = committed - acc
    steps = ctr[VLLM_DRAFTS] if fam == "vllm" else by_accepted
    return {
        "family": fam,
        "k": draft_k(c["server"]),
        "concurrency": c["concurrency"],
        "server": c["server"],
        "file": c["file"],
        "tokens_per_s": [r["tokens_per_s"] for r in runs],
        "ttft_p50_ms": [r["ttft_p50_ms"] for r in runs],
        "accepted": acc,
        "steps_per_request": steps / reqs,
        "steps_per_request_by_accepted": by_accepted / reqs,
        "tokens_per_step": committed / steps,
        "step_ms": [_step_ms(r, steps / committed) for r in runs],
        "errors": sum(r["errors"] for r in runs),
    }


def curve(paths: list[str]) -> list[dict[str, Any]]:
    """Tuning-pass rows pooled over the files, one per (family, C, k)."""
    rows: dict[tuple, list[dict]] = {}
    for c in load_cells(paths):
        r = cell_row(c)
        rows.setdefault((r["family"], r["concurrency"], r["k"]), []).append(r)
    out = []
    for (fam, conc, k), rs in sorted(rows.items()):
        tps = [v for r in rs for v in r["tokens_per_s"]]
        step = [v for r in rs for v in r["step_ms"]]
        out.append(
            {
                "family": fam,
                "concurrency": conc,
                "k": k,
                "runs": len(tps),
                "tokens_per_s": tps,
                "tokens_per_s_mean": statistics.mean(tps),
                "step_ms": step,
                "step_ms_mean": statistics.mean(step),
                "steps_per_request": [r["steps_per_request"] for r in rs],
                "tokens_per_step": [r["tokens_per_step"] for r in rs],
                "ttft_p50_ms": [v for r in rs for v in r["ttft_p50_ms"]],
                "errors": sum(r["errors"] for r in rs),
            }
        )
    return out


def pick(rows: list[dict[str, Any]]) -> dict[int, dict[str, int]]:
    """The rule fixed before tuning: per concurrency and server, the k with the
    highest mean tokens/s over its tuning runs (the smaller k on an exact tie)."""
    best: dict[int, dict[str, tuple[float, int]]] = {}
    for r in rows:
        cur = best.setdefault(r["concurrency"], {}).get(r["family"])
        cand = (r["tokens_per_s_mean"], -r["k"])
        if cur is None or cand > cur:
            best[r["concurrency"]][r["family"]] = cand
    return {
        c: {fam: -v[1] for fam, v in sorted(d.items())} for c, d in sorted(best.items())
    }


def score(paths: list[str]) -> dict[str, Any]:
    """Per concurrency and order: nanoserve mean tokens/s over vLLM's, and
    whether the min-max ranges are apart. A win at a concurrency needs the
    ratio at or above TARGET in both orders with nanoserve's range above
    vLLM's in both."""
    by_c: dict[int, dict[str, Any]] = {}
    for p in paths:
        order = "vllm_first" if "vllm_first" in p else "nanoserve_first"
        cells = {family(c["server"]): c for c in load_cells([p])}
        n, v = cells["nanoserve"], cells["vllm"]
        conc = n["concurrency"]
        nt = [r["tokens_per_s"] for r in n["runs"]]
        vt = [r["tokens_per_s"] for r in v["runs"]]
        by_c.setdefault(conc, {})[order] = {
            "nanoserve": n["server"],
            "vllm": v["server"],
            "nanoserve_tokens_per_s": nt,
            "vllm_tokens_per_s": vt,
            "ratio": statistics.mean(nt) / statistics.mean(vt),
            "nanoserve_above_apart": min(nt) > max(vt),
            "vllm_above_apart": min(vt) > max(nt),
        }
    out: dict[str, Any] = {"target": TARGET, "concurrency": {}}
    for conc, orders in sorted(by_c.items()):
        both = [orders[o] for o in ("vllm_first", "nanoserve_first") if o in orders]
        complete = len(both) == 2
        win = complete and all(
            o["ratio"] >= TARGET and o["nanoserve_above_apart"] for o in both
        )
        lead = complete and all(o["nanoserve_above_apart"] for o in both)
        behind = complete and all(o["vllm_above_apart"] for o in both)
        out["concurrency"][str(conc)] = {
            **orders,
            "complete": complete,
            "win": win,
            "verdict": "win"
            if win
            else "lead below target"
            if lead
            else "behind"
            if behind
            else "level"
            if complete
            else "incomplete",
        }
    out["win"] = any(v["win"] for v in out["concurrency"].values())
    return out


def render_curve(rows: list[dict[str, Any]], picks: dict[int, dict[str, int]]) -> str:
    lines = [
        "| Concurrency | Server | k | tok/s (runs) | mean | verify steps/request "
        "| tokens/step | step ms (mean) | picked |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        runs = ", ".join(f"{v:.1f}" for v in r["tokens_per_s"])
        spr = ", ".join(f"{v:.1f}" for v in r["steps_per_request"])
        tps = ", ".join(f"{v:.2f}" for v in r["tokens_per_step"])
        picked = "yes" if picks[r["concurrency"]][r["family"]] == r["k"] else ""
        lines.append(
            f"| {r['concurrency']} | {r['family']} | {r['k']} | {runs} | "
            f"{r['tokens_per_s_mean']:.1f} | {spr} | {tps} | {r['step_ms_mean']:.2f} | {picked} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("curve")
    c.add_argument("files", nargs="+")
    c.add_argument("--out", required=True)
    c.add_argument("--md", default=None)
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    s.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.cmd == "curve":
        rows = curve(args.files)
        picks = pick(rows)
        res = {"files": args.files, "rows": rows, "picks": picks}
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        md = render_curve(rows, picks)
        if args.md:
            with open(args.md, "w") as f:
                f.write(md)
        print(md)
        print("picks:", json.dumps(picks))
    else:
        res = score(args.files)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
