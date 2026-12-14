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
- ``predict``: items 1-4 of the prediction, held or missed, from one scored
  session's four files.
- ``outcome``: ``predict`` for each scored session (the first named is the
  scored one), whether they agree, and each run's first-token and per-token
  times.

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
    python -m bench.draftk_summary predict C1_VF.json C1_NF.json C4_VF.json C4_NF.json --out OUT.json
    python -m bench.draftk_summary outcome --session "NAME=DIR" [--session ...] --out OUT.json --md OUT.md
"""

from __future__ import annotations

import argparse
import json
import os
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


# the prediction's bands (docs/draftk.md, "Prediction" and its scoring
# addendum): item 2's ratio, item 3's tokens per step at the frozen k=12,
# item 4's mean step time at c1
PRED_RATIO = (0.97, 1.04)
PRED_TOKENS_PER_STEP = {"nanoserve": 5.45, "vllm": 5.20}
PRED_TOKENS_PER_STEP_TOL = 0.02
PRED_STEP_MS_C1 = {"nanoserve": (20.0, 22.5), "vllm": (19.0, 21.5)}
# what the scored session must contain (docs/draftk.md, "The picks, frozen"):
# concurrency 1 and 4, both orders each, NANOSERVE_RUNS=5 runs per cell
PRED_CONCURRENCY = {"1", "4"}
PRED_RUNS = 5


def predict(paths: list[str], runs: int = PRED_RUNS) -> dict[str, Any]:
    """Items 1-4 of the prediction over the scored session's files (one per
    concurrency and order, as score() takes them). Nothing holds unless the
    files cover both concurrencies in PRED_CONCURRENCY in both orders, with
    `runs` runs per server and file:

    1. no win at either concurrency: not score()["win"], with every
       concurrency complete (both orders);
    2. every per-order ratio of score() within PRED_RATIO;
    3. tokens per step of each server in each file (each concurrency and
       order on its own, counted as in cell_row) within
       PRED_TOKENS_PER_STEP_TOL of PRED_TOKENS_PER_STEP;
    4. each server's step time at c1, the mean of cell_row's per-run step_ms
       pooled over both orders' runs, within PRED_STEP_MS_C1."""
    sc = score(paths)
    concs = sc["concurrency"]
    complete = set(concs) == PRED_CONCURRENCY and all(
        v["complete"] for v in concs.values()
    )
    ratios = {
        f"c{c}_{o}": v[o]["ratio"]
        for c, v in concs.items()
        for o in ("vllm_first", "nanoserve_first")
        if o in v
    }
    tps: dict[str, float] = {}
    step_c1: dict[str, list[float]] = {"nanoserve": [], "vllm": []}
    for p in paths:
        order = "vllm_first" if "vllm_first" in p else "nanoserve_first"
        for c in load_cells([p]):
            r = cell_row(c)
            complete = complete and len(c["runs"]) == runs
            tps[f"{r['family']}_c{r['concurrency']}_{order}"] = r["tokens_per_step"]
            if r["concurrency"] == 1:
                step_c1[r["family"]].extend(r["step_ms"])
    lo, hi = PRED_RATIO
    step_mean = {f: statistics.mean(v) for f, v in step_c1.items() if v}
    items = {
        "1": {"holds": complete and not sc["win"], "win": sc["win"]},
        "2": {
            "holds": complete
            and len(ratios) == 4
            and all(lo <= v <= hi for v in ratios.values()),
            "ratios": ratios,
        },
        "3": {
            "holds": complete
            and len(tps) == 8
            and all(
                abs(v - PRED_TOKENS_PER_STEP[k.split("_")[0]])
                <= PRED_TOKENS_PER_STEP_TOL
                for k, v in tps.items()
            ),
            "tokens_per_step": tps,
        },
        "4": {
            "holds": complete
            and all(len(v) == 2 * runs for v in step_c1.values())
            and all(
                PRED_STEP_MS_C1[f][0] <= v <= PRED_STEP_MS_C1[f][1]
                for f, v in step_mean.items()
            ),
            "step_ms_c1_mean": step_mean,
        },
    }
    return {"complete": complete, "items": items, "score": sc}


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


ORDERS = ("vllm_first", "nanoserve_first")


def session_files(directory: str) -> list[str]:
    """The four score files of one scored session, in a fixed order."""
    return [
        os.path.join(directory, f"draftk_score_t4_c{c}_{o}.json")
        for c in sorted(PRED_CONCURRENCY)
        for o in ORDERS
    ]


def card(paths: list[str]) -> list[dict[str, Any]]:
    """What the harness sampled from the GPU while each server's runs were
    in flight (each run's gpu_during), pooled per concurrency and server
    over both orders: the SM clock, the power draw and the throttle reasons.
    `clock_ratio` is nanoserve's mean clock over vLLM's at that concurrency,
    and `clock_apart` says whether the two servers' per-run ranges are
    disjoint."""
    pooled: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for c in load_cells(paths):
        key = (c["concurrency"], family(c["server"]))
        pooled.setdefault(key, []).extend(r["gpu_during"] for r in c["runs"])
    rows = []
    for (conc, fam), g in sorted(pooled.items()):
        mhz = [x["sm_mhz_mean"] for x in g]
        rows.append(
            {
                "concurrency": conc,
                "family": fam,
                "runs": len(g),
                "sm_mhz_mean": statistics.fmean(mhz),
                "sm_mhz_min": min(mhz),
                "sm_mhz_max": max(mhz),
                "power_w_mean": statistics.fmean(x["power_w_mean"] for x in g),
                "throttle_seen": sorted({t for x in g for t in x["throttle_seen"]}),
                "throttle_share_min": min(x["throttle_share"] for x in g),
                "throttle_share_max": max(x["throttle_share"] for x in g),
            }
        )
    by = {(r["concurrency"], r["family"]): r for r in rows}
    for r in rows:
        n, v = (
            by.get((r["concurrency"], "nanoserve")),
            by.get((r["concurrency"], "vllm")),
        )
        if n and v:
            r["clock_ratio"] = n["sm_mhz_mean"] / v["sm_mhz_mean"]
            r["clock_apart"] = (
                n["sm_mhz_max"] < v["sm_mhz_min"] or v["sm_mhz_max"] < n["sm_mhz_min"]
            )
    return rows


def outcome(sessions: dict[str, str], runs: int = PRED_RUNS) -> dict[str, Any]:
    """predict() for each named session directory. The first name is the
    scored session; `agree` says whether every session returns the same
    held/missed for every item."""
    res = {name: predict(session_files(d), runs) for name, d in sessions.items()}
    for name, d in sessions.items():
        # per-run first-token and per-token times: where a ratio comes from
        timing = []
        for path in session_files(d):
            order = next(o for o in ORDERS if o in os.path.basename(path))
            for c in load_cells([path]):
                timing.append(
                    {
                        "concurrency": c["concurrency"],
                        "order": order,
                        "family": family(c["server"]),
                        "ttft_p50_ms": [r["ttft_p50_ms"] for r in c["runs"]],
                        "tpot_p50_ms": [r["tpot_p50_ms"] for r in c["runs"]],
                    }
                )
        res[name]["timing"] = timing
        res[name]["card"] = card(session_files(d))
    held = [{i: v["holds"] for i, v in r["items"].items()} for r in res.values()]
    return {
        "scored": next(iter(sessions)),
        "sessions": res,
        "agree": all(h == held[0] for h in held),
    }


def render_outcome(out: dict[str, Any]) -> str:
    names = list(out["sessions"])
    word = {True: "held", False: "missed"}
    lines = [
        "| Item | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for i in ("1", "2", "3", "4"):
        cells = " | ".join(word[out["sessions"][n]["items"][i]["holds"]] for n in names)
        lines.append(f"| {i} | {cells} |")
    lines += [
        "",
        "| Session | Concurrency | Order | nanoserve tok/s (runs) | mean "
        "| vLLM tok/s (runs) | mean | nanoserve / vLLM | verdict |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n in names:
        for c, v in sorted(out["sessions"][n]["score"]["concurrency"].items()):
            for o in ORDERS:
                if o not in v:
                    continue
                ns, vs = v[o]["nanoserve_tokens_per_s"], v[o]["vllm_tokens_per_s"]
                lines.append(
                    f"| {n} | {c} | {o.replace('_', ' ')} | "
                    f"{', '.join(f'{x:.1f}' for x in ns)} | {sum(ns) / len(ns):.1f} | "
                    f"{', '.join(f'{x:.1f}' for x in vs)} | {sum(vs) / len(vs):.1f} | "
                    f"{v[o]['ratio']:.3f} | {v['verdict']} |"
                )
    lines += [
        "",
        "| Session | Server | tokens/step (all four files) | step ms at c1 (10 runs) |",
        "|---|---|---|---|",
    ]
    for n in names:
        it = out["sessions"][n]["items"]
        for fam in ("nanoserve", "vllm"):
            tps = sorted(
                {
                    f"{v:.3f}"
                    for k, v in it["3"]["tokens_per_step"].items()
                    if k.startswith(fam)
                }
            )
            step = it["4"]["step_ms_c1_mean"].get(fam)
            lines.append(
                f"| {n} | {fam} | {', '.join(tps)} | "
                f"{'' if step is None else format(step, '.2f')} |"
            )
    lines += [
        "",
        "| Session | Concurrency | Order | Server | TTFT p50 ms by run | TPOT p50 ms by run |",
        "|---|---|---|---|---|---|",
    ]
    for n in names:
        for t in out["sessions"][n]["timing"]:
            lines.append(
                f"| {n} | {t['concurrency']} | {t['order'].replace('_', ' ')} | "
                f"{t['family']} | {', '.join(f'{x:.1f}' for x in t['ttft_p50_ms'])} | "
                f"{', '.join(f'{x:.2f}' for x in t['tpot_p50_ms'])} |"
            )
    lines += [
        "",
        "| Session | Concurrency | Server | SM clock MHz during runs, mean (range over 10 runs) "
        "| nanoserve / vLLM | power W | throttle (share of samples) |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in names:
        for r in out["sessions"][n]["card"]:
            ratio = f"{r['clock_ratio']:.3f}" if r["family"] == "nanoserve" else ""
            lo, hi = f"{r['throttle_share_min']:.2f}", f"{r['throttle_share_max']:.2f}"
            share = lo if lo == hi else f"{lo} to {hi}"
            lines.append(
                f"| {n} | {r['concurrency']} | {r['family']} | {r['sm_mhz_mean']:,.0f} "
                f"({r['sm_mhz_min']:,.0f} to {r['sm_mhz_max']:,.0f}) | {ratio} | "
                f"{r['power_w_mean']:.1f} | {', '.join(r['throttle_seen'])} "
                f"({share}) |"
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
    q = sub.add_parser("predict")
    q.add_argument("files", nargs="+")
    q.add_argument("--out", required=True)
    q.add_argument("--runs", type=int, default=PRED_RUNS)
    o = sub.add_parser("outcome")
    o.add_argument("--session", action="append", required=True, metavar="NAME=DIR")
    o.add_argument("--out", required=True)
    o.add_argument("--md", default=None)
    o.add_argument("--runs", type=int, default=PRED_RUNS)
    args = p.parse_args(argv)
    if args.cmd == "outcome":
        res = outcome(dict(s.split("=", 1) for s in args.session), args.runs)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        md = render_outcome(res)
        if args.md:
            with open(args.md, "w") as f:
                f.write(md)
        print(md)
    elif args.cmd == "curve":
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
        res = (
            score(args.files) if args.cmd == "score" else predict(args.files, args.runs)
        )
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
