"""Scores the local-argmax session on two T4s (docs/tp_local_argmax_t4.md,
"The prediction") from the files scripts/kaggle_tp_local_argmax.py writes:

    python -m bench.tp_local_argmax_summary results/tp_local_argmax_t4/session \
        --out results/tp_local_argmax_t4/summary.json

nanoserve against nanoserve on one host, the local argmax off (A) and on
(B), Qwen2.5-7B-Instruct on two GPUs, concurrency 32:

    step_off_1, step_on_1, step_on_2, step_off_2   bench.tp_stepprof, A B B A:
        per-step GPU busy time and kernel time by kind over a profiled window
        of 20 decode steps, the clean pass's step wall time, pass 1's tokens
    round_1 (A then B), round_2 (B then A)          bench.compare, served:
        TPOT p50 and tok/s per run, the greedy texts, GPU 0's clocks per run

The saving is the mean of the two A runs less the mean of the two B runs, so
a drift that is linear in time cancels. vLLM is not in this session.
Everything here is frozen with the prediction, before the session.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics

from bench.tp7b_gap_rep_summary import gpu_window, read_gpu_csv
from bench.tp7b_vllm_summary import cell_stats, first_texts, gate

STEPS = ("step_off_1", "step_on_1", "step_on_2", "step_off_2")
ON_STEPS = ("step_on_1", "step_on_2")
OFF_STEPS = ("step_off_1", "step_off_2")
# adjacent pairs in time: each B run against the A run beside it
PAIRS = (("step_off_1", "step_on_1"), ("step_off_2", "step_on_2"))
ROUNDS = {"round_1": "off_first", "round_2": "on_first"}
OFF, ON = "off", "on"
OFF_LOG = "nanoserve_default_tp_c32.log"
ON_LOG = "nanoserve_default_tp_la_c32.log"
SPLIT, LOCAL = "VocabParallelHead", "LocalArgmaxHead"
HEAD_SHAPE = [76032, 3584]
HEAD_LINE = re.compile(r"^nanoserve tp rank (\d+)/(\d+): lm_head (\w+)", re.M)
# bench.tp_stepprof's defaults as the session runs it: 3 passes of 32 rows,
# 128 tokens each, so 127 decode steps a pass
PASSES, MAX_TOKENS = 3, 128
IDS_STEPS = PASSES * (MAX_TOKENS - 1)
# the prediction's bands (docs/tp_local_argmax_t4.md)
GATHER_OFF_BAND_MS = (1.2, 2.0)
GATHER_ON_MAX_MS = 0.20
BUSY_SAVED_BAND_MS = (1.0, 2.0)
WALL_SAVED_BAND_MS = (0.5, 2.5)
TPOT_SAVED_BAND_MS = (0.5, 2.5)
TOKS_RATIO_BAND = (1.01, 1.05)
# the verdicts' threshold: a saving under this is not called a saving
SAVES_MIN_MS = 0.5


def arm(server: str) -> str | None:
    """A served cell's arm by its name (bench.compare's nanoserve_spec)."""
    if not server.startswith("nanoserve/"):
        return None
    if server.endswith("+tp2+local_argmax"):
        return ON
    if server.endswith("+tp2"):
        return OFF
    return None


def heads(log: str | None) -> dict[str, list[str]]:
    """rank -> the head kinds one served log printed for it."""
    seen: dict[int, set] = {}
    for rank, world, kind in HEAD_LINE.findall(log or ""):
        seen.setdefault(int(rank), set()).add(
            kind if world == "2" else f"{kind}@{world}"
        )
    return {str(k): sorted(v) for k, v in sorted(seen.items())}


def heads_ok(h: dict, which: str) -> bool:
    """Both ranks printed the split head; the B arm's ranks also printed the
    local-argmax head that replaced it, the A arm's nothing else."""
    want = [LOCAL, SPLIT] if which == ON else [SPLIT]
    return set(h) == {"0", "1"} and all(v == want for v in h.values())


def step_run(d: dict | None, which: str) -> dict:
    """One bench.tp_stepprof run: its validity and its per-rank figures."""
    d = d or {}
    ranks = d.get("ranks") or {}
    summ = d.get("summary") or {}
    r0, r1 = ranks.get("0") or {}, ranks.get("1") or {}
    on = which == ON
    per = {}
    for rk in ("0", "1"):
        s = summ.get(rk) or {}
        kinds = s.get("window_kind_ms") or {}
        per[rk] = {
            "busy_ms": (s.get("window_busy_ms") or {}).get("mean"),
            "wall_ms": (s.get("clean_step_ms") or {}).get("mean"),
            "allgather_ms": kinds.get("allgather", 0.0),
            "sampling_ms": kinds.get("sampling", 0.0),
            "other_ms": kinds.get("other", 0.0),
            "inside": s.get("window_inside_decode"),
            "window_steps": s.get("window_steps"),
        }
    checks = {
        "exit": d.get("exitcodes") == [0, 0],
        "mismatches": r1.get("mismatches") == 0,
        "passes_equal": r0.get("passes_equal") is True,
        "inside": all(per[k]["inside"] is True for k in per),
        "window": all(per[k]["window_steps"] == 20 for k in per),
        "head_before": all(
            (ranks.get(k) or {}).get("lm_head") == [SPLIT, HEAD_SHAPE]
            for k in ("0", "1")
        ),
        "head_after": all(
            (ranks.get(k) or {}).get("lm_head_after") == (LOCAL if on else SPLIT)
            for k in ("0", "1")
        ),
        "local_argmax": r0.get("local_argmax") is on,
        "ids_steps": r0.get("ids_steps") == (IDS_STEPS if on else 0),
        "alt_steps": r0.get("alt_steps") == (IDS_STEPS if on else 0),
        "figures": all(
            per[k][f] is not None for k in per for f in ("busy_ms", "wall_ms")
        ),
    }
    return {
        "valid": all(checks.values()),
        "checks": checks,
        "ranks": per,
        "tokens": r0.get("tokens"),
        "ids_steps": r0.get("ids_steps"),
        "alt_steps": r0.get("alt_steps"),
        "graph_steps": r0.get("graph_steps"),
    }


def mean_ranks(run: dict, f: str) -> float:
    return statistics.fmean(run["ranks"][k][f] for k in ("0", "1"))


def saved(runs: dict, f: str) -> float:
    """Mean of the A runs less mean of the B runs, each the mean of its two
    ranks: positive when the local argmax is faster."""
    return statistics.fmean(
        mean_ranks(runs[k], f) for k in OFF_STEPS
    ) - statistics.fmean(mean_ranks(runs[k], f) for k in ON_STEPS)


def score_round(d: dict | None, logs: dict[str, str | None]) -> dict:
    d = d or {}
    cells = {arm(c["server"]): c for c in d.get("cells") or []}
    if OFF not in cells or ON not in cells:
        return {"valid": False, "why": f"cells {sorted(map(str, cells))}"}
    off, on = cell_stats(cells[OFF]), cell_stats(cells[ON])
    h = {OFF: heads(logs.get(OFF_LOG)), ON: heads(logs.get(ON_LOG))}
    g = gate(first_texts(cells[OFF]), first_texts(cells[ON]))
    return {
        "valid": off["valid"] and on["valid"] and bool(d.get("complete")),
        "heads": h,
        "heads_ok": heads_ok(h[OFF], OFF) and heads_ok(h[ON], ON),
        "off": off,
        "on": on,
        "tpot_runs_ms": {
            k: [r["tpot_p50_ms"] for r in cells[k].get("runs") or []] for k in (OFF, ON)
        },
        "tok_s_runs": {
            k: [r["tokens_per_s"] for r in cells[k].get("runs") or []]
            for k in (OFF, ON)
        },
        "gpu0_sm_mhz_runs": {
            k: [
                (r.get("gpu_during") or {}).get("sm_mhz_mean")
                for r in cells[k].get("runs") or []
            ]
            for k in (OFF, ON)
        },
        "gate": g,
    }


def score(
    steps: dict[str, dict | None],
    rounds: dict[str, dict | None],
    logs: dict[str, dict[str, str | None]],
    setup: dict | None,
    tests_ok: bool | None,
    stamps: dict[str, dict] | None = None,
    gpu_rows: list[dict] | None = None,
) -> dict:
    runs = {k: step_run(steps.get(k), ON if k in ON_STEPS else OFF) for k in STEPS}
    rds = {k: score_round(rounds.get(k), logs.get(k) or {}) for k in ROUNDS}
    setup = setup or {}
    setup_ok = (
        bool(setup.get("sha"))
        and setup.get("sha") == setup.get("sha_pinned")
        and setup.get("dirty") == ""
        and not any(v for k, v in setup.items() if k.startswith("rc_"))
        # the split head on for both arms, the switch off by default
        and setup.get("vocab_head_on") == "True"
        and setup.get("local_argmax_on") == "False"
    )
    toks = [runs[k]["tokens"] for k in STEPS]
    tokens_equal = toks[0] is not None and all(t == toks[0] for t in toks)
    steps_ok = all(runs[k]["valid"] for k in STEPS) and tokens_equal
    rounds_ok = all(
        r["valid"] and r["heads_ok"] and r["gate"]["ok"] for r in rds.values()
    )
    called = setup_ok and bool(tests_ok) and steps_ok and rounds_ok
    res: dict = {
        "called": called,
        "setup_ok": setup_ok,
        "tests_ok": bool(tests_ok),
        "steps_ok": steps_ok,
        "tokens_equal": tokens_equal,
        "rounds_ok": rounds_ok,
        "steps": {
            k: {x: v for x, v in runs[k].items() if x != "tokens"} for k in STEPS
        },
        "rounds": rds,
    }
    rows = gpu_rows or []
    stamps = stamps or {}
    res["clocks"] = {
        k: gpu_window(
            rows,
            (stamps.get(k) or {}).get("smi_start"),
            (stamps.get(k) or {}).get("smi_end"),
        )  # fmt: skip
        for k in (*STEPS, *ROUNDS)
    }
    if not (setup_ok and tests_ok and steps_ok):
        res["verdict"] = "not called"
        res["served_verdict"] = "not called"
        res["items"] = {}
        res["items_hit"] = 0
        return res
    busy = saved(runs, "busy_ms")
    wall = saved(runs, "wall_ms")
    pairs = {
        f"{a}-{b}": {
            rk: runs[a]["ranks"][rk]["busy_ms"] - runs[b]["ranks"][rk]["busy_ms"]
            for rk in ("0", "1")
        }
        for a, b in PAIRS
    }
    gather = {k: mean_ranks(runs[k], "allgather_ms") for k in STEPS}
    res.update(
        {
            "busy_saved_ms": busy,
            "wall_saved_ms": wall,
            "busy_pairs_ms": pairs,
            "allgather_ms": gather,
            "busy_ms": {k: mean_ranks(runs[k], "busy_ms") for k in STEPS},
            "wall_ms": {k: mean_ranks(runs[k], "wall_ms") for k in STEPS},
        }
    )
    pairs_pos = all(v > 0 for p in pairs.values() for v in p.values())
    items = {
        "1_called": called,
        "2_gather_kernel_time": all(
            GATHER_OFF_BAND_MS[0] <= gather[k] <= GATHER_OFF_BAND_MS[1]
            for k in OFF_STEPS
        )
        and all(gather[k] <= GATHER_ON_MAX_MS for k in ON_STEPS),
        "3_busy_saved_in_band": BUSY_SAVED_BAND_MS[0] <= busy <= BUSY_SAVED_BAND_MS[1],
        "4_busy_pairs_positive_both_ranks": pairs_pos,
        "5_wall_saved_in_band": WALL_SAVED_BAND_MS[0] <= wall <= WALL_SAVED_BAND_MS[1],
    }
    if rounds_ok:
        tp_off = [x for r in rds.values() for x in r["tpot_runs_ms"][OFF]]
        tp_on = [x for r in rds.values() for x in r["tpot_runs_ms"][ON]]
        ts_off = [x for r in rds.values() for x in r["tok_s_runs"][OFF]]
        ts_on = [x for r in rds.values() for x in r["tok_s_runs"][ON]]
        tpot = statistics.fmean(tp_off) - statistics.fmean(tp_on)
        ratio = statistics.fmean(ts_on) / statistics.fmean(ts_off)
        per_round = {
            k: statistics.fmean(r["tpot_runs_ms"][OFF])
            - statistics.fmean(r["tpot_runs_ms"][ON])
            for k, r in rds.items()
        }
        res.update(
            {
                "tpot_saved_ms": tpot,
                "tpot_saved_by_round_ms": per_round,
                "tok_s_ratio": ratio,
            }
        )
        items["6_tpot_saved_in_band_and_both_rounds"] = TPOT_SAVED_BAND_MS[
            0
        ] <= tpot <= TPOT_SAVED_BAND_MS[1] and all(v > 0 for v in per_round.values())
        items["7_tok_s_ratio_in_band"] = (
            TOKS_RATIO_BAND[0] <= ratio <= TOKS_RATIO_BAND[1]
        )
        res["served_verdict"] = (
            "faster served"
            if tpot >= SAVES_MIN_MS and all(v > 0 for v in per_round.values())
            else "not measurably faster served"
        )
    else:
        items["6_tpot_saved_in_band_and_both_rounds"] = False
        items["7_tok_s_ratio_in_band"] = False
        res["served_verdict"] = "not called"
    res["verdict"] = (
        "saves GPU time"
        if busy >= SAVES_MIN_MS and pairs_pos
        else "no measurable saving"
    )
    res["items"] = items
    res["items_hit"] = sum(bool(v) for v in items.values())
    return res


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def _json(path: str) -> dict | None:
    text = _read(path)
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def load_dir(path: str):
    steps = {k: _json(os.path.join(path, f"{k}.json")) for k in STEPS}
    rounds = {k: _json(os.path.join(path, f"{k}.json")) for k in ROUNDS}
    logs = {
        k: {n: _read(os.path.join(path, "logs", k, n)) for n in (OFF_LOG, ON_LOG)}
        for k in ROUNDS
    }
    setup = _json(os.path.join(path, "setup.result.json"))
    tests = _json(os.path.join(path, "tests.result.json")) or {}
    stamps = {
        k: _json(os.path.join(path, f"{k}.result.json")) or {}
        for k in (*STEPS, *ROUNDS)
    }
    csv_text = _read(os.path.join(path, "gpu.csv")) or ""
    return steps, rounds, logs, setup, tests.get("ok"), stamps, read_gpu_csv(csv_text)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("dir")
    p.add_argument("--out")
    a = p.parse_args(argv)
    res = score(*load_dir(a.dir))
    text = json.dumps(res, indent=1, sort_keys=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    if res["verdict"] == "not called":
        print("verdict: not called")
    else:
        print(
            f"verdict: {res['verdict']}; busy saved {res['busy_saved_ms']:.2f} ms; "
            f"wall saved {res['wall_saved_ms']:.2f} ms; served: {res['served_verdict']}; "
            f"items {res['items_hit']}/{len(res['items'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
