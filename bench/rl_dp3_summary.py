"""D-P-3 (DECISIONS.md): the systems claim, measured inside training.

Reads only committed logs: RL session 1's in-loop steps (the nanoserve arm)
and RL session 2's three seeds (nanoserve alone). For each it reports, over
steps 1 on (step 0 left out, as session 1's scorer does):

- the weight sync time per step (median, quartiles, range), over steps that
  trained at least one row;
- rollout tokens per second: kept completion tokens / rollout seconds, per
  step;
- the step time, and the sync's share of the median step.

The ratios against Hugging Face `generate` stay session 1's: session 2 has
no Hugging Face arm, so nothing here is a new ratio.

    python -m bench.rl_dp3_summary            # writes results/rl_dp3_systems/systems.json
    python -m bench.rl_dp3_summary --check    # the committed file matches
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S1_STEPS = "results/rl_s1_t4/session/inloop/steps.jsonl"
S1_SUMMARY = "results/rl_s1_t4/summary.json"
S2_STEPS = "results/rl_s2_t4/seed{k}/train/steps.jsonl"
SEEDS = (0, 1, 2)
OUT = "results/rl_dp3_systems/systems.json"
FIRST_STEP = 1  # session 1's scorer leaves step 0 out of its means
DOC = "docs/rl_dp3_systems.md"
BEGIN, END = "<!-- dp3-table:begin -->", "<!-- dp3-table:end -->"


def _rows(rel: str) -> list[dict]:
    with open(ROOT / rel) as f:
        return [json.loads(line) for line in f if line.strip()]


def _sha(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def spread(xs: list[float]) -> dict:
    """Median, quartiles (statistics.quantiles, exclusive method), range, n."""
    xs = sorted(xs)
    q1, _, q3 = statistics.quantiles(xs, n=4)
    return {
        "median": statistics.median(xs),
        "q1": q1,
        "q3": q3,
        "min": xs[0],
        "max": xs[-1],
        "n": len(xs),
    }


def pearson(xs: list[float], ys: list[float]) -> float:
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5


def figures(rows: list[dict]) -> dict:
    use = [r for r in rows if r["step"] >= FIRST_STEP]
    tps = [r["rollout_tokens"] / r["rollout_s"] for r in use]
    lens = [r["completion_len_mean"] for r in use]
    sync = spread([r["sync_s"] for r in use if r["rows_trained"] > 0])
    step = spread([r["step_s"] for r in use])
    return {
        "steps": len(use),
        "sync_s": sync,
        "step_s": step,
        "rollout_s": spread([r["rollout_s"] for r in use]),
        "rollout_tok_s": spread(tps),
        "completion_len": spread(lens),
        "len_tok_s_corr": pearson(lens, tps),
        "len_rollout_s_corr": pearson(lens, [r["rollout_s"] for r in use]),
        "sync_share": sync["median"] / step["median"],
        "sync_share_step_max": max(r["sync_s"] / r["step_s"] for r in use),
    }


def compute() -> dict:
    s1 = [r for r in _rows(S1_STEPS) if r["extra"]["backend"] == "main"]
    s1sum = json.load(open(ROOT / S1_SUMMARY))
    s2 = {}
    for k in SEEDS:
        rows = _rows(S2_STEPS.format(k=k))
        if {r["extra"]["backend"] for r in rows} != {"main"}:
            raise ValueError(f"seed {k}: a step not on nanoserve")
        s2[f"seed{k}"] = figures(rows)
    files = [S1_STEPS, S1_SUMMARY] + [S2_STEPS.format(k=k) for k in SEEDS]
    return {
        "sources": {f: _sha(f) for f in files},
        "first_step": FIRST_STEP,
        "session1_nanoserve": figures(s1),
        "session1_ratios": {
            "rollout_inloop": s1sum["inloop"]["rollout_ratio"],
            "rollout_bench": s1sum["bench"]["ratio_median"],
            "step_inloop": s1sum["inloop"]["step_ratio"],
            "sync_s_median_all_steps": s1sum["inloop"]["sync_s_median"],
            "sync_share": s1sum["inloop"]["sync_share"],
        },
        "session2": s2,
    }


def _row(name: str, f: dict) -> str:
    t, s, st = f["rollout_tok_s"], f["sync_s"], f["step_s"]
    return (
        f"| {name} | {f['steps']} | {s['median']:.3f} ({s['min']:.3f} to {s['max']:.3f}) "
        f"| {100 * f['sync_share']:.2f}% "
        f"| {t['median']:,.0f} ({t['q1']:,.0f} to {t['q3']:,.0f}) "
        f"| {st['median']:.1f} ({st['q1']:.1f} to {st['q3']:.1f}) "
        f"| {f['completion_len']['median']:.0f} | {f['len_tok_s_corr']:.2f} |"
    )


def table(data: dict) -> str:
    lines = [
        "| Run | Steps | Sync s, median (range) | Sync share of the median step "
        "| Rollout tok/s, median (quartiles) | Step s, median (quartiles) "
        "| Completion length, median | Length vs tok/s, r |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        _row("Session 1, nanoserve arm", data["session1_nanoserve"]),
    ]
    for k in SEEDS:
        lines.append(_row(f"Session 2, seed {k}", data["session2"][f"seed{k}"]))
    return "\n".join(lines)


def doc_block(doc_text: str) -> str:
    a, b = doc_text.index(BEGIN) + len(BEGIN), doc_text.index(END)
    return doc_text[a:b].strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    data = compute()
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    out = ROOT / OUT
    if args.check:
        ok = out.exists() and out.read_text() == text
        ok = ok and doc_block((ROOT / DOC).read_text()) == table(data)
        print("ok" if ok else "stale: rerun python -m bench.rl_dp3_summary")
        return 0 if ok else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(table(data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
