"""Draft length and candidate count, replayed on CPU (docs/draftk.md, "Why").

bench/draft_sim.py's exact replay (greedy outputs, exact verification: a
drafting choice changes only how many verify steps a request takes) over
results/grounded_edit_ref_cpu.json, for:

- ``lengths``: the longest draft k, for nanoserve's served lookup
  (earliest2-6) and vLLM's (longest2-4: min 2, max 4, longest match);
- ``candidates``: up to N distinct drafts per step, each verified as extra
  rows, the step committing the longest accepted one. Rows are counted as a
  prefix tree (shared prefixes verified once) and flat.

    python -m bench.draftk_replay   # writes results/draftk/replay_cpu.json
"""

from __future__ import annotations

import json
import os

from bench.draft_sim import score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REFS = os.path.join(ROOT, "results", "grounded_edit_ref_cpu.json")
OUT = os.path.join(ROOT, "results", "draftk", "replay_cpu.json")
LENGTHS = (4, 8, 12, 16, 24, 32)
POLICIES = ("earliest2-6", "longest2-4")


def candidates(ctx: list[int], k: int, n: int, hi: int = 6, lo: int = 2) -> list:
    """Up to n distinct drafts of at most k tokens: the continuations after
    every earlier occurrence of the context's suffix, suffixes hi tokens long
    down to lo, longest first, earliest occurrence first. n=1 is
    earliest2-6's draft."""
    L = len(ctx)
    out: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for m in range(hi, lo - 1, -1):
        if L <= m:
            continue
        pat = ctx[-m:]
        for i in range(0, L - m):
            if ctx[i] == pat[0] and ctx[i : i + m] == pat:
                d = tuple(ctx[i + m : i + m + k])
                if d and d not in seen:
                    seen.add(d)
                    out.append(d)
                    if len(out) == n:
                        return out
    return out


def replay_candidates(refs: dict, k: int, n: int) -> dict:
    steps = tree_rows = flat_rows = 0
    for p, o in zip(refs["prompt_ids"], refs["output_ids"]):
        ctx = list(p) + o[:1]
        pos = 1
        while pos < len(o):
            ds = [d[: max(0, len(o) - pos - 1)] for d in candidates(ctx, k, n)]
            ds = [d for d in ds if d]
            best = 0
            for d in ds:
                a = 0
                while a < len(d) and d[a] == o[pos + a]:
                    a += 1
                best = max(best, a)
            tree_rows += 1 + len({d[:j] for d in ds for j in range(1, len(d) + 1)})
            flat_rows += 1 + sum(map(len, ds))
            ctx.extend(o[pos : pos + best + 1])
            pos += best + 1
            steps += 1
    return {
        "steps": steps,
        "rows_per_step_tree": tree_rows / steps,
        "rows_per_step_flat": flat_rows / steps,
    }


def main() -> int:
    with open(REFS) as f:
        refs = json.load(f)
    lengths = {}
    for k in LENGTHS:
        r = score(refs, k)
        lengths[str(k)] = {p: r[p]["steps"] for p in POLICIES}
        print(k, lengths[str(k)])
    cands = {}
    for k in (8, 12, 16):
        for n in (1, 2, 4, 8):
            cands[f"k{k}_n{n}"] = replay_candidates(refs, k, n)
            print(k, n, cands[f"k{k}_n{n}"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(
            {
                "refs": os.path.relpath(REFS, ROOT),
                "steps_by_length": lengths,
                "candidates": cands,
            },
            f,
            indent=1,
        )
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
