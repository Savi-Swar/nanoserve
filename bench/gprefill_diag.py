"""Why the captured prefill's tokens differ from the eager path's
(docs/gprefill_default.md, "the diagnostic"): the gate's six cells, four
builds each.

- eager: NANOSERVE_GRAPH_PREFILL=0, the prefill padded to the batch's
  longest prompt (the reference the failed gate used);
- eager_repeat: the same again (is the reference itself repeatable?);
- captured: the variable unset, the engine's default, CUDA-graph replay of
  the prefill padded to its (batch, length) bucket;
- padded: NANOSERVE_GRAPH_PREFILL=padded, the same bucketed, padded
  forward from the same buffers run eagerly, with no graph.

Every sampled token's logits are read at the sampler (all four builds
sample through server.paged_exec._sample_batch): the top two values, and
for the three builds after eager the max abs difference from eager's
logits at the same request and step. Same requests, queued before the
worker starts, as bench.gprefill_gate.

    python -m bench.gprefill_diag --max-tokens 128 --out OUT/gp_diag.json

It exits 0 when it ran, whatever it found; the reading is in "verdict".
With --gate it is the captured prefill's gate (docs/gprefill_default_2.md):
"gate" holds each cell's checks, and it exits 1 unless every cell passes.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os

from bench.gprefill_gate import BATCHES, ENGINES, VAR, gate_lengths

ARMS = (("eager", "0"), ("eager_repeat", "0"), ("captured", None), ("padded", "padded"))
# a flip against eager is "small" when eager's top-two margin at it is at
# most this many units in the last place of its top logit in fp16
# (docs/gprefill_default.md, written before the run)
SMALL_MARGIN_ULPS = 8


def ulp16(x: float) -> float:
    """One unit in the last place of fp16 at |x| (normal range)."""
    x = abs(x)
    if x < 2.0**-14:
        return 2.0**-24
    return 2.0 ** (math.floor(math.log2(x)) - 10)


class Recorder:
    """Wraps the sampler: per (request id, step) the top two logits, the
    token sampled, and with a reference, the max abs difference from it.

    The step is the number of times the sampler has seen that request
    before, not len(output_tokens): the overlapped step samples before the
    previous token is appended, so the list lags by one (the first
    diagnostic run keyed by it and read each margin one token late)."""

    def __init__(self, store: bool, ref: dict | None):
        self.store = store
        self.ref = ref
        self.full: dict = {}
        self.top: dict = {}
        self.diff: dict = {}
        self.admissions: list[int] = []
        self.count: dict = {}

    def wrap(self, orig):
        def sample(logits, reqs, *a, **k):
            toks = orig(logits, reqs, *a, **k)
            if reqs and all(r.id not in self.count for r in reqs):
                self.admissions.append(len(reqs))
            sampled = toks.tolist()
            raw = logits.detach().cpu()  # the model's own dtype (fp16 on the T4)
            lc = raw.float()
            v, i = lc.topk(2, dim=-1)
            for j, r in enumerate(reqs):
                step = self.count.get(r.id, 0)
                self.count[r.id] = step + 1
                key = (r.id, step)
                self.top[key] = (
                    int(i[j, 0]),
                    float(v[j, 0]),
                    int(i[j, 1]),
                    float(v[j, 1]),
                    int(sampled[j]),
                )
                if self.store:
                    self.full[key] = raw[j].clone()
                if self.ref is not None and key in self.ref:
                    self.diff[key] = float((lc[j] - self.ref[key].float()).abs().max())
            return toks

        return sample


def run_arm(runner, eng_cls, prompts, max_batch, max_tokens, value, rec) -> dict:
    """One build with the variable at `value` (None: unset)."""
    import torch

    from bench.gprefill_gate import gate_once
    from server import paged_exec

    saved_env, saved_fn = os.environ.get(VAR), paged_exec._sample_batch
    try:
        if value is None:
            os.environ.pop(VAR, None)
        else:
            os.environ[VAR] = value
        paged_exec._sample_batch = rec.wrap(saved_fn)
        out = gate_once(runner, eng_cls, prompts, max_batch, max_tokens)
    finally:
        paged_exec._sample_batch = saved_fn
        if saved_env is None:
            os.environ.pop(VAR, None)
        else:
            os.environ[VAR] = saved_env
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def aligned_steps(rec: Recorder, tokens: list[list[int]]) -> dict:
    """Recorded steps whose sampled token is the token the request emitted
    at that index; every one must be for the margins to be read."""
    n = bad = 0
    for rid, row in enumerate(tokens):
        for s, tok in enumerate(row):
            top = rec.top.get((rid, s))
            n += 1
            bad += top is None or top[4] != tok
    return {"steps": n, "mismatched": bad}


def first_diff(a: list[int], b: list[int]) -> int | None:
    for t, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return t
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(toks: dict, recs: dict, other: str, ref: str) -> dict:
    """Rows where `other`'s tokens differ from `ref`'s: the step, ref's and
    other's top-two margins there (and in fp16 ulps of the top logit), and
    other's max abs logit difference from eager before and at it."""
    rows = []
    for rid, (a, b) in enumerate(zip(toks[ref], toks[other])):
        t = first_diff(a, b)
        if t is None:
            continue
        r_top = recs[ref].top.get((rid, t))
        o_top = recs[other].top.get((rid, t))
        row = {"row": rid, "step": t, "ref_token": a[t] if t < len(a) else None,
               "token": b[t] if t < len(b) else None}  # fmt: skip
        for tag, top in (("ref", r_top), ("arm", o_top)):
            if top:
                m = top[1] - top[3]
                row[f"{tag}_top"] = top
                row[f"{tag}_margin"] = m
                row[f"{tag}_margin_ulps"] = m / ulp16(top[1])
        d = recs[other].diff
        before = [d[(rid, s)] for s in range(t) if (rid, s) in d]
        row["eager_diff_max_before"] = max(before) if before else None
        row["eager_diff_at"] = d.get((rid, t))
        rows.append(row)
    return {"pair": f"{other} vs {ref}", "rows_differ": len(rows), "rows": rows}


def diag_cell(runner, eng_cls, prompts, max_batch, max_tokens) -> dict:
    toks, recs, info = {}, {}, {}
    ref: dict | None = None
    for name, value in ARMS:
        rec = Recorder(store=name == "eager", ref=ref)
        out = run_arm(runner, eng_cls, prompts, max_batch, max_tokens, value, rec)
        if name == "eager":
            ref = rec.full
        rec.full = {}
        toks[name], recs[name] = out["tokens"], rec
        aligned = aligned_steps(rec, out["tokens"])
        info[name] = {"graph_prefill": out["graph_prefill"], "capture": out["capture"],
                      "replays": out["replays"], "admissions": rec.admissions,
                      "aligned": aligned}  # fmt: skip
    del ref
    gc.collect()
    pairs = {
        "eager_repeat": compare(toks, recs, "eager_repeat", "eager"),
        "captured": compare(toks, recs, "captured", "eager"),
        "padded": compare(toks, recs, "padded", "eager"),
        "captured_vs_padded": compare(toks, recs, "captured", "padded"),
    }
    diffs = {
        n: [recs[n].diff[k] for k in recs[n].diff]
        for n in ("eager_repeat", "captured", "padded")
    }
    return {
        "max_batch": max_batch,
        "requests": len(prompts),
        "prompt_tokens": [len(p) for p in prompts],
        "tokens_per_request": gate_lengths(len(prompts), max_tokens),
        "arms": info,
        "tokens": toks,
        "pairs": pairs,
        # over every (request, step) both reached, before or after a flip
        "eager_diff_max": {n: (max(v) if v else None) for n, v in diffs.items()},
        "same_admissions": info["captured"]["admissions"]
        == info["padded"]["admissions"],
    }


def verdict(cells: list[dict]) -> dict:
    """The reading written before the run (docs/gprefill_default.md)."""
    repeat_ok = all(c["pairs"]["eager_repeat"]["rows_differ"] == 0 for c in cells)
    padded_exact = all(
        c["pairs"]["captured_vs_padded"]["rows_differ"] == 0 and c["same_admissions"]
        for c in cells
    )
    aligned = all(
        a["aligned"]["mismatched"] == 0 for c in cells for a in c["arms"].values()
    )
    flips = [r for c in cells for r in c["pairs"]["captured"]["rows"]]
    margins = [r.get("ref_margin_ulps") for r in flips]
    small = all(m is not None and m <= SMALL_MARGIN_ULPS for m in margins)
    if not repeat_ok:
        reading = "inconclusive: eager is not repeatable"
    elif not padded_exact:
        reading = "capture bug: captured differs from padded eager"
    elif not aligned:
        reading = "inconclusive: the recorder's steps are not the tokens'"
    elif not small:
        reading = "large-margin flip"
    else:
        reading = "capture exact; flips are padding's rounding"
    return {
        "eager_repeatable": repeat_ok,
        "recorder_aligned": aligned,
        "captured_equals_padded": padded_exact,
        "flips_vs_eager": len(flips),
        "flip_margins_ulps": margins,
        "all_flips_small": small,
        "threshold_ulps": SMALL_MARGIN_ULPS,
        "reading": reading,
    }


# which builds must have the bucketed prefill, and how: (built, captured)
BUILDS = {
    "eager": (False, None),
    "eager_repeat": (False, None),
    "captured": (True, True),
    "padded": (True, False),
}
GATE_CELLS = len(ENGINES) * len(BATCHES)


def gate_cell(c: dict) -> dict:
    """The new gate (docs/gprefill_default_2.md) on one cell. Hard checks:
    captured equals padded eager token for token with the same admissions;
    every build ran every request to its full length and its records line
    up with its tokens; eager repeats; each build has (or lacks) the
    bucketed prefill as it should, and the two that have it replayed it.
    The flips against unpadded eager are not checked here: they are
    reported, with their margins."""
    want = c["tokens_per_request"]
    checks = {
        "captured_equals_padded": c["pairs"]["captured_vs_padded"]["rows_differ"] == 0,
        "same_admissions": c["same_admissions"] is True,
        "eager_repeats": c["pairs"]["eager_repeat"]["rows_differ"] == 0,
        "full_length": all([len(t) for t in c["tokens"][n]] == want for n, _ in ARMS),
        "aligned": all(
            a["aligned"]["mismatched"] == 0 and a["aligned"]["steps"] == sum(want)
            for a in c["arms"].values()
        ),
        "builds": all(
            (c["arms"][n]["graph_prefill"], c["arms"][n]["capture"]) == BUILDS[n]
            for n in BUILDS
        ),
        "replayed": all(c["arms"][n]["replays"] > 0 for n in ("captured", "padded")),
    }
    return checks | {"pass": all(checks.values())}


def gate(cells: list[dict], variable_unset: bool) -> dict:
    per = [
        {"engine": c["engine"], "max_batch": c["max_batch"]} | gate_cell(c)
        for c in cells
    ]
    return {
        "variable_unset": variable_unset,
        "cells": per,
        "all_pass": bool(
            variable_unset and len(per) == GATE_CELLS and all(c["pass"] for c in per)
        ),
        # reported, not gated
        "flips_vs_eager": [
            {"engine": c["engine"], "max_batch": c["max_batch"]}
            | {
                k: r.get(k)
                for k in ("row", "step", "ref_margin_ulps", "eager_diff_max_before")
            }
            for c in cells
            for r in c["pairs"]["captured"]["rows"]
        ],
    }


def diag(model: str, max_tokens: int, device: str = "cuda", dtype=None) -> dict:
    import torch

    from bench.compare import WORKLOADS
    from server.engine import ENGINES as ALL
    from server.model import ModelRunner

    runner = ModelRunner(model, device=device, dtype=dtype or torch.float16)
    unset = os.environ.get(VAR, "") == ""
    short = WORKLOADS["short"]
    cells = []
    for name in ENGINES:
        for B in BATCHES:
            prompts = [runner.encode(short[i % len(short)]) for i in range(2 * B)]
            cell = {"engine": name} | diag_cell(
                runner, ALL[name], prompts, B, max_tokens
            )
            print(json.dumps({"engine": name, "max_batch": B,
                              "differ": {k: v["rows_differ"] for k, v in cell["pairs"].items()},
                              "eager_diff_max": cell["eager_diff_max"]}), flush=True)  # fmt: skip
            cells.append(cell)
    return {"cells": cells, "verdict": verdict(cells), "gate": gate(cells, unset)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--gate",
        action="store_true",
        help="exit 1 unless the new gate passes (docs/gprefill_default_2.md)",
    )
    a = p.parse_args(argv)
    from bench.provenance import git_state

    out = diag(a.model, a.max_tokens)
    out["args"] = vars(a)
    out["environment"] = git_state()
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(json.dumps(out["verdict"]), flush=True)
    print(f"gate all_pass={out['gate']['all_pass']}", flush=True)
    return 0 if not a.gate or out["gate"]["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
