"""Is a completion that differs from its reference a near tie, or wrong?

bench/cancel_soak.py compares each completed request with what the server
answered for the same prompt alone. In fp16 that comparison can differ with
no bug: the server pads a batch to length and batch buckets, the padded
forward adds the same numbers in another order, and where the best two
logits are nearly tied greedy decoding takes the other token (README, "The
captured prefill is not token-identical to the eager path"). The rule for
that case was stated before its run in docs/gprefill_default.md: a margin of
at most 8 units in the last place of the top logit.

This module applies the same rule to a whole completion. A text is
*explained* when some token sequence decodes to it and every token of that
sequence is, at its step, within the threshold of the top logit of the
single-request eager forward (prefill, then one cached decode per token:
the naive engine's path). A corrupted completion, for example one decoded
against another request's KV blocks, is not explained: its tokens are far
below the top. Both the mismatched text and its reference are checked, since
the reference is a server answer too.

    python -m bench.cancel_soak_explain --soak soak.json --model M --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

from bench.cancel_soak import prompts

# docs/gprefill_default.md, written before its run; bench/gprefill_diag.py
ULPS = 8
BITS = {torch.float16: 10, torch.bfloat16: 7, torch.float32: 23, torch.float64: 52}


def ulp(x: float, dtype=torch.float16) -> float:
    """One unit in the last place of `dtype` at |x| (normal range)."""
    x = abs(x)
    if x < 2.0**-14:
        x = 2.0**-14
    return 2.0 ** (math.floor(math.log2(x)) - BITS[dtype])


def _strip(text: str) -> str:
    """A prefix of a decode can end in replacement characters where a
    multi-byte character is not complete yet."""
    return text.rstrip("\ufffd")


class Explainer:
    def __init__(self, runner, ulps: float = ULPS):
        self.r = runner
        self.ulps = ulps
        self._path: tuple | None = None
        self._state = None

    def logits(self, ids: list[int], out: tuple[int, ...]) -> torch.Tensor:
        """Logits for the token after prompt `ids` + `out`: prefill, then one
        cached decode per token. Extends the last path by one step when it can."""
        key = (tuple(ids), out)
        if self._path is not None and out and self._path == (key[0], out[:-1]):
            _, cache, n = self._state
            lg, cache, n = self.r.decode(out[-1], cache, n)
        else:
            lg, cache, n = self.r.prefill(list(ids))
            for t in out:
                lg, cache, n = self.r.decode(t, cache, n)
        self._path, self._state = key, (lg, cache, n)
        return lg[0].float().cpu()

    def near(self, lg: torch.Tensor) -> list[tuple[int, float]]:
        """(token, gap in ulps of the top logit) for every token within the
        threshold, best first. The first is the argmax, at gap 0."""
        top = float(lg.max())
        u = ulp(top, self.r.dtype)
        idx = torch.nonzero(lg >= top - self.ulps * u).flatten().tolist()
        idx.sort(key=lambda t: (-float(lg[t]), t))
        return [(t, (top - float(lg[t])) / u) for t in idx]

    def explain(self, prompt: str, text: str, max_tokens: int) -> dict:
        ids = self.r.encode(prompt)
        dec = self.r.decode_text
        deepest: dict = {"step": -1}

        def walk(out: tuple[int, ...], ties: list[dict]) -> dict | None:
            step = len(out)
            if step == max_tokens:
                return (
                    {"tokens": list(out), "ties": ties}
                    if dec(list(out)) == text
                    else None
                )
            lg = self.logits(ids, out)
            cands = self.near(lg)
            if step > deepest["step"]:
                deepest.update(
                    step=step, greedy_text=dec([*out, cands[0][0]]), n_near=len(cands)
                )
            for rank, (tok, gap) in enumerate(cands):
                nxt = (*out, tok)
                if not text.startswith(_strip(dec(list(nxt)))):
                    continue
                more = ties
                if rank or len(cands) > 1:
                    more = [
                        *ties,
                        {
                            "step": step,
                            "rank": rank,
                            "gap_ulps": gap,
                            "near": len(cands),
                        },
                    ]
                got = walk(nxt, more)
                if got is not None:
                    return got
            return None

        got = walk((), [])
        if got is not None:
            return {
                "explained": True,
                **got,
                "took_other": sum(t["rank"] > 0 for t in got["ties"]),
            }
        return {"explained": False, "stuck_step": deepest["step"], "stuck": deepest}


def first_difference(got: dict, ref: dict) -> dict | None:
    """Where an explained mismatch leaves its reference: the step, and how
    far below the top logit each of the two tokens was there, in ulps. None
    when either is unexplained, so there is no token path to compare."""
    if not (got["explained"] and ref["explained"]):
        return None
    for step, (a, b) in enumerate(zip(got["tokens"], ref["tokens"], strict=True)):
        if a != b:

            def gap(e):
                return next((t["gap_ulps"] for t in e["ties"] if t["step"] == step), 0)

            return {"step": step, "got_ulps": gap(got), "reference_ulps": gap(ref)}
    return None


def run(soak: dict, runner, ulps: float = ULPS) -> dict:
    cfg = soak["config"]
    ps = prompts(cfg["prompts"], cfg["seed"])
    ex = Explainer(runner, ulps)
    n = cfg["full_tokens"]
    refs = []
    for i, want in enumerate(soak["reference"]):
        refs.append({"prompt": i, **ex.explain(ps[i], want, n)})
    rows = []
    for m in soak["mismatches"]:
        e = ex.explain(ps[m["prompt"]], m["got"], n)
        rows.append(
            {
                "prompt": m["prompt"],
                "count": m["count"],
                "got": m["got"],
                "first_difference": first_difference(e, refs[m["prompt"]]),
                **e,
            }
        )
    bad_refs = [r["prompt"] for r in refs if not r["explained"]]
    return {
        "threshold_ulps": ulps,
        "dtype": str(runner.dtype).replace("torch.", ""),
        "model": runner.model_name,
        "references": refs,
        "mismatches": rows,
        "summary": {
            "references": len(refs),
            "references_unexplained": bad_refs,
            "references_off_greedy": sum(r.get("took_other", 0) > 0 for r in refs),
            "mismatched_texts": len(rows),
            "mismatched_requests": sum(r["count"] for r in rows),
            "near_tie_requests": sum(r["count"] for r in rows if r["explained"]),
            "unexplained_requests": sum(r["count"] for r in rows if not r["explained"]),
            "unexplained_texts": sum(not r["explained"] for r in rows),
        },
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--soak", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--device", default=None)
    p.add_argument("--ulps", type=float, default=ULPS)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    from server.model import ModelRunner

    soak = json.loads(Path(a.soak).read_text())
    doc = run(soak, ModelRunner(a.model, device=a.device), a.ulps)
    text = json.dumps(doc, indent=1) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    s = doc["summary"]
    print(json.dumps(s))
    return 1 if s["unexplained_requests"] or s["references_unexplained"] else 0


if __name__ == "__main__":
    sys.exit(main())
