"""Which decoding reproduces the text a server returned?

bench.compare stores a hash of every response's text. On the short and
shared-prefix workloads vLLM's hashes never matched nanoserve's, on any
prompt, in any T4 session, while on grounded-edit they matched on every
prompt. Rounding would not do that. This probe decodes the same prompts with
a plain transformers loop on CPU in fp32, greedy, twice: as nanoserve
decodes (argmax of the logits), and with a repetition penalty applied first.
It hashes each text as bench.compare does and looks the hashes up among the
ones a committed result file holds for each server at concurrency 1.

The penalty is the one in the model's generation_config.json (1.1 for
Qwen2.5-*-Instruct). vLLM's server takes its sampling defaults from that
file unless it is started with --generation-config vllm, and bench.compare
did not pass that flag before this probe. The penalty here is the usual one
(transformers' RepetitionPenaltyLogitsProcessor): every token already in the
prompt or the output has its logit divided by the penalty if positive and
multiplied by it if negative.

Each case is workload:result file:tokens:prompts. For each prompt it also
records the fp32 gap between the two best first tokens, with and without the
penalty: where that gap is under a few hundredths, an fp16 server can start
on the other token.

    python -m bench.served_text_probe
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import torch

DEFAULT_CASES = (
    "short:results/gprefill_t4_short_vllm_on.json:128:8",
    "grounded-edit:results/beat_graph_t4_vllm_first.json:256:4",
)
SERVERS = {
    "vllm": "vllm/cuda",
    "nanoserve": "nanoserve/paged_fused_graph_compiled",
}


def penalize(logits: torch.Tensor, seen: torch.Tensor, penalty: float) -> torch.Tensor:
    """`logits` (one row) with the repetition penalty applied to the tokens
    marked in `seen`; a penalty of 1 changes nothing."""
    if penalty == 1.0:
        return logits
    out = logits.clone()
    v = out[seen]
    out[seen] = torch.where(v > 0, v / penalty, v * penalty)
    return out


@torch.no_grad()
def greedy(
    model, ids: list[int], n: int, penalty: float = 1.0
) -> tuple[list[int], dict]:
    """`n` greedy tokens after `ids` and, for the first token, the two best
    tokens and their gap."""
    from transformers import DynamicCache

    dev = next(model.parameters()).device
    seen = torch.zeros(model.config.vocab_size, dtype=torch.bool, device=dev)
    seen[torch.tensor(ids, device=dev)] = True
    out = model(
        input_ids=torch.tensor([ids], device=dev),
        past_key_values=DynamicCache(),
        use_cache=True,
    )
    toks: list[int] = []
    first: dict = {}
    while True:
        logits = penalize(out.logits[0, -1].float(), seen, penalty)
        if not toks:
            top = torch.topk(logits, 2)
            first = {
                "top2": [int(i) for i in top.indices],
                "top2_gap": float(top.values[0] - top.values[1]),
            }
        t = int(logits.argmax())
        toks.append(t)
        seen[t] = True
        if len(toks) == n:
            return toks, first
        out = model(
            input_ids=torch.tensor([[t]], device=dev),
            past_key_values=out.past_key_values,
            use_cache=True,
        )


def text_sha(text: str) -> str:
    """bench.compare's hash of a response's text."""
    return hashlib.sha1(text.encode()).hexdigest()


def served_hashes(path: str, concurrency: int = 1) -> dict[str, dict[int, set[str]]]:
    """server -> prompt id -> the text hashes over every run of that cell."""
    with open(path) as f:
        cells = json.load(f)["cells"]
    out: dict[str, dict[int, set[str]]] = {}
    for c in cells:
        if c["concurrency"] != concurrency:
            continue
        by_prompt = out.setdefault(c["server"], {})
        for run in c["runs"]:
            for s in run["samples"]:
                if s.get("text_sha") and not s.get("error"):
                    by_prompt.setdefault(s["prompt_id"], set()).add(s["text_sha"])
    return out


def run_case(
    runner, prompts: list[str], served: dict, n: int, penalty: float
) -> list[dict]:
    """One row per prompt (prompt id = its index): where the penalty first
    changes the tokens, and which decoding's text each server returned."""
    rows = []
    for pid, prompt in enumerate(prompts):
        ids = runner.encode(prompt)
        plain, first_plain = greedy(runner.model, ids, n)
        pen, first_pen = greedy(runner.model, ids, n, penalty)
        sha = {
            "plain": text_sha(runner.decode_text(plain)),
            "penalty": text_sha(runner.decode_text(pen)),
        }
        row = {
            "prompt_id": pid,
            "prompt_tokens": len(ids),
            "penalty_first_diff": next(
                (i for i, (a, b) in enumerate(zip(plain, pen)) if a != b), None
            ),
            "first_token_plain": first_plain,
            "first_token_penalty": first_pen,
            "plain_sha": sha["plain"],
            "penalty_sha": sha["penalty"],
        }
        for key, name in SERVERS.items():
            texts = served.get(name, {}).get(pid, set())
            row[f"{key}_texts"] = len(texts)
            for kind in ("plain", "penalty"):
                row[f"{key}_is_{kind}"] = sha[kind] in texts
        rows.append(row)
        print(
            f"prompt {pid}: penalty changes tokens at {row['penalty_first_diff']}, "
            + ", ".join(
                f"{key} is plain {row[f'{key}_is_plain']} / penalty "
                f"{row[f'{key}_is_penalty']}"
                for key in SERVERS
            ),
            flush=True,
        )
    return rows


def summarize(rows: list[dict]) -> dict:
    s = {
        f"{key}_is_{kind}": sum(r[f"{key}_is_{kind}"] for r in rows)
        for key in SERVERS
        for kind in ("plain", "penalty")
    }
    s["penalty_changes_tokens"] = sum(r["penalty_first_diff"] is not None for r in rows)
    s["prompts"] = len(rows)
    return s


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default="cpu")
    p.add_argument("--penalty", type=float, default=1.1)
    p.add_argument("--case", nargs="+", default=list(DEFAULT_CASES))
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    from bench.compare import WORKLOADS
    from bench.stepprof import environment
    from server.model import ModelRunner

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    t0 = time.time()
    runner = ModelRunner(args.model, device=args.device)
    res = {
        "env": environment(argparse.Namespace(model=args.model), runner),
        "args": vars(args),
        "dtype": str(runner.dtype),
        "servers": SERVERS,
        "cases": [],
    }
    for case in args.case:
        workload, path, n, count = case.rsplit(":", 3)
        prompts = [WORKLOADS[workload][i] for i in range(int(count))]
        rows = run_case(
            runner,
            prompts,
            served_hashes(os.path.join(root, path)),
            int(n),
            args.penalty,
        )
        res["cases"].append(
            {
                "workload": workload,
                "file": path,
                "max_tokens": int(n),
                "rows": rows,
                "summary": summarize(rows),
            }
        )
        print(f"{workload}: {res['cases'][-1]['summary']}", flush=True)
    res["wall_s"] = time.time() - t0
    out = args.out or os.path.join(
        root,
        "results",
        f"served_text_probe{'_' + args.label if args.label else ''}.json",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
