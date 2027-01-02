"""How long D-P-1's prompts get, step by step (docs/rl_dp1_t4.md): the token
count of every training prompt, and of the 64 problems each seed draws at
each of its 100 steps. The trainer's memory grows with the longest row, and
the draws are fixed by the seed, so this says before a run what it will meet.

    uv run --with pyarrow python -m bench.rl_dp1_prompts \\
        --tokenizer <Qwen2.5-0.5B's tokenizer.json> [--parquet <the pinned file>] \\
        --out results/rl_dp1_t4/prompt_lengths.json

Without --parquet the file comes from the Hub at rl/data.py's pin; either way
its sha256 is checked.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from rl import data, tasks

SEEDS, STEPS, PROMPTS, GROUP = (0, 1, 2), 100, 64, 8


def math_l14(parquet: str | None) -> list[tasks.Problem]:
    if parquet is None:
        return data.math_l14()
    import pyarrow.parquet as pq

    data._checked(Path(parquet).read_bytes(), data.MATH_L14_SHA256, "MATH levels 1-4")
    return data.math_l14_problems(
        pq.read_table(parquet, columns=["question", "gt_answer"]).to_pylist()
    )


def draws(lengths: list[int], seed: int) -> list[list[int]]:
    """The prompt lengths of each step, drawn as GRPOTrainer.step draws."""
    rng = random.Random(seed)
    return [rng.sample(lengths, PROMPTS) for _ in range(STEPS)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--parquet")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(a.tokenizer)

    def count(problems, template):
        ps = tasks.with_template(problems, template)
        return [len(tok.encode(p.prompt).ids) for p in ps]

    math = count(math_l14(a.parquet), "simple")
    gsm = count(data.gsm8k("train"), "boxed")
    steps = {s: draws(math, s) for s in SEEDS}
    rec = {
        "math_l14": {
            "n": len(math),
            "median": statistics.median(math),
            "max": max(math),
            "over_gsm8k_max": sum(x > max(gsm) for x in math),
        },
        "gsm8k_train": {
            "n": len(gsm),
            "median": statistics.median(gsm),
            "max": max(gsm),
        },
        "longest_per_step": {s: [max(x) for x in steps[s]] for s in SEEDS},
        "prefill_tokens_per_step": {
            s: [
                max(GROUP * sum(x[i : i + GROUP]) for i in range(0, PROMPTS, GROUP))
                for x in steps[s]
            ]
            for s in SEEDS
        },
        "seed0_step24": steps[0][24],
        "seed1_step28": steps[1][28],
    }
    Path(a.out).write_text(json.dumps(rec) + "\n")
    print({k: v for k, v in rec.items() if k in ("math_l14", "gsm8k_train")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
