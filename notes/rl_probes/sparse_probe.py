"""(See notes/rl_probes/README.md.) Probes behind PR 117's note that the sparse-reward gap between backends
was luck, not a sampler bias. CPU, the tiny model; run from the repo root:

    .venv/bin/python -B notes/rl_probes/sparse_probe.py > notes/rl_probes/sparse_probe.log

Writes notes/rl_probes/sparse_probe.json and prints a readable log.

1. **Sparse reward:** the GRPO loop on the share of 'a' bytes, 30 steps,
   seeds 0-7, each backend. Reports the first-5 and last-5 mean reward per
   run, and the engine's max |logit - policy logit| after every step of the
   nanoserve runs.
2. **First draws:** both backends, same weights, same seed, 256 samples of
   one prompt: the first-token counts.
3. **Target rate:** both backends on the training prompts, 20 batches of
   4 x 8: how often 'a' appears, by position.
4. **Sampler tail:** the batch sampler (server/batched.py, _sample_rows) and
   HF's sampling (softmax then multinomial, as generate does at top-k 0,
   top-p 1), each drawing 400,000 first tokens from one fixed logit row.
   Every token with probability in [1e-3, 2e-2] is compared with its exact
   softmax probability, as a z-score and a pooled chi-square.
"""

from __future__ import annotations

import collections
import copy
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, ".")

from rl import rollout, tasks, train  # noqa: E402
from server.batched import _sample_rows  # noqa: E402
from server.request import Request, SamplingParams  # noqa: E402
from tests.tiny import tiny_runner  # noqa: E402

OUT = Path("notes/rl_probes/sparse_probe.json")
PROBLEMS = [tasks.Problem(f"q{i}", "0") for i in range(16)]
SEEDS = range(8)


def reward_a(text, problem, n_tokens):
    b = text.encode("utf-8", "replace")
    return b.count(b"a") / max(1, len(b))


def setup(cfg, backend):
    torch.manual_seed(cfg.seed)
    engine = tiny_runner()
    policy = copy.deepcopy(engine.model).train()
    if backend == "nanoserve":
        be = rollout.NanoserveRollout(engine, num_blocks=512, block_size=4, stops=())
    else:
        be = rollout.HFRollout(engine.model, engine.tokenizer, stops=())
    return train.GRPOTrainer(
        policy, engine.tokenizer, be, engine, reward_a, cfg
    ), engine


def probe_sparse():
    ids = torch.tensor([list(PROBLEMS[1].prompt.encode())])
    runs = []
    for backend in ("nanoserve", "hf"):
        for seed in SEEDS:
            cfg = train.Config(
                prompts=4, group=8, max_tokens=12, lr=3e-3, micro=16, steps=30, seed=seed,
                grad_checkpointing=False,
            )  # fmt: skip
            t, eng = setup(cfg, backend)
            rewards, gaps, learning = [], [], []
            for s in range(cfg.steps):
                rec = t.step(s, PROBLEMS)
                rewards.append(rec.reward_mean)
                learning.append(rec.groups_learning)
                with torch.no_grad():
                    gap = (
                        (
                            eng.model(input_ids=ids).logits
                            - t.policy.eval()(input_ids=ids).logits
                        )
                        .abs()
                        .max()
                    )
                t.policy.train()
                gaps.append(float(gap))
            first, last = sum(rewards[:5]) / 5, sum(rewards[-5:]) / 5
            runs.append(
                {"backend": backend, "seed": seed, "first5": first, "last5": last,
                 "groups_learning": learning, "rewards": rewards, "max_engine_gap": max(gaps)}
            )  # fmt: skip
            print(f"sparse {backend:9s} seed {seed}: {first:.3f} -> {last:.3f}"
                  f"  learning groups/step {sum(learning) / len(learning):.2f}"
                  f"  max engine-policy logit gap {max(gaps):.2e}", flush=True)  # fmt: skip
    for backend in ("nanoserve", "hf"):
        rs = [r for r in runs if r["backend"] == backend]
        rose = sum(r["last5"] > r["first5"] + 0.05 for r in rs)
        print(f"sparse {backend}: rose by > 0.05 in {rose} of {len(rs)} seeds;"
              f" last5 {min(r['last5'] for r in rs):.3f}-{max(r['last5'] for r in rs):.3f}", flush=True)  # fmt: skip
    return runs


def probe_first_draws():
    r = tiny_runner()
    hf_r = tiny_runner()
    prompt = [list(PROBLEMS[1].prompt.encode())]
    sp = SamplingParams(max_tokens=4, temperature=1.0)
    out = {}
    for name, be in (
        (
            "nanoserve",
            rollout.NanoserveRollout(r, num_blocks=2048, block_size=4, stops=()),
        ),
        ("hf", rollout.HFRollout(hf_r.model, hf_r.tokenizer, batch=256, stops=())),
    ):
        torch.manual_seed(0)
        comps, _ = be.generate(prompt, 256, sp)
        out[name] = collections.Counter(c[0] for c in comps).most_common(8)
    print(f"first draws, seed 0, 256 samples: nanoserve {out['nanoserve']}", flush=True)
    print(f"first draws, seed 0, 256 samples: hf        {out['hf']}", flush=True)
    print(f"first draws identical: {out['nanoserve'] == out['hf']}", flush=True)
    return out


def probe_target_rate():
    r = tiny_runner()
    hf_r = tiny_runner()
    prompts = [list(PROBLEMS[i].prompt.encode()) for i in range(4)]
    sp = SamplingParams(max_tokens=12, temperature=1.0)
    out = {}
    for name, be in (
        (
            "nanoserve",
            rollout.NanoserveRollout(r, num_blocks=512, block_size=4, stops=()),
        ),
        ("hf", rollout.HFRollout(hf_r.model, hf_r.tokenizer, stops=())),
    ):
        torch.manual_seed(0)
        comps = []
        for _ in range(20):
            c, _ = be.generate(prompts, 8, sp)
            comps += c
        by_pos = [sum(1 for c in comps if len(c) > j and c[j] == 97) for j in range(12)]
        rate = sum(97 in c for c in comps) / len(comps)
        out[name] = {"completions": len(comps), "with_a": rate, "a_by_position": by_pos}
        print(f"target 'a': {name:9s} {len(comps)} completions, share with an 'a' {rate:.4f},"
              f" by position {by_pos}", flush=True)  # fmt: skip
    return out


def probe_tail(n=400_000, batch=20_000):
    torch.manual_seed(123)
    logits = torch.randn(1, 258) * 2.0
    p = torch.softmax(logits[0].double(), -1)
    rows = {"nanoserve": torch.zeros(258), "hf": torch.zeros(258)}
    req = Request(0, "", SamplingParams(temperature=1.0))
    for _ in range(n // batch):
        x = logits.expand(batch, -1).clone()
        rows["nanoserve"] += torch.bincount(
            _sample_rows(x, [req] * batch), minlength=258
        ).float()
        hp = torch.softmax(x.float(), -1)  # what HF's sampler does at top-k 0, top-p 1
        rows["hf"] += torch.bincount(
            torch.multinomial(hp, 1)[:, 0], minlength=258
        ).float()
    tail = [i for i in range(258) if 1e-3 <= float(p[i]) <= 2e-2]
    out = {"n": n, "tail_tokens": len(tail), "tail_mass": float(p[tail].sum())}
    for name, counts in rows.items():
        f = counts.double() / n
        z = [
            (float(f[i]) - float(p[i])) / math.sqrt(float(p[i]) * (1 - float(p[i])) / n)
            for i in tail
        ]
        chi2 = sum(zz * zz for zz in z)
        out[name] = {
            "chi2": chi2,
            "dof": len(tail),
            "max_abs_z": max(abs(zz) for zz in z),
            "mean_z": sum(z) / len(z),
            "tail_freq": float(f[tail].sum()),
        }
        print(f"tail {name:9s}: {len(tail)} tokens with p in [1e-3, 2e-2] (mass {out['tail_mass']:.4f});"
              f" drawn {out[name]['tail_freq']:.4f}; chi2 {chi2:.1f} on {len(tail)} dof;"
              f" max |z| {out[name]['max_abs_z']:.2f}; mean z {out[name]['mean_z']:+.3f}", flush=True)  # fmt: skip
    return out


def main():
    print(f"torch {torch.__version__}", flush=True)
    res = {
        "sparse": probe_sparse(),
        "first_draws": probe_first_draws(),
        "target_rate": probe_target_rate(),
        "tail": probe_tail(),
    }
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
