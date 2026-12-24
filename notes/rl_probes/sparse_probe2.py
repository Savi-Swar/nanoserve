"""Follow-up to sparse_probe.py (see notes/rl_probes/README.md):

    .venv/bin/python -B notes/rl_probes/sparse_probe2.py > notes/rl_probes/sparse_probe2.log

1. **Sampler identity:** under the same seed, server/batched.py's
   _sample_rows (top-p 1.0) returns the same tokens as
   torch.multinomial(torch.softmax(logits / T), 1), the HF reference.
2. **Tail test:** the sparse_probe tail test repeated at seeds 0-4 for each
   sampler, giving a chi-square p-value per run.
3. **Length parity:** mean completion length and EOS share for the two
   backends on the training prompts.
4. **Sparse reward, more seeds:** the sparse probe at seeds 8-31, pooled with
   sparse_probe.json's seeds 0-7, for 32 seeds per backend.

The test is stated before the run: the backends differ if a two-sided
Mann-Whitney test on the last-5 mean reward gives p < 0.05 (normal
approximation, tie-corrected).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, ".")
sys.path.insert(0, "notes/rl_probes")

from sparse_probe import PROBLEMS, reward_a, setup  # noqa: E402

from rl import rollout, train  # noqa: E402
from server.batched import _sample_rows  # noqa: E402
from server.request import Request, SamplingParams  # noqa: E402
from tests.tiny import tiny_runner  # noqa: E402

OUT = Path("notes/rl_probes/sparse_probe2.json")
EXTRA_SEEDS = range(8, 32)


def chi2_sf(x: float, k: int) -> float:
    """Upper tail of chi-square (Wilson-Hilferty), enough for a p-value."""
    z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return 0.5 * math.erfc(z / math.sqrt(2))


def mann_whitney(a: list[float], b: list[float]) -> dict:
    allv = sorted((v, i) for i, v in enumerate(a + b))
    ranks = [0.0] * len(allv)
    j = 0
    ties = 0.0
    while j < len(allv):
        k = j
        while k + 1 < len(allv) and allv[k + 1][0] == allv[j][0]:
            k += 1
        r = (j + k) / 2 + 1
        for t in range(j, k + 1):
            ranks[allv[t][1]] = r
        n_t = k - j + 1
        ties += n_t**3 - n_t
        j = k + 1
    n1, n2 = len(a), len(b)
    u1 = sum(ranks[:n1]) - n1 * (n1 + 1) / 2
    n = n1 + n2
    sd = math.sqrt(n1 * n2 / 12 * ((n + 1) - ties / (n * (n - 1))))
    z = (u1 - n1 * n2 / 2) / sd
    return {"u_first": u1, "z": z, "p_two_sided": math.erfc(abs(z) / math.sqrt(2))}


def probe_identity():
    req = Request(0, "", SamplingParams(temperature=0.7))
    ok = True
    for seed in range(5):
        logits = (
            torch.randn(512, 258, generator=torch.Generator().manual_seed(seed)) * 3
        )
        torch.manual_seed(seed)
        a = _sample_rows(logits, [req] * 512)
        torch.manual_seed(seed)
        b = torch.multinomial(torch.softmax(logits.float() / 0.7, -1), 1)[:, 0]
        ok &= bool(torch.equal(a, b))
    print(
        f"identity: _sample_rows == multinomial(softmax(logits/T)) under the same seed, 5 seeds x 512 rows: {ok}"
    )
    return ok


def probe_tail(seeds=range(5), n=400_000, batch=20_000):
    torch.manual_seed(123)
    logits = torch.randn(1, 258) * 2.0
    p = torch.softmax(logits[0].double(), -1)
    tail = [i for i in range(258) if 1e-3 <= float(p[i]) <= 2e-2]
    req = Request(0, "", SamplingParams(temperature=1.0))
    out = []
    for seed in seeds:
        for name in ("nanoserve", "hf"):
            torch.manual_seed(1000 + seed + (0 if name == "nanoserve" else 500))
            counts = torch.zeros(258)
            for _ in range(n // batch):
                x = logits.expand(batch, -1).clone()
                if name == "nanoserve":
                    t = _sample_rows(x, [req] * batch)
                else:
                    t = torch.multinomial(torch.softmax(x.float(), -1), 1)[:, 0]
                counts += torch.bincount(t, minlength=258).float()
            f = counts.double() / n
            z = [
                (float(f[i]) - float(p[i]))
                / math.sqrt(float(p[i]) * (1 - float(p[i])) / n)
                for i in tail
            ]
            chi2 = sum(v * v for v in z)
            rec = {"seed": seed, "sampler": name, "chi2": chi2, "dof": len(tail), "p": chi2_sf(chi2, len(tail)),
                   "mean_z": sum(z) / len(z), "tail_freq": float(f[tail].sum()), "tail_mass": float(p[tail].sum())}  # fmt: skip
            out.append(rec)
            print(f"tail seed {seed} {name:9s}: chi2 {chi2:.1f} on {len(tail)} dof, p {rec['p']:.3f},"
                  f" mean z {rec['mean_z']:+.3f}, tail drawn {rec['tail_freq']:.4f} of {rec['tail_mass']:.4f}", flush=True)  # fmt: skip
    return out


def probe_lengths():
    r, hf_r = tiny_runner(), tiny_runner()
    prompts = [list(PROBLEMS[i].prompt.encode()) for i in range(4)]
    sp = SamplingParams(max_tokens=12, temperature=1.0)
    eos = r.tokenizer.eos_token_id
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
        for _ in range(40):
            c, _ = be.generate(prompts, 8, sp)
            comps += c
        out[name] = {
            "completions": len(comps),
            "mean_len": sum(map(len, comps)) / len(comps),
            "eos_share": sum(1 for c in comps if c and c[-1] == eos) / len(comps),
            "mean_reward": sum(
                reward_a(r.tokenizer.decode(c), None, len(c)) for c in comps
            )
            / len(comps),
        }
        print(f"lengths {name:9s}: {out[name]}", flush=True)
    return out


def probe_sparse_more():
    runs = []
    for backend in ("nanoserve", "hf"):
        for seed in EXTRA_SEEDS:
            cfg = train.Config(
                prompts=4, group=8, max_tokens=12, lr=3e-3, micro=16, steps=30, seed=seed,
                grad_checkpointing=False,
            )  # fmt: skip
            t, _ = setup(cfg, backend)
            rewards = [t.step(s, PROBLEMS).reward_mean for s in range(cfg.steps)]
            first, last = sum(rewards[:5]) / 5, sum(rewards[-5:]) / 5
            runs.append(
                {
                    "backend": backend,
                    "seed": seed,
                    "first5": first,
                    "last5": last,
                    "rewards": rewards,
                }
            )
            print(
                f"sparse {backend:9s} seed {seed}: {first:.3f} -> {last:.3f}",
                flush=True,
            )
    return runs


def main():
    print(f"torch {torch.__version__}", flush=True)
    res = {
        "identity": probe_identity(),
        "tail": probe_tail(),
        "lengths": probe_lengths(),
    }
    OUT.write_text(json.dumps(res, indent=1) + "\n")  # written after each part
    res["sparse_more"] = probe_sparse_more()
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    first = json.loads(Path("notes/rl_probes/sparse_probe.json").read_text())["sparse"]
    pooled = first + res["sparse_more"]
    ns = [r["last5"] for r in pooled if r["backend"] == "nanoserve"]
    hf = [r["last5"] for r in pooled if r["backend"] == "hf"]
    mw = mann_whitney(ns, hf)
    med = lambda v: sorted(v)[len(v) // 2 - 1 : len(v) // 2 + 1]  # noqa: E731
    res["pooled"] = {
        "seeds_per_backend": [len(ns), len(hf)],
        "nanoserve_last5_mean": sum(ns) / len(ns),
        "hf_last5_mean": sum(hf) / len(hf),
        "nanoserve_last5_median": sum(med(ns)) / 2,
        "hf_last5_median": sum(med(hf)) / 2,
        "rose_0p05": [sum(r["last5"] > r["first5"] + 0.05 for r in pooled if r["backend"] == b) for b in ("nanoserve", "hf")],
        "mann_whitney": mw,
        "differ": mw["p_two_sided"] < 0.05,
    }  # fmt: skip
    print(f"pooled: {json.dumps(res['pooled'])}", flush=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
