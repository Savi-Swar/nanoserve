"""Held-out evaluation and its error bars (DECISIONS.md, D-M-3).

Greedy, zero-shot, the training template, every problem of the set, scored
by the same checker as training. A sampled evaluation (temperature and
top-p, one sample per problem) is the same with those settings. Each problem's 0/1 result is kept, so the
comparison between two checkpoints is paired: the bootstrap resamples
problems and recomputes the difference on the same problems.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from server.request import SamplingParams


@dataclass
class EvalResult:
    name: str
    correct: list[int]  # per problem, in the set's order
    mean_len: float
    boxed_rate: float
    seconds: float

    @property
    def accuracy(self) -> float:
        return sum(self.correct) / len(self.correct)


def evaluate(
    backend,
    tokenizer,
    problems,
    reward_fn,
    name: str,
    max_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 1.0,
):
    """One completion per problem: greedy by default; with a temperature,
    sampled (one sample, as SimpleRL-Zoo's trained rows are scored)."""
    from rl import tasks

    params = SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=top_p)
    prompt_ids = [tokenizer(p.prompt)["input_ids"] for p in problems]
    comps, st = backend.generate(prompt_ids, 1, params)
    correct, boxed = [], 0
    for comp, prob in zip(comps, problems):
        text = tokenizer.decode(comp, skip_special_tokens=True)
        correct.append(int(reward_fn(text, prob) >= 1.0))
        boxed += tasks.last_boxed(text) is not None
    return EvalResult(
        name=name,
        correct=correct,
        mean_len=sum(len(c) for c in comps) / len(comps),
        boxed_rate=boxed / len(comps),
        seconds=st.seconds,
    )


def bootstrap_ci(correct: list[int], n: int = 2000, seed: int = 0, level: float = 0.95):
    """Percentile interval for the accuracy, resampling problems."""
    rng = random.Random(seed)
    k = len(correct)
    stats = sorted(
        sum(correct[rng.randrange(k)] for _ in range(k)) / k for _ in range(n)
    )
    lo = stats[int((1 - level) / 2 * n)]
    hi = stats[int((1 + level) / 2 * n) - 1]
    return lo, hi


def paired_diff_ci(
    a: list[int], b: list[int], n: int = 2000, seed: int = 0, level: float = 0.95
):
    """(mean of b - a, interval): the same problems resampled for both."""
    if len(a) != len(b):
        raise ValueError("paired results need the same problems")
    rng = random.Random(seed)
    k = len(a)
    d = [y - x for x, y in zip(a, b)]
    stats = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return sum(d) / k, (
        stats[int((1 - level) / 2 * n)],
        stats[int((1 + level) / 2 * n) - 1],
    )
