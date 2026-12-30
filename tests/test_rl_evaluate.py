"""Evaluation and its intervals (rl/evaluate.py)."""

from __future__ import annotations

import pytest

from rl import evaluate, rollout, tasks
from tests.tiny import tiny_runner


def test_bootstrap_interval_brackets_the_accuracy_and_narrows_with_n():
    small = [1, 0] * 25
    big = [1, 0] * 500
    lo_s, hi_s = evaluate.bootstrap_ci(small)
    lo_b, hi_b = evaluate.bootstrap_ci(big)
    assert lo_s < 0.5 < hi_s and lo_b < 0.5 < hi_b
    assert hi_b - lo_b < hi_s - lo_s
    # binomial sd at n=1000 is 0.0158: a 95% interval of about +-0.031
    assert hi_b - lo_b == pytest.approx(2 * 1.96 * 0.0158, abs=0.012)


def test_the_paired_interval_uses_the_same_problems():
    a = [0] * 50 + [1] * 50
    b = [1] * 50 + [1] * 50  # b fixes every problem a missed
    diff, (lo, hi) = evaluate.paired_diff_ci(a, b)
    assert diff == 0.5 and lo > 0.35 and hi < 0.65
    same, (lo, hi) = evaluate.paired_diff_ci(a, a)
    assert same == 0 and lo == hi == 0
    with pytest.raises(ValueError):
        evaluate.paired_diff_ci(a, b[:-1])


def test_evaluate_scores_greedy_completions_per_problem():
    r = tiny_runner()
    be = rollout.NanoserveRollout(r, num_blocks=256, block_size=4, stops=())
    probs = [tasks.Problem(f"q{i}", "0") for i in range(3)]
    res = evaluate.evaluate(
        be, r.tokenizer, probs, lambda t, p: 1.0, "tiny", max_tokens=8
    )
    assert res.correct == [1, 1, 1] and res.accuracy == 1.0 and res.mean_len <= 8
    again = evaluate.evaluate(
        be, r.tokenizer, probs, lambda t, p: 0.0, "tiny", max_tokens=8
    )
    assert again.accuracy == 0.0


def test_a_sampled_evaluation_passes_its_settings_to_the_backend():
    seen = []

    class Backend:
        def generate(self, prompt_ids, group, params):
            seen.append(params)

            class St:
                seconds = 0.0

            return [[1, 2] for _ in prompt_ids], St()

    class Tok:
        def __call__(self, s):
            return {"input_ids": [0]}

        def decode(self, ids, skip_special_tokens=True):
            return "1"

    probs = [tasks.Problem("q", "1")] * 3
    res = evaluate.evaluate(
        Backend(), Tok(), probs, lambda t, p: 1.0, "s", 16, temperature=1.0, top_p=0.95
    )
    assert res.accuracy == 1.0
    assert (seen[0].temperature, seen[0].top_p, seen[0].max_tokens) == (1.0, 0.95, 16)
    evaluate.evaluate(Backend(), Tok(), probs, lambda t, p: 1.0, "g", 16)
    assert seen[1].greedy and seen[1].top_p == 1.0
