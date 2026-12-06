"""bench/spec_check.py's divergence helpers, on the tiny random Qwen2 (CPU)."""

from __future__ import annotations

import torch

from bench.spec_check import first_diff, logit_margin
from tests.tiny import tiny_runner


def test_first_diff():
    assert first_diff([1, 2, 3], [1, 2, 3]) is None
    assert first_diff([1, 2, 3], [1, 5, 3]) == 1
    assert first_diff([1, 2], [1, 2, 3]) == 2  # one stopped early


def test_logit_margin_matches_a_plain_forward():
    m = tiny_runner()
    prefix = m.encode("hello world")
    with torch.no_grad():
        want = m.model(torch.tensor([prefix])).logits[0, -1].float()
    top = torch.topk(want, 2).indices.tolist()
    r = logit_margin(m.model, prefix, top)
    assert r["top2"] == top
    assert abs(r["top2_gap"] - float(want[top[0]] - want[top[1]])) < 1e-6
    assert r["logits"][top[0]] == float(want[top[0]])
    assert r["top2_gap"] >= 0
