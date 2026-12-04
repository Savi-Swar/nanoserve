"""The matched-workload interval uses Student-t, and the committed file agrees."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from bench.match_compare import ci95, ratio_interval

ROOT = Path(__file__).resolve().parent.parent


def test_ci95_is_student_t_at_four_df():
    mean, half = ci95([1.0, 2.0, 3.0, 4.0, 5.0])
    assert mean == 3.0
    # sample variance 2.5, n = 5, t(0.975, 4) = 2.776
    assert half == pytest.approx(2.776 * math.sqrt(2.5 / 5))


def test_ci95_is_wider_than_the_normal_approximation_for_small_n():
    xs = [10.0, 12.0, 11.0]
    _, half = ci95(xs)
    sd = math.sqrt(sum((x - 11.0) ** 2 for x in xs) / 2)
    assert half > 1.96 * sd / math.sqrt(3)


def test_ci95_needs_two_runs():
    with pytest.raises(ValueError):
        ci95([1.0])


def test_committed_match_json_matches_its_runs():
    m = json.loads((ROOT / "results/match.json").read_text())
    om, oh = ci95(m["nanoserve"]["runs"])
    vm, vh = ci95(m["vllm"]["runs"])
    assert m["nanoserve"]["ci"] == pytest.approx(oh)
    assert m["vllm"]["ci"] == pytest.approx(vh)
    lo, hi = ratio_interval(om, oh, vm, vh)
    assert m["ratio_interval"] == pytest.approx([lo, hi])
    # five runs each: the interval is wide enough to include parity
    assert lo < m["ratio"] < 1.0 < hi
