"""docs/rl_plan.md's note on the run that was not made (2027-01-02)."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_note_on_vllm_rollouts_restates_committed_figures():
    text = (ROOT / "docs" / "rl_plan.md").read_text()
    note = text[text.index("## Update (2027-01-02): GRPO with vLLM's rollouts") :]
    note = " ".join(note.split())
    loop = json.loads((ROOT / "results/rl_s1_t4/summary.json").read_text())["inloop"]
    step = loop["step_s_mean"]["nanoserve"]
    update = loop["train_s_mean"]["nanoserve"]
    assert f"{update:.1f} of a {step:.1f} s step" in note
    # a step 1.3x ours, less the same update, over our rollout and sync
    assert f"about {(1.3 * step - update) / (step - update):.2f} times ours" in note
    match = json.loads((ROOT / "results/match.json").read_text())
    lo, hi = match["ratio_interval"]
    assert f"{match['ratio']:.2f} of vLLM's throughput" in note
    # the README rounds the ends outward
    assert (
        f"interval {math.floor(lo * 100) / 100:.2f} to {math.ceil(hi * 100) / 100:.2f}"
        in note
    )
