"""The GRPO loop end to end on the tiny model (rl/train.py): it learns a
synthetic reward with nanoserve generating the rollouts, keeps the engine
equal to the policy after every step, skips groups that cannot teach, and
writes each step's record as it finishes."""

from __future__ import annotations

import copy
import json

import pytest
import torch

from rl import rollout, tasks, train
from tests.tiny import tiny_runner

PROBLEMS = [tasks.Problem(f"q{i}", "0") for i in range(16)]


def _reward_lower(text, problem, n_tokens):
    """The share of the completion's characters that are ASCII lowercase
    letters: about 0.14 for the tiny model at the start. Dense enough that
    most groups have a nonzero advantage every step; a sparse reward (one
    byte value, ~1% of completions) leaves the learning to luck on either
    backend."""
    return sum(c.islower() and c.isascii() for c in text) / max(1, len(text))


def _setup(cfg, reward=_reward_lower, backend="nanoserve"):
    torch.manual_seed(cfg.seed)
    engine = tiny_runner()
    policy = copy.deepcopy(engine.model).train()
    if backend == "nanoserve":
        be = rollout.NanoserveRollout(engine, num_blocks=512, block_size=4, stops=())
    else:
        be = rollout.HFRollout(engine.model, engine.tokenizer, stops=())
    return train.GRPOTrainer(policy, engine.tokenizer, be, engine, reward, cfg), engine


def test_pad_batch_lays_out_prompt_then_completion():
    ids, am, n = train.pad_batch([[1, 2], [3]], [[4], [5, 6, 7]], pad=0)
    assert ids.tolist() == [[1, 2, 4, 0], [3, 5, 6, 7]]
    assert am.tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
    assert n.tolist() == [2, 1]


@pytest.mark.parametrize("backend", ["nanoserve", "hf"])
def test_the_loop_learns_a_synthetic_reward(backend, tmp_path):
    cfg = train.Config(
        prompts=4,
        group=8,
        max_tokens=12,
        lr=3e-3,
        micro=16,
        steps=20,
        seed=0,
        grad_checkpointing=False,
    )
    trainer, engine = _setup(cfg, backend=backend)
    log = tmp_path / "steps.jsonl"
    recs = trainer.run(PROBLEMS, log_path=log)
    # four seeds per backend went from 0.11-0.16 to 0.31-0.54 (seed 0: 0.14
    # to 0.38 on nanoserve, 0.15 to 0.34 on HF)
    first = sum(r.reward_mean for r in recs[:4]) / 4
    last = sum(r.reward_mean for r in recs[-4:]) / 4
    assert last > first + 0.12, (first, last)
    # one record per finished step, on disk as it went
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert [r["step"] for r in rows] == list(range(20))
    assert rows[-1]["rows_trained"] > 0 and rows[-1]["rollout_tokens"] > 0
    # the engine serves the policy's weights after the last step
    ids = torch.tensor([list(b"q1")])
    with torch.no_grad():
        assert torch.allclose(
            engine.model(input_ids=ids).logits,
            trainer.policy.eval()(input_ids=ids).logits,
            atol=1e-5,
        )


def test_groups_with_equal_rewards_train_nothing_and_sync_nothing():
    cfg = train.Config(
        prompts=4, group=4, max_tokens=6, lr=1e-2, steps=1, grad_checkpointing=False
    )
    trainer, _ = _setup(cfg, reward=lambda *a: 1.0)
    before = [p.detach().clone() for p in trainer.policy.parameters()]
    syncs = trainer.sync.syncs
    rec = trainer.step(0, PROBLEMS)
    assert rec.rows_trained == 0 and rec.groups_learning == 0 and rec.accuracy == 1.0
    assert all(torch.equal(a, b) for a, b in zip(before, trainer.policy.parameters()))
    assert trainer.sync.syncs == syncs


def test_skipping_zero_advantage_rows_changes_no_update():
    """Dr. GRPO's normalizer counts every row, so the update from the kept
    rows equals the update from all rows."""
    cfg = train.Config(
        prompts=4, group=4, max_tokens=6, lr=1e-3, steps=1, grad_checkpointing=False
    )

    def half(text, problem, n):  # problem 0 and 1 groups vary; 2 and 3 do not
        return float(len(text) % 2) if problem.question in ("q0", "q1") else 0.0

    a, _ = _setup(cfg, reward=half)
    b, _ = _setup(cfg, reward=half)
    # b trains on every row: patch the keep rule
    real = train.grpo.group_advantages

    def no_zeros(r, g, std_norm=False):
        out = real(r, g, std_norm)
        return torch.where(out == 0, torch.full_like(out, 1e-30), out)

    torch.manual_seed(5)  # the same rollouts for both
    a.step(0, PROBLEMS[:4])
    train.grpo.group_advantages = no_zeros
    try:
        torch.manual_seed(5)
        b.step(0, PROBLEMS[:4])
    finally:
        train.grpo.group_advantages = real
    for pa, pb in zip(a.policy.parameters(), b.policy.parameters()):
        assert torch.allclose(pa, pb, atol=1e-7)


def test_beta_without_a_reference_is_refused():
    cfg = train.Config(beta=0.01, grad_checkpointing=False)
    with pytest.raises(ValueError, match="reference"):
        _setup(cfg)


def test_alternating_backends_keeps_every_engine_on_the_policy():
    """The in-loop comparison: nanoserve and HF serve alternate steps from
    their own engines; after every update both engines hold the policy."""
    cfg = train.Config(
        prompts=4, group=8, max_tokens=8, lr=3e-3, steps=4, grad_checkpointing=False
    )
    trainer, engine = _setup(cfg)
    hf_engine = tiny_runner()
    trainer.add_backend(
        "hf",
        rollout.HFRollout(hf_engine.model, hf_engine.tokenizer, stops=()),
        hf_engine,
    )
    ids = torch.tensor([list(b"Question: q1")])
    seen = []
    for s, name in enumerate(["main", "hf", "hf", "main"]):
        trainer.use(name)
        rec = trainer.step(s, PROBLEMS)
        seen.append(rec.extra["backend"])
        with torch.no_grad():
            want = trainer.policy.eval()(input_ids=ids).logits
            trainer.policy.train()
            for eng in (engine, hf_engine):
                assert torch.allclose(eng.model(input_ids=ids).logits, want, atol=1e-5)
        if rec.rows_trained:
            assert rec.extra["sync_other_s"] > 0
    assert seen == ["main", "hf", "hf", "main"]
