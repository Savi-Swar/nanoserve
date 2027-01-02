"""The GRPO loop end to end on the tiny model (rl/train.py): it learns a
synthetic reward with nanoserve generating the rollouts, keeps the engine
equal to the policy after every step, skips groups that cannot teach, and
writes each step's record as it finishes."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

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
    # some step trained rows (on Linux the HF arm can learn until every group
    # ties at the last step) and every step rolled out tokens
    assert any(r["rows_trained"] > 0 for r in rows)
    assert all(r["rollout_tokens"] > 0 for r in rows)
    # the engine serves the policy's weights after the last step
    ids = torch.tensor([list(b"q1")])
    with torch.no_grad():
        assert torch.allclose(
            engine.model(input_ids=ids).logits,
            trainer.policy.eval()(input_ids=ids).logits,
            atol=1e-5,
        )


def test_groups_with_equal_rewards_train_nothing_but_the_optimizer_steps():
    """No group learns: no row trains, the first step leaves the weights as
    they were (AdamW's moments start at zero), and the optimizer's step
    count still advances, as it would had every row trained."""
    cfg = train.Config(
        prompts=4, group=4, max_tokens=6, lr=1e-2, steps=1, grad_checkpointing=False
    )
    trainer, _ = _setup(cfg, reward=lambda *a: 1.0)
    before = [p.detach().clone() for p in trainer.policy.parameters()]
    syncs = trainer.sync.syncs
    rec = trainer.step(0, PROBLEMS)
    assert rec.rows_trained == 0 and rec.groups_learning == 0 and rec.accuracy == 1.0
    assert all(torch.equal(a, b) for a, b in zip(before, trainer.policy.parameters()))
    steps = {int(st["step"]) for st in trainer.opt.state.values()}
    assert steps == {1}
    assert trainer.sync.syncs == syncs + 1


def test_a_first_step_where_nothing_trains_survives_the_gradient_scaler(monkeypatch):
    """D-P-1's first two sessions died here: every group of the first step
    tied, so nothing was scaled, and unscale_ raises on a scaler that
    has never scaled. A T4's scaler is on; the CPU tests' is off, so this
    one turns it on. Step 0 ties, step 1 learns, and both must land where
    the trainer without a scaler does (the scale is a power of two, and the
    policy is fp32)."""
    cfg = train.Config(
        prompts=4, group=4, max_tokens=6, lr=1e-2, steps=2, grad_checkpointing=False
    )
    calls = {"n": 0}

    def tie_then_learn(text, problem, n):
        calls["n"] += 1
        return 0.0 if calls["n"] <= 16 else _reward_lower(text, problem, n)

    real = train.grad_scaler
    arms = []
    for on in (False, True):
        calls["n"] = 0
        monkeypatch.setattr(
            train, "grad_scaler", lambda dev, enabled, on=on: real(dev, enabled=on)
        )
        trainer, _ = _setup(cfg, reward=tie_then_learn)
        assert trainer.scaler.is_enabled() is on
        recs = []
        for s in range(2):
            torch.manual_seed(5 + s)
            recs.append(trainer.step(s, PROBLEMS[:4]))
        assert recs[0].rows_trained == 0 and recs[1].rows_trained > 0
        assert recs[0].grad_norm == 0.0 and recs[1].grad_norm > 0.0
        assert {int(st["step"]) for st in trainer.opt.state.values()} == {2}
        arms.append(trainer)
    start = list(_setup(cfg)[0].policy.parameters())
    plain, scaled = (list(t.policy.parameters()) for t in arms)
    assert all(torch.allclose(a, b, atol=1e-7) for a, b in zip(plain, scaled))
    assert any(not torch.equal(a, b) for a, b in zip(scaled, start))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_a_first_step_where_nothing_trains_runs_on_cuda():
    """The same step on the card, through the trainer's own settings: fp16
    autocast and its scaler on."""
    cfg = train.Config(
        prompts=4, group=4, max_tokens=6, lr=1e-2, steps=1, grad_checkpointing=False
    )
    torch.manual_seed(0)
    engine = tiny_runner()
    policy = copy.deepcopy(engine.model).to("cuda").train()
    be = rollout.NanoserveRollout(engine, num_blocks=512, block_size=4, stops=())
    trainer = train.GRPOTrainer(
        policy, engine.tokenizer, be, engine, lambda *a: 0.0, cfg
    )
    assert trainer.scaler.is_enabled()
    rec = trainer.step(0, PROBLEMS)
    assert rec.rows_trained == 0 and rec.grad_norm == 0.0 and rec.loss_scale > 0
    assert {int(st["step"]) for st in trainer.opt.state.values()} == {1}


def test_the_trainer_keeps_no_vocabulary_sized_tensor_for_the_backward_pass():
    """D-P-1's third session ran out of GPU memory at step 15, on an
    850-token prompt: the trainer kept the full vocabulary's scores for every
    position, prompt included. Nothing of that size may be saved, whatever
    the prompt's length."""
    cfg = train.Config(prompts=1, group=2, max_tokens=6, grad_checkpointing=False)
    trainer, _ = _setup(cfg)
    vocab = trainer.policy.config.vocab_size

    def saved(fn):
        shapes = []

        def pack(t):
            shapes.append(tuple(t.shape))
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            fn()
        return [x for x in shapes if x and x[-1] == vocab]

    for n in (3, 300):
        ids, am, npr = train.pad_batch([[1] * n] * 2, [[2] * 6, [3] * 4], trainer.pad)
        mask = train.grpo.completion_mask(am, npr)
        assert saved(lambda: trainer._logp(trainer.policy, ids, am, mask)) == []
        # what the trainer did before is seen by the same hook
        assert saved(lambda: train.grpo.sequence_logprobs(trainer.policy, ids, am))


# D-P-1's largest batches: the prompt lengths, in tokens, of the two steps of
# its three seeds (random.Random(seed), 64 of the 8,139 problems a step) that
# hold the longest prompt (seed 0, step 24) and the most prompt tokens in one
# prefill (seed 1, step 28). docs/rl_dp1_t4.md says how they were counted.
LONGEST = [
    44, 267, 23, 45, 27, 42, 38, 40, 45, 40, 54, 1055, 44, 35, 35, 21,
    140, 21, 125, 38, 51, 39, 80, 33, 39, 39, 649, 26, 123, 49, 83, 58,
    78, 32, 55, 373, 56, 32, 416, 176, 82, 43, 194, 21, 33, 40, 37, 38,
    51, 42, 186, 40, 43, 81, 45, 61, 69, 62, 37, 24, 71, 319, 58, 101,
]  # fmt: skip
FULLEST = [
    50, 67, 64, 169, 121, 51, 100, 181, 73, 46, 29, 49, 61, 55, 37, 44,
    206, 38, 62, 177, 902, 26, 689, 34, 56, 264, 129, 29, 40, 40, 57, 73,
    113, 62, 38, 59, 27, 28, 59, 43, 78, 39, 96, 46, 92, 55, 44, 112,
    46, 39, 66, 36, 38, 109, 52, 97, 68, 110, 40, 242, 44, 99, 28, 39,
]  # fmt: skip


def _prompts_of(lengths):
    """Problems whose prompts are that many tokens of the byte tokenizer."""
    return [tasks.Problem("x" * n, "0", "{question}") for n in lengths]


def test_the_largest_batches_are_laid_out_as_counted():
    tok = tiny_runner().tokenizer
    for lengths, top in ((LONGEST, 1055), (FULLEST, 902)):
        probs = _prompts_of(lengths)
        assert [len(tok(p.prompt)["input_ids"]) for p in probs] == lengths
        assert len(lengths) == 64 and max(lengths) == top
    counted = json.loads(
        (
            Path(__file__).parents[1] / "results/rl_dp1_t4/prompt_lengths.json"
        ).read_text()
    )
    assert counted["seed0_step24"] == LONGEST and counted["seed1_step28"] == FULLEST
    longest = counted["longest_per_step"]
    assert max(max(v) for v in longest.values()) == longest["0"][24] == 1055
    fill = counted["prefill_tokens_per_step"]
    assert max(max(v) for v in fill.values()) == fill["1"][28]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA GPUs")
def test_the_largest_batches_fit_two_t4s():
    """A full-size step on D-P-1's largest batches, before any training is
    paid for: Qwen2.5-0.5B's shape with random weights, trainer on GPU 0 and
    the engine on GPU 1, at the run's settings. The dry part's 2-layer model
    cannot see a memory limit. Random weights almost never stop, so the
    completions run to 512 tokens. Two steps: the first allocates AdamW's
    moments, the second runs on top of them."""
    import gc

    from transformers import Qwen2Config, Qwen2ForCausalLM

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    shape = Qwen2Config(
        vocab_size=151936, hidden_size=896, intermediate_size=4864,
        num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2,
        max_position_embeddings=32768, tie_word_embeddings=True,
    )  # fmt: skip
    torch.manual_seed(0)
    policy = Qwen2ForCausalLM(shape)
    engine = tiny_runner()
    engine.model = copy.deepcopy(policy).to("cuda:1", torch.float16).eval()
    engine.device, engine.dtype = "cuda:1", torch.float16
    be = rollout.NanoserveRollout(engine, num_blocks=24000)
    cfg = train.Config(
        prompts=64, group=8, max_tokens=512, lr=3e-6, micro=4, steps=2
    )  # the kernel's COMMON and LR, and rl.run's --micro
    seen = {"n": 0}

    def longest_group_learns(text, problem, n):
        seen["n"] += 1
        return float(seen["n"] % 2) if len(problem.question) == 1055 else 0.0

    trainer = train.GRPOTrainer(
        policy.to("cuda:0"), engine.tokenizer, be, engine, longest_group_learns, cfg
    )
    first = trainer.step(0, _prompts_of([1055]))
    second = trainer.step(1, _prompts_of(LONGEST))
    assert first.rows_trained == second.rows_trained == 8
    assert second.completion_len_mean > 400
    # the other batch is the engine's largest prefill: one token a row
    be.generate([[1] * n for n in FULLEST], 8, replace(trainer._params(), max_tokens=1))
    gib = [torch.cuda.max_memory_allocated(d) / 2**30 for d in (0, 1)]
    print("peak GiB allocated, trainer and engine:", [round(x, 2) for x in gib])
    # a T4 holds 14.56 GiB; the failed step had 13.02 allocated when it asked
    # for another 0.58
    assert gib[0] < 12.0


def _mixed(text, problem, n):
    """Groups q0 and q1 get rewards 0 or 1 (positive and negative
    advantages); q2 and q3 tie at 0."""
    return float(len(text) % 2) if problem.question in ("q0", "q1") else 0.0


def _fixed_rollouts(trainer, seed=5):
    """Replace the backend's generate with one fixed draw, so every arm and
    the oracle see the same completions."""
    torch.manual_seed(seed)
    prompts = [trainer.tok(p.prompt)["input_ids"] for p in PROBLEMS[:4]]
    comps, st = trainer.backend.generate(prompts, trainer.cfg.group, trainer._params())
    while len({len(c) % 2 for c in comps[:8]}) < 2:  # q0/q1 must vary
        comps, st = trainer.backend.generate(
            prompts, trainer.cfg.group, trainer._params()
        )
    trainer.backend.generate = lambda *a, **k: (comps, st)
    return prompts, comps


def _grads_at_step(trainer):
    """The gradients the optimizer sees, captured just before it steps."""
    got = []
    real = trainer.opt.step

    def capture(*a, **k):
        got.append([p.grad.detach().clone() for p in trainer.policy.parameters()])
        return real(*a, **k)

    trainer.opt.step = capture
    return got


@pytest.mark.parametrize("dr_norm", [True, False])
def test_the_gradient_equals_a_hand_computed_policy_gradient(dr_norm):
    """Skipping zero-advantage rows, the normalizer and the sign of each
    row's advantage, checked against the policy gradient written out by
    hand over every row: Dr. GRPO divides the summed token terms by
    max_tokens x rows; per-row means divide each row by its own length and
    then by the row count."""
    cfg = train.Config(
        prompts=4, group=4, max_tokens=6, lr=1e-3, steps=1, micro=3,
        dr_norm=dr_norm, max_grad_norm=1e9, grad_checkpointing=False,
    )  # fmt: skip
    trainer, _ = _setup(cfg, reward=_mixed)
    oracle = copy.deepcopy(trainer.policy)
    prompts, comps = _fixed_rollouts(trainer)
    got = _grads_at_step(trainer)
    rec = trainer.step(0, PROBLEMS[:4])
    rewards = torch.tensor(
        [_mixed(trainer.tok.decode(c, skip_special_tokens=True), PROBLEMS[i // 4], 0)
         for i, c in enumerate(comps)]
    )  # fmt: skip
    adv = rewards - rewards.view(4, 4).mean(1).repeat_interleave(4)
    assert (adv < 0).any() and (adv > 0).any()
    assert rec.rows_trained == int((adv != 0).sum())  # negative rows train too
    rows_p = [prompts[i // 4] for i in range(16)]
    ids, am, npr = train.pad_batch(rows_p, comps, trainer.pad)
    oracle.train()
    logp = train.grpo.sequence_logprobs(oracle, ids, am)
    mask = train.grpo.completion_mask(am, npr)
    per_row = (logp * mask).sum(1)
    if dr_norm:
        loss = -(adv * per_row).sum() / (cfg.max_tokens * 16)
    else:
        loss = -(adv * per_row / mask.sum(1)).sum() / 16
    loss.backward()
    for g, p in zip(got[0], oracle.parameters()):
        assert torch.allclose(g, p.grad, atol=1e-7, rtol=1e-4)


def test_skipping_matches_training_every_row_across_a_step_that_learns_nothing():
    """Step 0 learns, step 1 ties every group. Training every row would
    still step AdamW at step 1 (zero gradients, moving the weights through
    its moments); the skipping arm must land on the same weights."""
    cfg = train.Config(
        prompts=4, group=4, max_tokens=6, lr=1e-2, steps=2, grad_checkpointing=False
    )
    calls = {"n": 0}

    def then_tie(text, problem, n):
        calls["n"] += 1
        return _mixed(text, problem, n) if calls["n"] <= 16 else 0.0

    real = train.grpo.group_advantages

    def no_zeros(r, g, std_norm=False):  # every row trains, with ~zero weight
        out = real(r, g, std_norm)
        return torch.where(out == 0, torch.full_like(out, 1e-30), out)

    arms = []
    for train_all in (False, True):
        calls["n"] = 0
        trainer, _ = _setup(cfg, reward=then_tie)
        if train_all:
            train.grpo.group_advantages = no_zeros
        try:
            for s in range(2):
                torch.manual_seed(5 + s)
                trainer.step(s, PROBLEMS[:4])
        finally:
            train.grpo.group_advantages = real
        arms.append(trainer)
    moved = False
    for pa, pb, p0 in zip(
        arms[0].policy.parameters(),
        arms[1].policy.parameters(),
        _setup(cfg)[0].policy.parameters(),
    ):
        assert torch.allclose(pa, pb, atol=1e-7)
        moved |= not torch.equal(pa, p0)
    assert moved


def test_with_a_kl_term_every_row_trains():
    cfg = train.Config(
        prompts=4, group=4, max_tokens=6, lr=1e-3, steps=1, beta=0.1,
        grad_checkpointing=False,
    )  # fmt: skip
    torch.manual_seed(0)
    engine = tiny_runner()
    policy = copy.deepcopy(engine.model).train()
    ref = copy.deepcopy(engine.model).eval()
    be = rollout.NanoserveRollout(engine, num_blocks=512, block_size=4, stops=())
    trainer = train.GRPOTrainer(
        policy, engine.tokenizer, be, engine, lambda *a: 1.0, cfg, ref
    )
    rec = trainer.step(0, PROBLEMS)
    assert rec.rows_trained == 16 and rec.groups_learning == 0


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


def test_the_other_engine_follows_the_policy_across_a_step_that_learns_nothing():
    """Step 0 learns on nanoserve; step 1 serves from HF and ties every
    group. AdamW still moves the weights at step 1 (its moments), so the
    nanoserve engine, which did not serve step 1, must be synced too."""
    cfg = train.Config(
        prompts=4, group=8, max_tokens=8, lr=3e-3, steps=2, grad_checkpointing=False
    )
    calls = {"n": 0}

    def then_tie(text, problem, n):
        calls["n"] += 1
        return _reward_lower(text, problem, n) if calls["n"] <= 32 else 0.0

    trainer, engine = _setup(cfg, reward=then_tie)
    hf_engine = tiny_runner()
    trainer.add_backend(
        "hf",
        rollout.HFRollout(hf_engine.model, hf_engine.tokenizer, stops=()),
        hf_engine,
    )
    ids = torch.tensor([list(b"Question: q1")])
    assert trainer.step(0, PROBLEMS).rows_trained > 0
    before = [p.detach().clone() for p in trainer.policy.parameters()]
    trainer.use("hf")
    rec = trainer.step(1, PROBLEMS)
    assert rec.rows_trained == 0
    assert any(
        not torch.equal(a, b) for a, b in zip(before, trainer.policy.parameters())
    )
    with torch.no_grad():
        want = trainer.policy.eval()(input_ids=ids).logits
        for eng in (engine, hf_engine):
            assert torch.allclose(eng.model(input_ids=ids).logits, want, atol=1e-5)
