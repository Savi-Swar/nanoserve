"""Sampling log-probs (SamplingParams.logprobs): the sampler's values against
formulas written out here, the paged engine's against a teacher-forced
forward of the same model, the rollout's cut, the refusals on paths that do
not record them, and the trainer's sampler-trainer gap (rl/train.py)."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from rl import grpo, rollout, tasks, train
from server.batched import _sample_batch, _sample_rows
from server.request import Request, SamplingParams
from tests.tiny import tiny_runner


def _reqs(params: list[SamplingParams]) -> list[Request]:
    return [Request(i, "", p) for i, p in enumerate(params)]


def _nucleus_logprob(row: torch.Tensor, tok: int, temp: float, top_p: float) -> float:
    """log p(tok) under softmax(row / temp) renormalized over the smallest
    sorted prefix whose mass before each token is within top_p, in float64."""
    p = torch.softmax(row.double() / temp, dim=-1)
    sp, si = torch.sort(p, descending=True)
    keep = (torch.cumsum(sp, 0) - sp) <= top_p
    kept = {int(i) for i in si[keep]}
    assert tok in kept
    return math.log(float(p[tok]) / float(sp[keep].sum()))


@pytest.mark.parametrize("top_p", [1.0, 0.7])
def test_sampled_rows_get_the_log_prob_of_their_draw(top_p):
    torch.manual_seed(0)
    logits = torch.randn(12, 50) * 3
    params = [SamplingParams(temperature=t, top_p=top_p) for t in (0.6, 1.0, 1.4)] * 4
    box = []
    toks = _sample_rows(logits.clone(), _reqs(params), box)
    assert len(box) == 1 and box[0].dtype == torch.float32 and box[0].shape == (12,)
    for i, p in enumerate(params):
        want = _nucleus_logprob(logits[i], int(toks[i]), p.temperature, p.top_p)
        assert abs(float(box[0][i]) - want) < 1e-5, i


def test_greedy_rows_get_the_log_softmax_at_their_argmax():
    torch.manual_seed(1)
    logits = torch.randn(6, 40) * 2
    params = [SamplingParams(temperature=0.0), SamplingParams(temperature=0.9)] * 3
    box = []
    toks = _sample_rows(logits.clone(), _reqs(params), box)
    ls = torch.log_softmax(logits.double(), dim=-1)
    for i in (0, 2, 4):
        assert int(toks[i]) == int(logits[i].argmax())
        assert abs(float(box[0][i]) - float(ls[i, toks[i]])) < 1e-5
    # an all-greedy batch takes the argmax path, with the same values
    g = [SamplingParams(temperature=0.0, logprobs=True)] * 6
    box2 = []
    toks2 = _sample_batch(logits.clone(), _reqs(g), box2)
    assert torch.equal(toks2, logits.argmax(-1))
    assert torch.allclose(
        box2[0].double(), ls.gather(-1, toks2[:, None])[:, 0], atol=1e-5
    )


@pytest.mark.parametrize("top_p", [1.0, 0.8])
def test_recording_log_probs_leaves_the_draws_unchanged(top_p):
    logits = torch.randn(64, 100) * 2
    params = [SamplingParams(temperature=1.0, top_p=top_p)] * 64
    # two calls in a row: recording must not consume the generator either
    torch.manual_seed(7)
    plain = [_sample_rows(logits.clone(), _reqs(params)) for _ in range(2)]
    torch.manual_seed(7)
    box = []
    rec = [_sample_rows(logits.clone(), _reqs(params), box) for _ in range(2)]
    assert all(torch.equal(a, b) for a, b in zip(plain, rec)) and len(box) == 2


def test_no_request_asks_and_nothing_is_recorded():
    logits = torch.randn(4, 20)
    box = []
    _sample_batch(logits, _reqs([SamplingParams(temperature=1.0)] * 4), box)
    assert box == []


def test_a_path_without_a_box_refuses_a_request_for_log_probs():
    logits = torch.randn(3, 20)
    reqs = _reqs([SamplingParams(temperature=1.0, logprobs=True)] * 3)
    with pytest.raises(RuntimeError, match="does not record them"):
        _sample_batch(logits, reqs)
    greedy = _reqs([SamplingParams(temperature=0.0, logprobs=True)] * 3)
    with pytest.raises(RuntimeError, match="does not record them"):
        _sample_batch(torch.zeros(3, 1, dtype=torch.long), greedy, [])


def _oracle(model, prompt: list[int], out: list[int], temp: float, top_p: float):
    """Each output token's log-prob, teacher-forced through the model in
    float32, under the distribution the engine samples from."""
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([prompt + out])).logits[0]
    n = len(prompt)
    return [
        _nucleus_logprob(logits[n - 1 + k], tok, temp, top_p)
        for k, tok in enumerate(out)
    ]


@pytest.mark.parametrize(("temp", "top_p"), [(1.0, 1.0), (0.8, 0.9)])
def test_the_paged_engine_records_the_teacher_forced_log_probs(temp, top_p):
    runner = tiny_runner()
    ns = rollout.NanoserveRollout(runner, num_blocks=256, block_size=4, stops=())
    prompts = [list(b"Question: 1+1?\nAnswer:"), list(b"Q: hi")]
    params = SamplingParams(max_tokens=10, temperature=temp, top_p=top_p, logprobs=True)
    torch.manual_seed(3)
    comps, st = ns.generate(prompts, 3, params)
    assert st.logprobs is not None and len(st.logprobs) == len(comps) == 6
    for i, (comp, lps) in enumerate(zip(comps, st.logprobs)):
        assert len(lps) == len(comp) > 0
        want = _oracle(runner.model, prompts[i // 3], comp, temp, top_p)
        assert max(abs(a - b) for a, b in zip(lps, want)) < 1e-4, i


def test_the_rollout_cuts_log_probs_with_the_completion():
    """A stop text cuts completions; each row's log-probs are cut to its
    completion and still match the teacher-forced values. A request without
    the flag returns none."""
    runner = tiny_runner()
    p = SamplingParams(max_tokens=16, temperature=1.0, logprobs=True)
    torch.manual_seed(0)
    ns0 = rollout.NanoserveRollout(runner, num_blocks=256, block_size=4, stops=())
    comps0, _ = ns0.generate([list(b"Q:")], 8, p)
    # the commonest printable byte of a first draw, so some row is cut
    text = [t for c in comps0 for t in c if 33 <= t < 127]
    stop = chr(max(set(text), key=text.count))
    ns = rollout.NanoserveRollout(
        runner, num_blocks=256, block_size=4, stops=(stop,), stop_every=1
    )
    torch.manual_seed(0)
    comps, st = ns.generate([list(b"Q:")], 8, p)
    assert [len(x) for x in st.logprobs] == [len(c) for c in comps]
    # the cut is before the stop text: a cut row is short with no EOS
    assert all(stop not in ns.decode(c) for c in comps)
    assert any(len(c) < p.max_tokens and runner.eos_id not in c for c in comps)
    for c, lps in zip(comps, st.logprobs):
        want = _oracle(runner.model, list(b"Q:"), c, 1.0, 1.0)
        assert all(abs(a - b) < 1e-4 for a, b in zip(lps, want))  # may be empty
    _, st2 = ns.generate(
        [list(b"Q:")], 2, SamplingParams(max_tokens=4, temperature=1.0)
    )
    assert st2.logprobs is None


def test_in_a_mixed_batch_only_the_rows_that_ask_get_log_probs():
    """One row asks and one doesn't, admitted together and decoded together:
    the flagged row gets one value per token (admit and every step), the
    other none."""
    from server.paged_exec import PagedBatchState

    runner = tiny_runner()
    st = PagedBatchState(runner, num_blocks=128, block_size=4, fused=False)
    on = Request(
        0,
        "",
        SamplingParams(max_tokens=6, temperature=1.0, logprobs=True),
        prompt_ids=list(b"Q: a"),
    )
    off = Request(
        1, "", SamplingParams(max_tokens=6, temperature=1.0), prompt_ids=list(b"Q: b")
    )
    torch.manual_seed(0)
    st.add([on, off])
    assert len(on.output_logprobs) == len(on.output_tokens) == 1  # the admit
    assert off.output_logprobs == []
    while st.size:
        done = st.step()
        if done:
            st.evict(sorted(done))
    assert len(on.output_tokens) > 1
    assert len(on.output_logprobs) == len(on.output_tokens)
    assert off.output_logprobs == [] and len(off.output_tokens) > 1
    want = _oracle(runner.model, on.prompt_ids, on.output_tokens, 1.0, 1.0)
    assert all(abs(a - b) < 1e-4 for a, b in zip(on.output_logprobs, want))


def test_a_row_asking_for_log_probs_takes_the_recording_step():
    """The overlapped launch path doesn't record log-probs, so a batch with
    such a row is not overlapped even when it would be otherwise."""
    from server.paged_exec import PagedBatchState

    runner = tiny_runner()
    st = PagedBatchState(runner, num_blocks=128, block_size=4, fused=False)
    st.add([Request(0, "", SamplingParams(max_tokens=4), prompt_ids=list(b"Q: a"))])
    st.fused = True  # what can_overlap reads; no step is taken here
    assert st.can_overlap()
    st.add(
        [
            Request(
                1,
                "",
                SamplingParams(max_tokens=4, logprobs=True),
                prompt_ids=list(b"Q: b"),
            )
        ]
    )
    assert not st.can_overlap()


def test_the_sampler_layout_matches_the_completion_mask():
    prompts = [[1, 2, 3], [4, 5]]
    comps = [[6, 7], [8, 9, 10]]
    ids, am, npr = train.pad_batch(prompts, comps, 0)
    mask = grpo.completion_mask(am, npr)
    like = torch.zeros(mask.shape)
    slp = train._sampler_logp([[-0.5, -1.5], [-2.0, -3.0, -4.0]], npr, like)
    assert slp[mask.bool()].tolist() == [-0.5, -1.5, -2.0, -3.0, -4.0]
    assert float(slp[~mask.bool()].abs().sum()) == 0.0


def test_the_gap_sums_by_hand():
    logp = torch.tensor([[-1.0, -2.0, -0.5]])
    slogp = torch.tensor([[-1.1, -1.5, 9.0]])  # position 2 is masked
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    g = train._GapSums()
    g.add(logp, slogp, mask, clip=0.2)
    s = g.summary()
    d = [0.1, -0.5]
    assert s["tokens"] == 2
    assert s["mean"] == pytest.approx(sum(d) / 2)
    assert s["abs_mean"] == pytest.approx(0.3)
    assert s["max_abs"] == pytest.approx(0.5)
    assert s["ratio_max"] == pytest.approx(math.exp(0.1))
    assert s["kl_k3"] == pytest.approx(sum(math.exp(x) - x - 1 for x in d) / 2)
    assert s["outside_clip_frac"] == pytest.approx(0.5)  # exp(-0.5) < 0.8
    assert train._GapSums().summary() is None
    # every trained token's ratio below 1: masked positions (ratio 1) don't count
    g2 = train._GapSums()
    g2.add(
        torch.tensor([[-2.0, 0.0]]),
        torch.tensor([[-1.5, 0.0]]),
        torch.tensor([[1.0, 0.0]]),
        0.2,
    )
    assert g2.summary()["ratio_max"] == pytest.approx(math.exp(-0.5))


def _trainer(temperature=1.0, top_p=1.0, perturb=0.0):
    cfg = train.Config(
        prompts=4,
        group=4,
        max_tokens=8,
        lr=1e-3,
        micro=16,
        steps=1,
        seed=0,
        temperature=temperature,
        top_p=top_p,
        grad_checkpointing=False,
    )
    torch.manual_seed(0)
    engine = tiny_runner()
    policy = copy.deepcopy(engine.model).train()
    be = rollout.NanoserveRollout(engine, num_blocks=512, block_size=4, stops=())

    def reward(text, problem, n):
        return float(len(text) % 2)

    t = train.GRPOTrainer(policy, engine.tokenizer, be, engine, reward, cfg)
    if perturb:  # the engine off the policy, after the trainer's first sync
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for p in engine.model.parameters():
                p.add_(torch.randn(p.shape, generator=g) * perturb)
    return t


PROBLEMS = [tasks.Problem(f"q{i}", "0") for i in range(4)]


def test_on_the_cpu_the_trainer_and_the_engine_agree():
    """Same fp32 weights on both sides: the gap is rounding."""
    rec = _trainer().step(0, PROBLEMS)
    g = rec.extra["sampler_gap"]
    assert g is not None and g["tokens"] > 0
    assert g["tokens"] <= rec.rollout_tokens
    assert g["abs_mean"] < 1e-4 and g["kl_k3"] < 1e-8
    assert g["outside_clip_frac"] == 0.0


def test_a_policy_off_the_engine_shows_a_gap():
    """The engine's weights moved off the policy's before the rollout: the
    step measures the gap."""
    g = _trainer(perturb=0.05).step(0, PROBLEMS).extra["sampler_gap"]
    assert g["abs_mean"] > 1e-2 and g["kl_k3"] > 1e-4


@pytest.mark.parametrize(("temperature", "top_p"), [(0.7, 1.0), (1.0, 0.9)])
def test_off_temperature_one_the_gap_is_not_measured(temperature, top_p):
    rec = _trainer(temperature=temperature, top_p=top_p).step(0, PROBLEMS)
    assert rec.extra["sampler_gap"] is None
