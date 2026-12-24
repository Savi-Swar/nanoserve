"""The batch sampler's vectorized path (server/batched.py, _sample_rows):
greedy rows stay the argmax, sampling rows draw from the same distribution
model.sample draws from, and top-p keeps the same nucleus."""

from __future__ import annotations

import pytest
import torch

from server.batched import _sample_batch, _sample_rows
from server.request import Request, SamplingParams


def _req(t=1.0, p=1.0):
    return Request(0, "", SamplingParams(temperature=t, top_p=p))


def _freq(logits, req, n=20000):
    rows = logits.expand(n, -1).clone()
    toks = _sample_rows(rows, [req] * n)
    return torch.bincount(toks, minlength=logits.shape[-1]).float() / n


def test_sampling_rows_follow_softmax_over_temperature():
    torch.manual_seed(0)
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    for t in (1.0, 0.5, 2.0):
        want = torch.softmax(logits[0] / t, -1)
        got = _freq(logits, _req(t))
        # 20k draws: a 4-sigma band on each probability
        sd = (want * (1 - want) / 20000).sqrt()
        assert ((got - want).abs() <= 4 * sd + 1e-4).all(), (t, got, want)


def test_top_p_keeps_the_nucleus_model_sample_keeps():
    torch.manual_seed(1)
    # probabilities 0.5, 0.3, 0.15, 0.05: top_p 0.7 keeps the first two
    # (mass before token 2 is 0.8 > 0.7), renormalized to 5/8 and 3/8
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    got = _freq(probs.log(), _req(1.0, 0.7))
    assert got[2] == 0 and got[3] == 0
    assert float(got[0]) == pytest.approx(5 / 8, abs=0.015)
    # top_p 0.85 keeps the third token too (mass before it is 0.8)
    got = _freq(probs.log(), _req(1.0, 0.85))
    assert got[2] > 0 and got[3] == 0


def test_greedy_rows_in_a_mixed_batch_take_the_argmax():
    torch.manual_seed(2)
    logits = torch.randn(64, 50)
    reqs = [
        Request(i, "", SamplingParams(temperature=0.0 if i % 2 else 1.0))
        for i in range(64)
    ]
    toks = _sample_rows(logits, reqs)
    am = logits.argmax(-1)
    assert torch.equal(toks[1::2], am[1::2])
    # the sampling rows are draws, so not all of them are the argmax
    assert not torch.equal(toks[0::2], am[0::2])


def test_an_all_greedy_batch_is_unchanged():
    logits = torch.randn(8, 30)
    reqs = [Request(i, "", SamplingParams(temperature=0.0)) for i in range(8)]
    assert torch.equal(_sample_batch(logits, reqs), logits.argmax(-1))


def test_fp16_logits_sample_in_fp32(monkeypatch):
    """The temperature divide and the softmax run in fp32: fp16 logits of
    60000 at temperature 0.5 overflow fp16 (120000 > 65504), and the
    probabilities handed to multinomial are fp32 and equal
    softmax(logits.float() / T)."""
    logits = torch.tensor([[60000.0, 59968.0, 0.0], [1.0, 2.0, 3.0]]).half()
    seen = []
    real = torch.multinomial

    def spy(probs, n, *a, **k):
        seen.append(probs.detach().clone())
        return real(probs, n, *a, **k)

    monkeypatch.setattr(torch, "multinomial", spy)
    reqs = [_req(0.5), _req(1.3)]
    toks = _sample_rows(logits, reqs)
    want = torch.softmax(logits.float() / torch.tensor([[0.5], [1.3]]), -1)
    assert seen[0].dtype == torch.float32 and torch.equal(seen[0], want)
    assert toks[0] == 0


def test_each_row_samples_with_its_own_temperature_and_top_p():
    """One batch, four configurations interleaved row by row: every row
    follows its own temperature and nucleus, not row 0's."""
    torch.manual_seed(4)
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    configs = [(0.5, 1.0), (2.0, 1.0), (1.0, 0.7), (0.0, 1.0)]
    n = 8000
    reqs = [
        Request(
            i,
            "",
            SamplingParams(temperature=configs[i % 4][0], top_p=configs[i % 4][1]),
        )
        for i in range(4 * n)
    ]
    toks = _sample_rows(logits.expand(4 * n, -1).clone(), reqs)
    for k, (t, p) in enumerate(configs):
        got = torch.bincount(toks[k::4], minlength=4).float() / n
        if t == 0.0:
            assert got[0] == 1.0
            continue
        want = torch.softmax(logits[0] / t, -1)
        if p < 1.0:
            keep = (torch.cumsum(want, -1) - want) <= p
            want = torch.where(keep, want, torch.zeros_like(want))
            want = want / want.sum()
        sd = (want * (1 - want) / n).sqrt()
        assert ((got - want).abs() <= 4 * sd + 1e-4).all(), (t, p, got, want)
