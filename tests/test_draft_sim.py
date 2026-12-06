"""bench/draft_sim.py: the offline replay must count exactly the verify
steps the engine takes, or its policy ranking means nothing."""

from __future__ import annotations

import pytest

from bench.draft_sim import policies, replay, score
from server.request import Request, SamplingParams
from server.spec_draft import match_lookup, parse_lookup, prompt_lookup
from tests.tiny import tiny_runner

# repetitive prompts so prompt lookup finds matches on the tiny model
PROMPTS = [
    "abc abc abc abc abc",
    "the cat sat on the mat the cat sat on",
    "1 2 3 4 1 2 3 4 1 2",
    "x y x y x y x",
]
N = 40


def test_parse_lookup_and_names():
    assert parse_lookup("recent3") == ("recent", 3, 3)
    assert parse_lookup("longest2-4") == ("longest", 4, 2)
    for bad in ("recent", "newest3", "recent4-2", "recent0"):
        with pytest.raises(ValueError):
            parse_lookup(bad)
    assert {"recent3", "longest2-4", "earliest2-6"} <= set(policies())


def test_match_lookup_recent_is_the_old_prompt_lookup():
    import random

    rng = random.Random(0)
    for _ in range(300):
        ctx = [rng.randrange(4) for _ in range(rng.randrange(1, 30))]
        for n in (1, 2, 3):
            assert match_lookup(ctx, n, n, 8, "recent") == prompt_lookup(ctx, n, 8)


def test_match_lookup_policies():
    ctx = [1, 2, 3, 9, 1, 2, 3, 8, 7, 1, 2, 3]
    assert match_lookup(ctx, 3, 3, 2, "recent") == [8, 7]
    assert match_lookup(ctx, 3, 3, 2, "earliest") == [9, 1]
    # longest: both have 2 tokens available at k=2, tie goes to most recent
    assert match_lookup(ctx, 3, 3, 2, "longest") == [8, 7]
    # back-off: no 4-gram match, the 3-gram one is used
    assert match_lookup(ctx, 4, 3, 2, "recent") == [8, 7]
    assert match_lookup([5, 6, 7], 3, 2, 4, "recent") == []
    # "longest" prefers an occurrence with more continuation
    ctx = [4, 5, 0, 0, 0, 0, 4, 5, 1, 4, 5]
    assert match_lookup(ctx, 2, 2, 4, "recent") == [1, 4, 5]
    assert match_lookup(ctx, 2, 2, 4, "longest") == [0, 0, 0, 0]


@pytest.fixture(scope="module")
def m():
    return tiny_runner()


@pytest.mark.parametrize("policy", ["recent2", "recent3", "longest2-4", "earliest2-4"])
def test_replay_counts_the_engines_own_steps(m, policy):
    """The engine serving a lookup policy and the replay of that policy over
    the engine's own output take the same steps; the output is the plain
    greedy one whatever the policy."""
    from server.kernels.paged_attention_triton import (
        restore_attention,
        use_triton_attention,
    )
    from server.spec_graph import SpecGraphState

    sp = SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True)
    reqs = [Request(i, p, sp) for i, p in enumerate(PROMPTS)]
    prev = use_triton_attention(m.model)
    try:
        steps = []
        for r in reqs:  # one row at a time: steps are per request
            st = SpecGraphState(
                m, num_blocks=256, block_size=8, draft=8, max_batch=1, lookup=policy
            )
            st.add([r])
            s = 0
            while st.any_active:
                st.step()
                s += 1
            steps.append(s)
    finally:
        restore_attention(m.model, prev)
    propose = policies(8)[policy]
    for r, s in zip(reqs, steps):
        got = replay(m.encode(r.prompt), r.output_tokens, propose)
        assert got["steps"] == s, (r.id, got, s)
        assert r.output_tokens == _greedy(m, r.prompt)


def _greedy(m, prompt):
    from server.model import sample

    sp = SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True)
    logits, kv, cur = m.prefill(m.encode(prompt))
    toks = [sample(logits, sp)]
    while len(toks) < N:
        logits, kv, cur = m.decode(toks[-1], kv, cur)
        toks.append(sample(logits, sp))
    return toks


def test_replay_counts_steps_with_partly_accepted_drafts(m):
    """A drafter that knows the greedy output but gets one token wrong at a
    context-dependent place: acceptance lengths vary step to step, and the
    replay must still count the engine's steps exactly."""
    from server.kernels.paged_attention_triton import (
        restore_attention,
        use_triton_attention,
    )
    from server.spec_graph import SpecGraphState

    sp = SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True)
    prev = use_triton_attention(m.model)
    try:
        for i, p in enumerate(PROMPTS):
            prompt = m.encode(p)
            ref = Request(i, p, sp)
            st = SpecGraphState(m, num_blocks=256, block_size=8, draft=8, max_batch=1)
            st.add([ref])
            while st.any_active:
                st.step()
            out = ref.output_tokens

            def bent(ctx, out=out, prompt=prompt):
                at = len(ctx) - len(prompt)  # next output index
                d = list(out[at : at + 8])
                j = len(ctx) % 5
                if j < len(d):
                    d[j] = (d[j] + 1) % 258
                return d

            r = Request(i, p, sp)
            st = SpecGraphState(m, num_blocks=256, block_size=8, draft=8, max_batch=1)
            st.add([r])
            st._lookup = bent
            steps = 0
            while st.any_active:
                st.step()
                steps += 1
            assert r.output_tokens == out
            got = replay(prompt, out, bent)
            assert got["steps"] == steps, (i, got, steps)
            assert got["accepted"] == st.draft_accepted
            assert got["drafted"] == st.draft_proposed
            assert 0 < st.draft_accepted < st.draft_proposed
    finally:
        restore_attention(m.model, prev)


def test_score_has_the_serving_policy_and_totals():
    refs = {"prompt_ids": [[1, 2, 3, 1, 2]], "output_ids": [[3, 1, 2, 3, 1, 2]]}
    res = score(refs, k=8)
    assert res["recent3"]["committed"] == 5
    assert res["recent3"]["steps"] >= 1
    assert all(r["accepted"] <= r["drafted"] for r in res.values())


def test_generate_off_cuda_is_plain_greedy(m, monkeypatch):
    """The CPU reference path (no graphs, no Triton) returns every prompt's
    greedy output at full length, the same tokens the plain engine gives."""
    import argparse

    import bench.grounded_edit
    import server.model
    from bench.draft_sim import generate

    monkeypatch.setattr(server.model, "ModelRunner", lambda *a, **k: m)
    monkeypatch.setattr(bench.grounded_edit, "prompts", lambda: PROMPTS)
    out = generate(argparse.Namespace(model="tiny", device="cpu", max_tokens=N))
    assert out["engine"] == "paged"
    assert out["prompt_ids"] == [m.encode(p) for p in PROMPTS]
    assert out["output_ids"] == [_greedy(m, p) for p in PROMPTS]
