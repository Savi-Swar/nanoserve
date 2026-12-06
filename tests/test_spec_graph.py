"""spec_graph (server/spec_graph.py) on the tiny random Qwen2, on the CPU.

The verify step feeds each row's last token and draft as extra decode rows
over the row's own block table. These tests check it against the plain
greedy reference with three drafters: prompt lookup (what serving uses), an
oracle that proposes the reference's own continuation (every draft token
accepted, so committed positions come from draft rows), and one that always
proposes wrong tokens (every draft rejected, so rejected KV must never be
read). On the CPU the step runs the fused path's gather fallback; the CUDA
graph replay of the same rows is checked on a GPU by scripts/kaggle_specprof.py.
"""

from __future__ import annotations

import pytest

from server.model import sample
from server.request import Request, SamplingParams
from tests.tiny import tiny_runner

PROMPTS = ["hello world", "abc", "The quick brown fox jumps", "x"]
N = 24


def _sp(n=N):
    return SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True)


def _reqs(n=N):
    return [Request(i, p, _sp(n)) for i, p in enumerate(PROMPTS)]


@pytest.fixture(scope="module")
def m():
    return tiny_runner()


@pytest.fixture(scope="module")
def ref(m):
    out = []
    for p in PROMPTS:
        logits, kv, cur = m.prefill(m.encode(p))
        toks = [sample(logits, _sp())]
        while len(toks) < N:
            logits, kv, cur = m.decode(toks[-1], kv, cur)
            toks.append(sample(logits, _sp()))
        out.append(toks)
    return out


@pytest.fixture
def attn(m):
    from server.kernels.paged_attention_triton import (
        restore_attention,
        use_triton_attention,
    )

    prev = use_triton_attention(m.model)
    yield
    restore_attention(m.model, prev)


def _state(m, **kw):
    from server.spec_graph import SpecGraphState

    return SpecGraphState(m, num_blocks=256, block_size=8, max_batch=4, **kw)


def _drain(st):
    steps = 0
    while st.any_active:
        st.step()
        steps += 1
    return steps


def test_prompt_lookup_matches_reference(m, ref, attn):
    st = _state(m, ngram=2, draft=4)
    reqs = _reqs()
    st.add(reqs)
    _drain(st)
    assert [r.output_tokens for r in reqs] == ref
    assert st.committed_tokens == sum(
        len(t) - 1 for t in ref
    )  # first token from prefill
    assert st.graph_steps == 0  # no CUDA here: every step took the eager path


def test_oracle_drafts_are_all_accepted_and_exact(m, ref, attn):
    st = _state(m, draft=5)
    reqs = _reqs()
    st.add(reqs)
    want = {r.id: ref[r.id] for r in reqs}
    # propose the reference's own next tokens: every draft must be accepted
    st._lookup = lambda ctx: _oracle(st, ctx, want)
    steps = _drain(st)
    assert [r.output_tokens for r in reqs] == ref
    assert st.draft_accepted == st.draft_proposed > 0
    # 23 tokens after prefill, up to 6 per step: 4 steps instead of 23
    assert steps <= 5


def _oracle(st, ctx, want):
    for i in range(st.size):
        if st.context[i] is ctx:
            r = st.reqs[i]
            got = len(r.output_tokens)
            return want[r.id][got : got + st.draft_len]
    raise AssertionError("context not found")


def test_wrong_drafts_are_all_rejected_and_exact(m, ref, attn):
    st = _state(m, draft=4)
    reqs = _reqs()
    st.add(reqs)
    want = {r.id: ref[r.id] for r in reqs}

    def wrong(ctx):
        d = _oracle(st, ctx, want)
        return [(t + 1) % 258 for t in d]  # never the model's token

    st._lookup = wrong
    steps = _drain(st)
    assert [r.output_tokens for r in reqs] == ref
    assert st.draft_accepted == 0 and st.draft_proposed > 0
    assert steps == N - 1


def test_drafts_stop_at_max_tokens(m, attn):
    st = _state(m, draft=8)
    reqs = [Request(0, "hello world", _sp(3))]
    st.add(reqs)
    st._lookup = lambda ctx: [1] * 8
    d = st._drafts()
    # 1 token from prefill, 2 still to emit: at most 1 draft token + the next
    assert d == [[1]]


def test_refuses_the_fused_rope_attention_flag(m, monkeypatch, attn):
    from server.kernels import fused_rope_attention as fra

    monkeypatch.setattr(fra, "FUSED_ATTN", 1)
    with pytest.raises(ValueError, match="NANOSERVE_FUSED_ATTN"):
        _state(m)


@pytest.mark.parametrize("lookup", [None, "longest2-4"])
def test_engine_serves_reference_tokens_and_restores_attention(m, ref, lookup):
    import time

    from server.engine import ENGINES

    before = m.model.config._attn_implementation
    done = []
    eng = ENGINES["spec_graph"](
        m,
        on_finish=done.append,
        max_batch=4,
        num_blocks=128,
        block_size=8,
        ngram=2,
        lookup=lookup,
    )
    eng.start()
    reqs = _reqs()
    for r in reqs:
        eng.submit(r)
    t0 = time.time()
    while len(done) < len(reqs) and time.time() - t0 < 60:
        time.sleep(0.01)
    eng.stop()
    assert sorted(r.id for r in done) == [0, 1, 2, 3]
    assert [r.output_tokens for r in reqs] == ref
    s = eng.stats()
    assert s["committed"] == sum(len(t) - 1 for t in ref) and s["graph_steps"] == 0
    assert m.model.config._attn_implementation == before


def test_eos_inside_an_accepted_draft_ends_the_row_there(m, ref, attn, monkeypatch):
    # pick an EOS that the reference emits mid-row (never as the prefill
    # token): oracle drafts carry it and the tokens after it, and acceptance
    # must stop right after it
    eos = next(
        t[k]
        for t in ref
        for k in range(2, N - 2)
        if t[k] not in t[:k] and all(r[0] != t[k] for r in ref)
    )
    monkeypatch.setattr(m, "eos_id", eos)
    sp = SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=False)
    reqs = [Request(i, p, sp) for i, p in enumerate(PROMPTS)]
    st = _state(m, draft=8)
    st.add(reqs)
    want = {r.id: ref[r.id] for r in reqs}
    st._lookup = lambda ctx: _oracle(st, ctx, want)
    _drain(st)
    for r in reqs:
        t = ref[r.id]
        cut = t.index(eos) + 1 if eos in t else len(t)
        assert r.output_tokens == t[:cut], r.id
    assert any(eos in t for t in ref)
