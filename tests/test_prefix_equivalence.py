"""Prefix caching in the paged serving path must be token-exact against naive
decoding: a hit replaces the shared prefix's prefill with the cached KV, and
the suffix is prefilled against it at the right positions.

Guarded (loads Qwen2.5-0.5B on CPU):
    RUN_SLOW=1 python -m pytest tests/test_prefix_equivalence.py -q
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 (loads the model)"
)

MODEL = "Qwen/Qwen2.5-0.5B"
N = 8
BS = 4
SYSTEM = (
    "You are a careful assistant. Answer in one short sentence, with no "
    "preamble and no follow-up question. "
)


@pytest.fixture(autouse=True)
def _every_prefix_hit_counts(monkeypatch):
    # short system prompt: take every hit, below the served threshold too
    monkeypatch.setattr("server.paged_exec.PREFIX_MIN_TOKENS", 0)


QUESTIONS = [
    "What is two plus two?",
    "Name one primary color.",
    "Who wrote Hamlet?",
    "What is the capital of Peru?",
]


@pytest.fixture(scope="module")
def ctx():
    import torch

    from server.model import ModelRunner, sample
    from server.request import Request, SamplingParams

    torch.set_num_threads(2)
    m = ModelRunner(MODEL, device="cpu")
    m.warmup()

    def naive(ids):
        sp = SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True)
        logits, kv, cur = m.prefill(ids)
        toks = [sample(logits, sp)]
        while len(toks) < N:
            logits, kv, cur = m.decode(toks[-1], kv, cur)
            toks.append(sample(logits, sp))
        return toks

    return m, Request, SamplingParams, naive


def _req(Request, SamplingParams, rid, ids):
    r = Request(
        rid,
        "",
        SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True),
        prompt_ids=list(ids),
    )
    return r


def _serve(state, reqs):
    """Admit, run to completion, release: what the engine does."""
    state.add(reqs)
    while state.any_active:
        state.step()
    state.evict(list(range(state.size)))


def test_shared_system_prompt_hits_and_stays_exact(ctx):
    from server.paged_exec import PagedBatchState

    m, Request, SamplingParams, naive = ctx
    state = PagedBatchState(m, num_blocks=512, block_size=BS, prefix_cache=True)
    prompts = [m.encode(SYSTEM + q) for q in QUESTIONS]
    shared = len(m.encode(SYSTEM))
    assert shared >= 2 * BS, "the system prompt must span at least two blocks"

    out, cached = [], []
    for i, ids in enumerate(prompts):
        r = _req(Request, SamplingParams, i, ids)
        _serve(state, [r])
        out.append(r.output_tokens)
        cached.append(r.cached_tokens)

    for ids, got in zip(prompts, out):
        assert got == naive(ids), m.decode_text(ids)
    assert cached[0] == 0
    # later prompts reuse at least the system prompt's full blocks
    assert all(c >= (shared // BS) * BS - BS for c in cached[1:]), cached
    st = state.alloc.stats()
    assert st["hits"] == len(prompts) - 1 and st["tokens_reused"] == sum(cached)


def test_mixed_batch_of_hits_and_misses(ctx):
    from server.paged_exec import PagedBatchState

    m, Request, SamplingParams, naive = ctx
    state = PagedBatchState(m, num_blocks=512, block_size=BS, prefix_cache=True)
    warm = m.encode(SYSTEM + QUESTIONS[0])
    _serve(state, [_req(Request, SamplingParams, 0, warm)])
    batch_ids = [
        m.encode(SYSTEM + QUESTIONS[1]),  # hit
        m.encode("Completely unrelated text about rivers."),  # miss
        m.encode(SYSTEM + QUESTIONS[2]),  # hit
        m.encode("x"),  # miss, one token
    ]
    reqs = [
        _req(Request, SamplingParams, i + 1, ids) for i, ids in enumerate(batch_ids)
    ]
    _serve(state, reqs)
    for r in reqs:
        assert r.output_tokens == naive(r.prompt_ids), r.prompt_ids
    assert reqs[0].cached_tokens > 0 and reqs[2].cached_tokens > 0
    assert reqs[1].cached_tokens == 0 and reqs[3].cached_tokens == 0


def test_next_turn_reuses_the_generated_reply(ctx):
    from server.paged_exec import PagedBatchState

    m, Request, SamplingParams, naive = ctx
    state = PagedBatchState(m, num_blocks=512, block_size=BS, prefix_cache=True)
    turn1 = m.encode(SYSTEM + QUESTIONS[3])
    r1 = _req(Request, SamplingParams, 0, turn1)
    _serve(state, [r1])
    # the chat history grows by the reply; the next question follows it
    turn2 = turn1 + r1.output_tokens + m.encode(" And its largest city?")
    r2 = _req(Request, SamplingParams, 1, turn2)
    _serve(state, [r2])
    assert r2.output_tokens == naive(turn2)
    # blocks holding generated tokens were registered at release: the hit
    # runs past the prompt into the reply (all but the last stored token)
    reply_stored = len(turn1) + len(r1.output_tokens) - 1
    assert r2.cached_tokens >= (reply_stored // BS) * BS - BS
    assert r2.cached_tokens > len(turn1) - BS


def test_exact_under_memory_pressure_with_evictions(ctx):
    from server.paged_exec import PagedBatchState

    m, Request, SamplingParams, naive = ctx
    # room for one request's span plus three blocks: every later request
    # must reclaim cached blocks (the shared ones it holds are protected)
    ids = [m.encode(SYSTEM + q) for q in QUESTIONS]
    span = max(len(i) for i in ids) + N
    blocks = (span + BS - 1) // BS + 3
    state = PagedBatchState(m, num_blocks=blocks, block_size=BS, prefix_cache=True)
    for round_ in range(2):
        for i, p in enumerate(ids):
            r = _req(Request, SamplingParams, 10 * round_ + i, p)
            _serve(state, [r])
            assert r.output_tokens == naive(p)
    assert state.alloc.evictions > 0
    # everything released: every block is free or cached-and-reclaimable
    assert state.alloc.num_used == 0 and state.alloc.num_free == blocks
    assert not state.alloc.tables and state.alloc.num_blocks == blocks


def test_service_wiring_reports_cached_tokens(ctx):
    from server.service import InferenceService

    m, Request, SamplingParams, naive = ctx
    svc = InferenceService(
        m, engine="paged", max_batch=4, num_blocks=256, block_size=BS, prefix_cache=True
    )
    try:
        a = svc.generate(SYSTEM + QUESTIONS[0], max_tokens=N, ignore_eos=True)
        b = svc.generate(SYSTEM + QUESTIONS[1], max_tokens=N, ignore_eos=True)
        assert a["cached_tokens"] == 0 and b["cached_tokens"] > 0
        assert b["tokens"] == N
        assert (
            m.encode(SYSTEM + QUESTIONS[1])[: b["cached_tokens"]]
            == m.encode(SYSTEM + QUESTIONS[0])[: b["cached_tokens"]]
        )
        text = svc.prometheus()
        assert "nanoserve_prefix_cache_hits_total 1" in text
        assert f"nanoserve_prefix_tokens_reused_total {b['cached_tokens']}" in text
    finally:
        svc.stop()
