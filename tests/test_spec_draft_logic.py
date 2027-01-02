"""Draft-model speculative decoding against fake models: the acceptance and
cache bookkeeping, with no weights.

The fake target's next token is a fixed function of the last two tokens; the
fake caches are plain lists, and every call asserts the caller's notion of
the cache length matches the list, so a cropping or position mistake fails
loudly. Drafts are scored against what the target would emit.
"""

from __future__ import annotations

import pytest
import torch

from server.request import Request, SamplingParams
from server.spec_draft import DraftSpecEngine, GreedyDrafter

V = 64
EOS = 0


def target_next(ctx):
    return (ctx[-1] * 7 + (ctx[-2] if len(ctx) > 1 else 0) * 3 + 5) % (V - 1) + 1


class FakeModel:
    """prefill/decode/decode_many/crop_cache over a list 'cache'."""

    def __init__(self, nxt, eos_after=None):
        self.nxt = nxt
        self.eos_id = EOS
        self.calls = 0
        self.eos_after = eos_after  # emit EOS once the context reaches this length

    def _row(self, ctx):
        t = self.nxt(ctx)
        if self.eos_after is not None and len(ctx) >= self.eos_after:
            t = EOS
        r = torch.full((V,), -1.0)
        r[t] = 1.0
        return r

    def encode(self, prompt):
        return [ord(c) % (V - 1) + 1 for c in prompt]

    def prefill(self, ids):
        self.calls += 1
        cache = list(ids)
        return self._row(cache).unsqueeze(0), cache, len(cache)

    def decode(self, tok, cache, cur):
        self.calls += 1
        assert len(cache) == cur, (len(cache), cur)
        cache.append(tok)
        return self._row(cache).unsqueeze(0), cache, cur + 1

    def decode_many(self, toks, cache, cur):
        self.calls += 1
        assert len(cache) == cur, (len(cache), cur)
        rows = []
        for t in toks:
            cache.append(t)
            rows.append(self._row(cache))
        return torch.stack(rows), cache, cur + len(toks)

    def crop_cache(self, cache, n):
        del cache[n:]
        return cache

    def sync(self):
        pass


def naive(model, ids, n, ignore_eos=True):
    ctx = list(ids)
    out = []
    while len(out) < n:
        t = int(model._row(ctx).argmax())
        out.append(t)
        ctx.append(t)
        if not ignore_eos and t == EOS:
            break
    return out


def run(engine, prompt_ids, n, ignore_eos=True, temperature=0.0):
    req = Request(
        1,
        "",
        SamplingParams(max_tokens=n, temperature=temperature, ignore_eos=ignore_eos),
        prompt_ids=list(prompt_ids),
    )
    engine.submit(req)  # as served; the worker is not running, so run it here
    engine._process(req)
    return req


def drafter_with(nxt):
    return lambda: GreedyDrafter(FakeModel(nxt))


@pytest.mark.parametrize("n", [1, 2, 7, 40])
def test_perfect_draft_is_exact_and_saves_forwards(n):
    target = FakeModel(target_next)
    eng = DraftSpecEngine(target, drafter_factory=drafter_with(target_next), max_k=6)
    req = run(eng, [3, 9, 4], n)
    assert req.output_tokens == naive(target, [3, 9, 4], n)
    assert req.status == "done"
    if n >= 20:
        assert eng.stats()["tokens_per_forward"] > 4
        assert eng.stats()["draft_accept_rate"] == 1.0


def test_partly_wrong_draft_is_exact():
    def sometimes_wrong(ctx):
        t = target_next(ctx)
        return t if len(ctx) % 3 else (t % (V - 1)) + 1

    target = FakeModel(target_next)
    eng = DraftSpecEngine(target, drafter_factory=drafter_with(sometimes_wrong))
    for prompt in ([1], [5, 6], [7, 8, 9, 10, 11]):
        req = run(eng, prompt, 50)
        assert req.output_tokens == naive(target, prompt, 50)
    s = eng.stats()
    assert 0 < s["draft_accept_rate"] < 1
    assert s["tokens_per_forward"] > 1


def test_useless_draft_is_exact_and_shrinks_k():
    target = FakeModel(target_next)
    eng = DraftSpecEngine(
        target, drafter_factory=drafter_with(lambda c: EOS + 1), max_k=6, start_k=6
    )
    req = run(eng, [2, 2], 30)
    assert req.output_tokens == naive(target, [2, 2], 30)
    s = eng.stats()
    # k halves to 1 after three rejections, so almost every forward commits 1
    assert s["proposed"] < 30 + 6 + 3 + 2
    assert s["tokens_per_forward"] >= 0.95


def test_eos_stops_when_not_ignored():
    target = FakeModel(target_next, eos_after=12)
    eng = DraftSpecEngine(target, drafter_factory=drafter_with(target_next))
    req = run(eng, [4, 4, 4], 50, ignore_eos=False)
    ref = naive(target, [4, 4, 4], 50, ignore_eos=False)
    assert req.output_tokens == ref and ref[-1] == EOS and len(ref) < 50


def test_sampled_requests_fall_back_to_plain_decoding():
    target = FakeModel(target_next)
    eng = DraftSpecEngine(target, drafter_factory=drafter_with(target_next))
    req = run(eng, [1, 2], 10, temperature=0.0001)
    assert len(req.output_tokens) == 10
    assert eng.stats()["fallback_requests"] == 1 and eng.stats()["proposed"] == 0


def test_cancel_mid_request_stops_with_status():
    target = FakeModel(target_next)
    seen = []

    def on_token(r, t):
        seen.append(t)
        if len(seen) == 5:
            eng.cancel(r.id, status="done")

    eng = DraftSpecEngine(
        target, on_token=on_token, drafter_factory=drafter_with(target_next)
    )
    req = run(eng, [3, 3], 200)
    assert req.status == "done"
    assert len(req.output_tokens) < 200
    assert seen == req.output_tokens  # every committed token was streamed


def test_needs_a_draft():
    with pytest.raises(ValueError):
        DraftSpecEngine(FakeModel(target_next))


# --------------------------------------------------------------------------
# hybrid drafting: prompt lookup first, the draft model only on a miss
# --------------------------------------------------------------------------
def test_prompt_lookup_takes_the_most_recent_occurrence():
    from server.spec_draft import prompt_lookup

    ctx = [1, 2, 3, 9, 9, 1, 2, 3, 7, 8, 1, 2, 3]
    assert prompt_lookup(ctx, 3, 4) == [7, 8, 1, 2]
    assert prompt_lookup(ctx, 3, 1) == [7]
    assert prompt_lookup(ctx, 3, 0) == []
    assert prompt_lookup([4, 5, 6], 3, 4) == []  # nothing earlier
    assert prompt_lookup([1, 2], 3, 4) == []  # shorter than the n-gram
    assert prompt_lookup([5, 6, 5, 6], 2, 9) == [5, 6]  # stops at the end


def hybrid(target_fn, draft_fn, ngram=2, lookup_max=8):
    from server.spec_draft import HybridDrafter

    dm = FakeModel(draft_fn)
    return dm, (lambda: HybridDrafter(GreedyDrafter(dm), ngram, lookup_max))


@pytest.mark.parametrize("n", [1, 3, 9, 60])
def test_hybrid_is_exact_and_lookup_spares_the_draft_model(n):
    # the target depends on the last two tokens only, so its output cycles
    # and the context soon repeats: lookup hits, a useless draft model rarely runs
    target = FakeModel(target_next)
    dm, factory = hybrid(target_next, lambda c: EOS + 1)
    eng = DraftSpecEngine(target, drafter_factory=factory, max_k=4)
    req = run(eng, [3, 9, 4], n)
    assert req.output_tokens == naive(target, [3, 9, 4], n)
    s = eng.stats()
    if n == 60:
        assert s["lookup_rounds"] > 0 and s["lookup_accepted"] > 0
        assert s["tokens_per_forward"] > 2
        assert dm.calls < s["forwards"]  # the draft model skipped the hit rounds


def test_hybrid_wrong_lookups_and_partial_drafts_stay_exact():
    # a prompt full of decoys: every 2-gram the target produces also appears
    # earlier followed by something else
    target = FakeModel(target_next)
    ref = naive(target, [6, 1], 30)
    decoys = []
    for a, b in zip(ref, ref[1:]):
        decoys += [a, b, (b * 5) % (V - 1) + 1]

    def sometimes_wrong(ctx):
        t = target_next(ctx)
        return t if len(ctx) % 4 else (t % (V - 1)) + 1

    dm, factory = hybrid(target_next, sometimes_wrong)
    eng = DraftSpecEngine(target, drafter_factory=factory)
    prompt = decoys + [6, 1]
    req = run(eng, prompt, 50)
    assert req.output_tokens == naive(target, prompt, 50)
    assert eng.stats()["lookup_rounds"] > 0


def test_hybrid_respects_max_tokens_exactly():
    target = FakeModel(target_next)
    for n in range(1, 14):
        dm, factory = hybrid(target_next, target_next, lookup_max=16)
        eng = DraftSpecEngine(target, drafter_factory=factory)
        # [2, 7] then its true continuation, then [2, 7] again: the lookup
        # proposes up to 16 correct tokens at once, more than max_tokens
        prompt = [2, 7] + naive(target, [2, 7], 40) + [2, 7]
        req = run(eng, prompt, n)
        assert req.output_tokens == naive(target, prompt, n), n
        # n <= 2 leaves no room for a draft after the target's own token
        assert eng.stats()["lookup_rounds"] == (1 if n > 2 else 0), n
