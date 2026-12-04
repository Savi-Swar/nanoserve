"""Draft-model speculative decoding on the real 0.5B: token-exact against
naive greedy, through the engine and through the service (streaming, stop
strings, metrics).

One model load: the target drafts for itself (separate KV caches), which
exercises full acceptance, and a corrupting wrapper around that drafter
forces rejections at known positions, which exercises the crop-and-resume
path. The speedup itself needs a real small draft for a larger target and is
measured by bench/spec_draft_study.py in a quiet window.

    RUN_SLOW=1 python -m pytest tests/test_spec_draft.py -q
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 (loads the model)"
)

MODEL = "Qwen/Qwen2.5-0.5B"
PROMPTS = [
    "What is the capital of Japan and roughly how many people live there?",
    "List three prime numbers.",
    "def fibonacci(n):",
]
N = 40


@pytest.fixture(scope="module")
def ctx():
    import torch

    from server.model import ModelRunner, sample
    from server.request import Request, SamplingParams

    torch.set_num_threads(2)
    m = ModelRunner(MODEL, device="cpu")
    ref = []
    for p in PROMPTS:
        sp = SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True)
        logits, kv, cur = m.prefill(m.encode(p))
        toks = [sample(logits, sp)]
        while len(toks) < N:
            logits, kv, cur = m.decode(toks[-1], kv, cur)
            toks.append(sample(logits, sp))
        ref.append(toks)
    return m, Request, SamplingParams, ref


class Corrupting:
    """A real drafter whose every third proposed token is wrong."""

    def __init__(self, inner):
        self.inner = inner
        self.n = 0

    def start(self, ids):
        self.inner.start(ids)

    def propose(self, context, k, limit=None):
        out = self.inner.propose(context, k)
        fixed = []
        for t in out:
            self.n += 1
            fixed.append(t + 1 if self.n % 3 == 0 else t)
        return fixed

    def commit(self, n):
        self.inner.commit(n)


def _run(eng, Request, SamplingParams):
    reqs = []
    for i, p in enumerate(PROMPTS):
        r = Request(
            i, p, SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True)
        )
        r.status = "queued"
        eng._process(r)
        reqs.append(r)
    return reqs


def test_self_draft_is_exact_with_full_acceptance(ctx):
    from server.spec_draft import DraftSpecEngine

    m, Request, SamplingParams, ref = ctx
    eng = DraftSpecEngine(m, draft_model=m, max_k=6)
    reqs = _run(eng, Request, SamplingParams)
    for r, want in zip(reqs, ref):
        assert r.output_tokens == want, r.prompt
    s = eng.stats()
    assert s["draft_accept_rate"] > 0.97  # fp32 ties aside, the draft is the target
    assert s["tokens_per_forward"] > 3


def test_rejections_are_exact(ctx):
    from server.spec_draft import DraftSpecEngine, GreedyDrafter

    m, Request, SamplingParams, ref = ctx
    eng = DraftSpecEngine(m, drafter_factory=lambda: Corrupting(GreedyDrafter(m)))
    reqs = _run(eng, Request, SamplingParams)
    for r, want in zip(reqs, ref):
        assert r.output_tokens == want, r.prompt
    s = eng.stats()
    assert 0.3 < s["draft_accept_rate"] < 0.9


def test_service_path_streams_stops_and_reports(ctx):
    from server.service import InferenceService

    m, Request, SamplingParams, ref = ctx
    svc = InferenceService(m, engine="spec_draft", draft_model=m, max_batch=1)
    try:
        out = svc.generate(PROMPTS[1], max_tokens=N, ignore_eos=True)
        assert out["text"] == m.decode_text(ref[1])
        rid, st = svc.begin_stream(PROMPTS[2], max_tokens=N, ignore_eos=True)
        streamed = "".join(svc.stream_tokens(rid, st))
        assert streamed == m.decode_text(ref[2])
        full = m.decode_text(ref[0])
        stop = full[len(full) // 2 : len(full) // 2 + 4]
        cut = svc.generate(PROMPTS[0], max_tokens=N, ignore_eos=True, stop=[stop])
        assert cut["finish_reason"] == "stop"
        assert cut["text"] == full[: full.index(stop)]
        metrics = svc.prometheus()
        assert "nanoserve_spec_accepted_tokens_total" in metrics
    finally:
        svc.stop()


def test_spec_cont_runs_behind_the_service(ctx):
    """serve.py --engine spec_cont used to die at startup (the engine did not
    accept the service's streaming callbacks)."""
    from server.service import InferenceService

    m, Request, SamplingParams, ref = ctx
    svc = InferenceService(m, engine="spec_cont", max_batch=4, num_blocks=256)
    try:
        out = svc.generate(PROMPTS[1], max_tokens=N, ignore_eos=True)
        assert out["text"] == m.decode_text(ref[1])
        rid, st = svc.begin_stream(PROMPTS[2], max_tokens=N, ignore_eos=True)
        assert "".join(svc.stream_tokens(rid, st)) == m.decode_text(ref[2])
        full = m.decode_text(ref[0])
        stop = full[len(full) // 2 : len(full) // 2 + 4]
        cut = svc.generate(PROMPTS[0], max_tokens=N, ignore_eos=True, stop=[stop])
        assert cut["finish_reason"] == "stop"
        assert cut["text"] == full[: full.index(stop)]
        assert svc.engine.state.alloc.num_free == 256
    finally:
        svc.stop()
