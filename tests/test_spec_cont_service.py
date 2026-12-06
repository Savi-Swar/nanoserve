"""spec_cont behind the service on the tiny model: the prompt-lookup knobs
(serve.py --draft-lookup / --draft-k) reach the engine, the speculation
counters reach GET /metrics, and the output is still naive greedy."""

from __future__ import annotations

import pytest

from server.model import sample
from server.request import SamplingParams
from tests.tiny import tiny_runner

N = 24
# repetitive on purpose so the n-gram lookup finds matches
PROMPT = "a b c d a b c d a b c d a b c"


@pytest.fixture(scope="module")
def m():
    return tiny_runner()


def _greedy(m, prompt, n=N):
    sp = SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True)
    logits, kv, cur = m.prefill(m.encode(prompt))
    toks = [sample(logits, sp)]
    while len(toks) < n:
        logits, kv, cur = m.decode(toks[-1], kv, cur)
        toks.append(sample(logits, sp))
    return toks


def test_lookup_knobs_reach_the_engine(m):
    from server.service import InferenceService

    s = InferenceService(
        m, engine="spec_cont", max_batch=2, num_blocks=64, draft_lookup=2, draft_k=4
    )
    try:
        assert s.engine.state.ngram == 2
        assert s.engine.state.draft_len == 4
        # an explicit n-gram length keeps the old recent-N lookup
        assert s.engine.state.lookup == "recent2"
    finally:
        s.stop()


@pytest.mark.parametrize(
    ("kw", "want"),
    [({}, "earliest2-6"), ({"spec_lookup": "longest2-4"}, "longest2-4")],
)
def test_served_lookup_default_is_earliest2_6(m, kw, want):
    """The service serves the replay's best policy unless told otherwise."""
    from server.service import DEFAULT_SPEC_LOOKUP, InferenceService

    assert DEFAULT_SPEC_LOOKUP == "earliest2-6"
    s = InferenceService(m, engine="spec_cont", max_batch=2, num_blocks=64, **kw)
    try:
        assert s.engine.state.lookup == want
    finally:
        s.stop()


def test_defaults_unchanged_without_knobs(m):
    from server.service import InferenceService

    s = InferenceService(m, engine="spec_cont", max_batch=2, num_blocks=64)
    try:
        assert (s.engine.state.ngram, s.engine.state.draft_len) == (3, 8)
    finally:
        s.stop()


def test_counters_in_metrics_and_output_exact(m):
    from server.service import InferenceService

    s = InferenceService(
        m, engine="spec_cont", max_batch=2, num_blocks=64, draft_lookup=2, draft_k=4
    )
    try:
        out = s.generate(PROMPT, max_tokens=N, ignore_eos=True)
        assert out["text"] == m.decode_text(_greedy(m, PROMPT))
        st = s.engine.stats()
        assert st["forwards"] > 0
        assert st["committed"] >= st["forwards"]
        assert 0 <= st["accepted"] <= st["proposed"]
        text = s.prometheus()
        for k in (
            "nanoserve_spec_forwards_total",
            "nanoserve_spec_draft_tokens_total",
            "nanoserve_spec_accepted_tokens_total",
            "nanoserve_spec_committed_tokens_total",
        ):
            assert f"\n{k} " in text, k
        from bench.compare import parse_spec_counters

        ctr = parse_spec_counters(text)
        assert ctr["nanoserve_spec_draft_tokens_total"] == st["proposed"]
        assert ctr["nanoserve_spec_accepted_tokens_total"] == st["accepted"]
    finally:
        s.stop()
