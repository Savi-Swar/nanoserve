"""The admit path's time-to-first-token fixes (results/ttft_prediction_t4.md),
on the tiny random Qwen2 on the CPU: the prompt is tokenized once per admit,
the prefill asks for the last position's logits only, the first tokens and
the KV are unchanged, and bench/ttft_split.py runs end to end."""

from __future__ import annotations

import pytest
import torch

from server.paged_exec import PagedBatchState
from server.request import Request, SamplingParams
from tests.tiny import tiny_runner


@pytest.fixture(scope="module")
def m():
    return tiny_runner()


def _req(i, text, n=8):
    return Request(i, text, SamplingParams(max_tokens=n, temperature=0.0))


class _Count:
    def __init__(self, fn):
        self.fn, self.calls = fn, 0

    def __call__(self, *a, **k):
        self.calls += 1
        return self.fn(*a, **k)


def test_input_ids_encodes_once_per_tokenizer(m):
    r = _req(0, "hello there, general")
    enc = _Count(m.encode)
    m.encode = enc
    try:
        a = r.input_ids(m)
        b = r.input_ids(m)
    finally:
        del m.encode
    assert a == b == m.encode("hello there, general")
    assert enc.calls == 1

    class Other:
        tokenizer = object()

        def encode(self, text):
            return [1, 2, 3]

    assert r.input_ids(Other()) == [1, 2, 3]  # another tokenizer re-encodes


def test_pretokenized_requests_keep_their_ids(m):
    r = Request(0, "ignored", SamplingParams(), prompt_ids=[5, 6, 7])
    assert r.input_ids(m) == [5, 6, 7]


@pytest.mark.parametrize("spec", [False, True])
def test_an_admit_tokenizes_the_prompt_once(m, spec):
    if spec:
        from server.spec_graph import SpecGraphState

        st = SpecGraphState(m, num_blocks=64, block_size=16, max_batch=2)
    else:
        st = PagedBatchState(m, num_blocks=64, block_size=16)
    enc = _Count(m.encode)
    m.encode = enc
    try:
        r = _req(0, "the quick brown fox jumps over the lazy dog")
        assert st.can_admit(r)
        st.add([r])
    finally:
        del m.encode
    assert enc.calls == 1


def test_prefill_asks_for_the_last_positions_logits_only(m):
    seen = []
    model = m.model

    def spy(*a, **k):
        seen.append(k.get("logits_to_keep"))
        return model(*a, **k)

    st = PagedBatchState(m, num_blocks=64, block_size=16)
    m.model = spy
    try:
        st.add([_req(0, "abc"), _req(1, "a longer prompt")])
    finally:
        m.model = model
    assert seen == [1]


def test_first_tokens_and_kv_match_a_full_logits_prefill(m):
    """The first sampled tokens and the pool's KV are those of the same
    prefill computing logits for every position."""
    texts = ["abc", "a longer prompt here", "x" * 40]

    def admit(keep_all: bool):
        model = m.model

        def call(*a, **k):
            if keep_all:
                k["logits_to_keep"] = 0
            return model(*a, **k)

        st = PagedBatchState(m, num_blocks=64, block_size=16)
        m.model = call
        try:
            st.add([_req(i, t) for i, t in enumerate(texts)])
        finally:
            m.model = model
        kv = [
            st.store._flat(st.store.key[0])[: 64 * 16].clone(),
            st.store._flat(st.store.val[0])[: 64 * 16].clone(),
        ]
        return list(st.last_tok), kv

    tok_last, kv_last = admit(False)
    tok_all, kv_all = admit(True)
    assert tok_last == tok_all
    for a, b in zip(kv_last, kv_all):
        torch.testing.assert_close(a, b)


def test_ttft_split_runs_and_reports_each_part(m):
    from bench import ttft_split as ts

    res = ts.measure(
        m, ["abcdef ghij", [3, 4, 5, 6, 7, 8, 9, 10]], reps=1, max_tokens=8, max_batch=2
    )
    text, ids = res["cells"]
    assert text["as_text"] and not ids["as_text"]
    assert text["split"]["encode_calls"] == 1  # tokenized once per admit
    assert ids["split"]["encode_calls"] == 0
    for c in res["cells"]:
        assert c["split"]["forward_calls"] == 1
        assert c["admit_ms"] > 0
        assert set(c["forward"]) == {"keep_all", "keep_last"}
    assert res["fit_admit"]["points"] == 2
