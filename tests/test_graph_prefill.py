"""The captured prefill (server/kernels/graph_prefill.py) and the batched pool
write, on the tiny CPU model. The graphs themselves need CUDA; here the
same forward runs eagerly from the same static buffers (capture=False), so
the padding to a length bucket, the masks, the rotary tables and the
one-scatter-per-layer pool write are checked against naive greedy."""

from __future__ import annotations

import pytest
import torch

from server.model import sample
from server.request import Request, SamplingParams
from tests.tiny import tiny_runner

PROMPTS = ["hello world", "abc", "The quick brown fox jumps", "x", "a" * 40]
N = 16


def _sp(n=N):
    return SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True)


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


def _gp(m, **kw):
    from server.kernels.graph_prefill import GraphedPrefill

    kw.setdefault("lengths", (8, 16, 32, 64))
    return GraphedPrefill(
        m.model, [1, 2, 4, 8], pad_id=m.tokenizer.pad_token_id, capture=False, **kw
    )


def test_buckets_cap_the_token_count_and_pick_the_smallest_fit(m):
    gp = _gp(m, max_tokens=64)
    assert all(Bp * Lb <= 64 for Bp, Lb in gp.buckets)
    assert gp.bucket_for(3, 10) == (4, 16)
    assert gp.bucket_for(1, 64) == (1, 64)
    assert gp.bucket_for(2, 64) is None  # 128 tokens: eager
    assert gp.bucket_for(9, 1) is None  # no batch bucket


def test_bucketed_prefill_matches_the_eager_prefill(m):
    """Padding to the length bucket changes only how much is masked: the
    last-position logits and every real position's K/V equal a solo eager
    prefill of each prompt."""
    gp = _gp(m)
    enc = [m.encode(p) for p in PROMPTS[:4]]
    (Bp, Lb), logits, keys, values = gp.run(enc)
    assert (Bp, Lb) == (4, 32)
    for j, ids in enumerate(enc):
        solo_logits, kv, _ = m.prefill(ids)
        torch.testing.assert_close(
            logits[j], solo_logits.reshape(-1), atol=1e-4, rtol=1e-4
        )
        n = len(ids)
        for li in range(len(keys)):
            k_solo = kv.layers[li].keys[0]  # [n_kv, n, D]
            torch.testing.assert_close(
                keys[li][j, :, Lb - n :, :], k_solo, atol=1e-4, rtol=1e-4
            )


def test_write_batch_equals_one_write_range_per_row(m):
    from server.paged_exec import PagedKVStore

    a = PagedKVStore(m, num_blocks=32, block_size=4)
    b = PagedKVStore(m, num_blocks=32, block_size=4)
    g = torch.Generator().manual_seed(0)
    W, n_kv, D = 9, a.n_kv, a.head_dim
    lens = [9, 3, 6]
    tables = [[5, 1, 7], [2], [30, 11]]
    ks = [torch.randn(3, n_kv, W, D, generator=g) for _ in range(a.n_layers)]
    vs = [torch.randn(3, n_kv, W, D, generator=g) for _ in range(a.n_layers)]
    a.write_batch(tables, lens, ks, vs)
    for j, (t, n) in enumerate(zip(tables, lens)):
        b.write_range(
            t,
            0,
            [k[j, :, W - n :, :] for k in ks],
            [v[j, :, W - n :, :] for v in vs],
            n,
        )
    for li in range(a.n_layers):
        assert torch.equal(a.key[li], b.key[li])
        assert torch.equal(a.val[li], b.val[li])


@pytest.mark.parametrize("prefix_cache", [False, True])
def test_paged_state_with_the_bucketed_prefill_matches_naive(m, ref, prefix_cache):
    """The state admits through the bucketed prefill (forced on, eager) and
    every request decodes exactly its naive greedy output; a batch with no
    bucket falls back to the eager path and stays exact too."""
    from server.paged_exec import PagedBatchState

    st = PagedBatchState(m, num_blocks=256, block_size=4, prefix_cache=prefix_cache)
    st._graph_prefill = _gp(m)
    reqs = [Request(i, p, _sp()) for i, p in enumerate(PROMPTS[:4])]
    st.add(reqs)
    assert st._graph_prefill.replays == 1
    big = Request(9, PROMPTS[4] * 2, _sp())  # 80 tokens: no length bucket
    st.add([big])
    assert st._graph_prefill.replays == 1
    while st.any_active:
        st.step()
    assert [r.output_tokens for r in reqs] == ref[:4]
    logits, kv, cur = m.prefill(m.encode(PROMPTS[4] * 2))
    want = [sample(logits, _sp())]
    while len(want) < N:
        logits, kv, cur = m.decode(want[-1], kv, cur)
        want.append(sample(logits, _sp()))
    assert big.output_tokens == want
    st.evict(list(range(st.size)))
    assert st.alloc.num_free == 256


def test_info_reports_no_graph_prefill_off_cuda(m):
    from server.service import InferenceService

    s = InferenceService(m, engine="paged_fused_graph", max_batch=2, num_blocks=64)
    try:
        assert s.info()["graph_prefill"] is None
    finally:
        s.stop()


def test_gprefill_check_helpers_admit_and_decode(m, ref):
    """bench/gprefill_check.py's admission timer leaves the state empty and
    its decode returns each row's greedy tokens (the GPU check itself needs
    CUDA)."""
    from bench.gprefill_check import _admit_ms, _decode, first_diff
    from server.paged_exec import PagedBatchState

    st = PagedBatchState(m, num_blocks=256, block_size=4)
    ids = [m.encode(p) for p in PROMPTS[:3]]
    ms = _admit_ms(st, ids, m.sync, repeats=2)
    assert len(ms) == 2 and st.size == 0 and st.alloc.num_free == 256
    assert _decode(st, ids, N) == ref[:3]
    assert st.alloc.num_free == 256
    assert first_diff([1, 2, 3], [1, 2, 3]) is None
    assert first_diff([1, 2, 3], [1, 5, 3]) == 1
    assert first_diff([1, 2], [1, 2, 3]) == 2


def test_gprefill_check_prefix_cell_runs_and_matches(m):
    """bench/gprefill_check.py's prefix cell: after one seed request every
    row of the batch hits the preamble, and the batch decodes the same
    tokens as the state with no cache (on the CPU the graphs are off, so
    this checks the cell and the batched hits, not the capture)."""
    import argparse

    from bench.gprefill_check import _prefix_cell
    from bench.spec_check import logit_margin
    from server.kernels.paged_attention_triton import (
        restore_attention,
        use_triton_attention,
    )

    args = argparse.Namespace(max_tokens=6, repeats=1)
    prev = use_triton_attention(m.model)  # as gprefill_check.main does
    try:
        cell = _prefix_cell(m, 3, args, logit_margin)
    finally:
        restore_attention(m.model, prev)
    assert cell["rows_equal"] == 3 and cell["first_diffs"] == []
    assert min(cell["cached_tokens"]) >= 128
    assert len(cell["served_admit_ms"]) == 1
