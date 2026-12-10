"""NANOSERVE_PACKED_ATTN=per_prompt (server/packed_attention.py): a packed
prefill keeps its GEMMs packed and runs attention per prompt. Each query sees
exactly the keys the block-diagonal mask lets it see, the tokens match the
padded batch on every path the packed one takes, and the forward leaves the
model's attention implementation as it found it."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

import server.packed_attention as pa
from server.paged_exec import PagedBatchState, packed_mask
from tests.test_packed_prefill import PRE_A, PRE_B, _run
from tests.tiny import tiny_runner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def m():
    return tiny_runner()


@pytest.mark.parametrize(
    "segs,past,past_of",
    [
        ([2, 3], [4, 1], [1, 0]),
        ([3], [], []),
        ([1, 4, 2], [], []),
        ([5, 1, 3, 2], [6, 2], [0, 1, 0, -1]),
        ([16] * 4, [352], [0, 0, 0, 0]),
    ],
)
def test_each_query_sees_what_the_packed_mask_allows(segs, past, past_of):
    """For every real query, the packed key columns its padded row allows
    are the columns packed_mask allows, each once."""
    plan = pa.build_plan(segs, past, past_of, torch.float32, "cpu")
    full = packed_mask(segs, past, past_of or [-1] * len(segs), torch.float32, "cpu")
    want = full[0, 0] == 0  # [T, P + T]
    assert plan.B == len(segs) and plan.S == max(segs)
    for t in range(sum(segs)):
        r, c = int(plan.q_row[t]), int(plan.q_col[t])
        allowed = plan.mask[r, 0, c] == 0
        cols = plan.kv_idx[r][allowed].tolist()
        assert sorted(cols) == torch.nonzero(want[t]).flatten().tolist()


def test_the_queries_scatter_and_gather_back_in_order():
    plan = pa.build_plan([2, 3, 1], [], [], torch.float32, "cpu")
    assert plan.q_row.tolist() == [0, 0, 1, 1, 1, 2]
    assert plan.q_col.tolist() == [0, 1, 0, 1, 2, 0]


def test_attention_matches_the_masked_row():
    """The per-prompt output equals SDPA over the packed row under its mask,
    with GQA (8 heads on 2 key/value heads)."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    g = torch.Generator().manual_seed(0)
    segs, past, past_of = [3, 5, 2], [4, 6], [1, 0, 1]
    T, P, H, KV, D = sum(segs), sum(past), 8, 2, 16
    q = torch.randn(1, H, T, D, generator=g)
    k = torch.randn(1, KV, P + T, D, generator=g)
    v = torch.randn(1, KV, P + T, D, generator=g)
    mod = torch.nn.Module()
    mod.num_key_value_groups = H // KV
    mod.is_causal = True
    want, _ = sdpa_attention_forward(
        mod, q, k, v, packed_mask(segs, past, past_of, torch.float32, "cpu"),
        is_causal=False,
    )  # fmt: skip
    plan = pa.build_plan(segs, past, past_of, torch.float32, "cpu")
    shapes = []
    real = torch.nn.functional.scaled_dot_product_attention

    def sdpa(q, k, v, **kw):
        shapes.append((tuple(q.shape), tuple(k.shape), tuple(kw["attn_mask"].shape)))
        return real(q, k, v, **kw)

    pa._PLAN = plan
    try:
        torch.nn.functional.scaled_dot_product_attention = sdpa
        got, _ = pa.per_prompt_attention_forward(mod, q, k, v, None)
    finally:
        torch.nn.functional.scaled_dot_product_attention = real
        pa._PLAN = None
    assert got.shape == want.shape == (1, T, H, D)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
    # one call, on the key/value heads: no copy of the keys per query head
    S, K, g = max(segs), max(past) + max(segs), H // KV
    assert shapes == [((3, KV, g * S, D), (3, KV, K, D), (3, 1, g * S, K))]


@pytest.mark.parametrize("fused", [False, True])
def test_misses_match_the_padded_batch(m, fused):
    prompts = ["hi", "a longer prompt here", "mid length one", "x" * 40]
    a, _ = _run(m, False, [prompts], prefix_cache=False, fused=fused)
    b, _ = _run(m, True, [prompts], prefix_cache=False, fused=fused, attn="per_prompt")
    assert a == b


@pytest.mark.parametrize("fused", [False, True])
def test_shared_prefix_hits_match(m, fused):
    warm = [PRE_A + " warm"]
    hits = [PRE_A + s for s in (" one", " second q", " 3", " a fourth, longer suffix")]
    a, _ = _run(m, False, [warm, hits], fused=fused)
    b, _ = _run(m, True, [warm, hits], fused=fused, attn="per_prompt")
    assert a == b


@pytest.mark.parametrize("fused", [False, True])
def test_hits_on_two_prefixes_match(m, fused):
    warm = [PRE_A + " w", PRE_B + " w"]
    hits = [PRE_A + " x1", PRE_B + " y22", PRE_A + " z333", PRE_B + " q"]
    a, _ = _run(m, False, [warm, hits], fused=fused)
    b, _ = _run(m, True, [warm, hits], fused=fused, attn="per_prompt")
    assert a == b


def test_it_runs_once_per_layer_per_packed_forward_and_restores(m, monkeypatch):
    calls = []
    real = pa.per_prompt_attention_forward

    def spy(*a, **k):
        calls.append(pa._PLAN is not None)
        return real(*a, **k)

    monkeypatch.setattr(pa, "per_prompt_attention_forward", spy)
    prev = m.model.config._attn_implementation
    warm = [PRE_A + " warm"]
    hits = [PRE_A + s for s in (" one", " two two")]
    _run(m, True, [warm, hits], attn="per_prompt")
    n_layers = m.model.config.num_hidden_layers
    # one packed forward for the hits; the single warm miss and every decode
    # step go through the implementation that was there before
    assert calls == [True] * n_layers
    assert m.model.config._attn_implementation == prev and pa._PLAN is None


def test_the_mask_mode_never_builds_a_plan(m, monkeypatch):
    monkeypatch.setattr(pa, "build_plan", lambda *a, **k: 1 / 0)
    import server.paged_exec as pe

    monkeypatch.setattr(pe, "build_plan", lambda *a, **k: 1 / 0)
    a, _ = _run(m, True, [["one", "two prompts"]], prefix_cache=False)
    assert len(a[0]) == 2


def test_a_failed_forward_restores_the_implementation(m):
    prev = m.model.config._attn_implementation
    plan = pa.build_plan([1], [], [], torch.float32, "cpu")
    with pytest.raises(RuntimeError):
        with pa.per_prompt(m.model, plan):
            assert m.model.config._attn_implementation == pa.ATTN_NAME
            raise RuntimeError
    assert m.model.config._attn_implementation == prev and pa._PLAN is None


def test_the_state_reads_the_mode(monkeypatch, m):
    monkeypatch.setenv("NANOSERVE_PACKED_ATTN", "per_prompt")
    assert PagedBatchState(m, num_blocks=8, block_size=16).packed_attn == "per_prompt"


@pytest.mark.parametrize(
    "value,expect", [(None, "mask"), ("mask", "mask"), ("per_prompt", "per_prompt")]
)
def test_mode_is_mask_unless_asked_for(value, expect):
    env = {k: v for k, v in os.environ.items() if k != "NANOSERVE_PACKED_ATTN"}
    if value is not None:
        env["NANOSERVE_PACKED_ATTN"] = value
    out = subprocess.run(
        [sys.executable, "-c", "import server.packed_attention as p; print(p.packed_attn_mode())"],
        cwd=ROOT, env=env, capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert out.stdout.strip() == expect


def test_an_unknown_mode_is_refused(monkeypatch):
    monkeypatch.setenv("NANOSERVE_PACKED_ATTN", "perprompt")
    with pytest.raises(ValueError):
        pa.packed_attn_mode()
