"""kernels.graph_step.compiled_layers: the inductor-compiled decoder layers
the compiled graph engine captures over. The capture itself is CUDA-only
(measured on the T4); here the swap and its restore are checked on the tiny
model, and, with RUN_SLOW=1, that the compiled forward gives the eager
forward's greedy tokens (inductor's CPU backend; slow to compile).

The recompile counts run the capture's forward on CPU with dynamo's eager
backend (same guards and recompiles, no inductor) and the CUDA graph record
replaced by the forwards it wraps."""

from __future__ import annotations

import logging
import os

import pytest
import torch

from server.kernels.graph_step import compiled_layers
from tests.tiny import tiny_runner


def _mods(runner):
    inner = runner.model.model
    return [*inner.layers, inner.norm]


def _attn(runner):
    return [layer.self_attn for layer in runner.model.model.layers]


def test_swap_is_scoped_to_the_block():
    r = tiny_runner()
    with compiled_layers(r.model) as mods:
        assert len(mods) == len(r.model.model.layers) + 1
        assert all("forward" in m.__dict__ for m in _mods(r))
        assert all(isinstance(a.layer_idx, torch.Tensor) for a in _attn(r))
        assert [int(a.layer_idx) for a in _attn(r)] == [0, 1]
    assert not any("forward" in m.__dict__ for m in _mods(r))
    assert [a.layer_idx for a in _attn(r)] == [0, 1]
    assert all(type(a.layer_idx) is int for a in _attn(r))


def test_restored_even_when_the_block_raises():
    r = tiny_runner()
    with pytest.raises(RuntimeError):
        with compiled_layers(r.model):
            raise RuntimeError("capture failed")
    assert not any("forward" in m.__dict__ for m in _mods(r))
    assert all(type(a.layer_idx) is int for a in _attn(r))


@pytest.mark.skipif(
    os.environ.get("RUN_SLOW") != "1", reason="RUN_SLOW=1 (inductor compile)"
)
@torch.no_grad()
def test_compiled_forward_matches_eager():
    r = tiny_runner()
    ids = torch.tensor([list(b"compiled layers keep greedy tokens")])
    want = r.model(input_ids=ids).logits
    with compiled_layers(r.model):
        got = r.model(input_ids=ids).logits
    assert torch.equal(got.argmax(-1), want.argmax(-1))
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)


def _capture_on_cpu(
    monkeypatch, layers, buckets, tensor_index, compile_layers=True, fused=False
):
    """Build a GraphedDecode over the tiny model with the unfused paged
    attention (spec_graph's configuration; fused=True: the fused block's CPU
    fallback, the compiled plain engine's), its CUDA graph record replaced by
    the forwards it wraps. Returns (dynamo's count of compiled graphs, the
    state, the store)."""
    import torch._dynamo
    from torch._dynamo.utils import counters

    from server.kernels import fused_rope_attention as fra
    from server.kernels import graph_step
    from server.kernels import paged_attention_triton as pat
    from server.paged_exec import PagedKVStore

    @torch.no_grad()
    def capture(self, Bp, alt=False):
        for _ in range(3):  # two warm-ups and the recorded forward
            self.out[Bp] = self._forward(Bp)

    monkeypatch.setattr(graph_step.GraphedDecode, "_capture", capture)
    monkeypatch.setattr(graph_step, "COMPILE_BACKEND", "eager")
    monkeypatch.setattr(graph_step, "TENSOR_LAYER_INDEX", tensor_index)
    monkeypatch.setattr(fra, "FUSED_ATTN", fused)
    r = tiny_runner(layers=layers)
    prev = pat.use_triton_attention(r.model)
    try:
        store = PagedKVStore(r, num_blocks=64, block_size=4)
        torch._dynamo.reset()
        counters.clear()
        g = graph_step.GraphedDecode(
            r.model, store, 4, buckets, 8, 0, compile_layers=compile_layers
        )
        return counters["stats"]["unique_graphs"], g, store
    finally:
        pat.restore_attention(r.model, prev)
        torch._dynamo.reset()


def test_compiled_graphs_do_not_grow_with_depth(monkeypatch):
    """Before: the int layer_idx was a guarded constant, so every layer took
    its own cache entry per bucket (3 more graphs per layer at 3 buckets).
    After: the count is the same at 4 and 8 layers."""
    buckets = [1, 2, 4]
    before = {
        n: _capture_on_cpu(monkeypatch, n, buckets, tensor_index=False)[0]
        for n in (4, 8)
    }
    after = {
        n: _capture_on_cpu(monkeypatch, n, buckets, tensor_index=True)[0]
        for n in (4, 8)
    }
    assert before == {4: 33, 8: 45}
    assert before[8] - before[4] == 4 * len(buckets)
    assert after == {4: 24, 8: 24}


def test_spec_graph_sized_capture_stays_under_the_recompile_limit(monkeypatch, caplog):
    """28 layers (Qwen2.5-1.5B's depth) and spec_graph's 9 buckets at
    max_batch 16, draft 8: before, the layer code object hit dynamo's
    recompile limit (64) and the rest of the layers ran eager inside the
    capture; after, every bucket compiles the same 8 graphs as at 3
    buckets (24 / 3)."""
    from server.engine import graph_buckets_for

    buckets = graph_buckets_for(16 * 9)
    assert len(buckets) == 9
    with caplog.at_level(logging.WARNING, logger="torch._dynamo"):
        before = _capture_on_cpu(monkeypatch, 28, buckets, tensor_index=False)[0]
    assert "hit config.recompile_limit (64)" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="torch._dynamo"):
        after = _capture_on_cpu(monkeypatch, 28, buckets, tensor_index=True)[0]
    assert "recompile_limit" not in caplog.text
    assert after == 8 * len(buckets) == 72
    # 28 layers' worth would be 8 + 27 * 3 graphs per bucket; the limit cut
    # the layer code object off at 64 entries
    assert before == 103


@pytest.mark.parametrize("fused", [False, True])
@torch.no_grad()
def test_tensor_index_writes_each_layer_its_own_pool(monkeypatch, fused):
    """The compiled capture's logits and every layer's KV pool equal the
    uncompiled capture's: the 0-d index routes each layer to its own pool,
    through the cache's update (unfused) and fused_args (fused)."""
    _, plain, ps = _capture_on_cpu(
        monkeypatch, 4, [1, 2], tensor_index=True, compile_layers=False, fused=fused
    )
    _, comp, cs = _capture_on_cpu(
        monkeypatch, 4, [1, 2], tensor_index=True, fused=fused
    )
    for Bp in (1, 2):
        assert torch.equal(plain.out[Bp], comp.out[Bp])
    for li in range(4):
        assert torch.equal(ps.key[li], cs.key[li])
        assert torch.equal(ps.val[li], cs.val[li])
    assert not torch.equal(cs.key[0], cs.key[1])


def test_the_fused_path_compiles_the_same_graphs(monkeypatch):
    """The fused block reads layer_idx outside dynamo already, so the fused
    path (the compiled sessions and the served default) compiled one graph
    set for all layers before, and compiles the same count now."""
    counts = {
        ti: _capture_on_cpu(monkeypatch, 4, [1, 2, 4], tensor_index=ti, fused=True)[0]
        for ti in (False, True)
    }
    assert counts[False] == counts[True] > 0
    eight = _capture_on_cpu(monkeypatch, 8, [1, 2, 4], tensor_index=True, fused=True)
    assert eight[0] == counts[True]
