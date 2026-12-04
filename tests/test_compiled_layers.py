"""kernels.graph_step.compiled_layers: the inductor-compiled decoder layers
the compiled graph engine captures over. The capture itself is CUDA-only
(measured on the T4); here the swap and its restore are checked on the tiny
model, and, with RUN_SLOW=1, that the compiled forward gives the eager
forward's greedy tokens (inductor's CPU backend; slow to compile)."""

from __future__ import annotations

import os

import pytest
import torch

from server.kernels.graph_step import compiled_layers
from tests.tiny import tiny_runner


def _mods(runner):
    inner = runner.model.model
    return [*inner.layers, inner.norm]


def test_swap_is_scoped_to_the_block():
    r = tiny_runner()
    with compiled_layers(r.model) as mods:
        assert len(mods) == len(r.model.model.layers) + 1
        assert all("forward" in m.__dict__ for m in _mods(r))
    assert not any("forward" in m.__dict__ for m in _mods(r))


def test_restored_even_when_the_block_raises():
    r = tiny_runner()
    with pytest.raises(RuntimeError):
        with compiled_layers(r.model):
            raise RuntimeError("capture failed")
    assert not any("forward" in m.__dict__ for m in _mods(r))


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
