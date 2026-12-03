"""Weight-only int8/int4 quantization, with no downloaded weights: the fused
layers against a dequantized reference, and a tiny randomly initialised
Qwen2 model end to end (layers replaced, bytes shrink, logits stay close)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from server.weight_quant import (
    Int4Linear,
    Int8Linear,
    int4_dequantize,
    int4_quantize,
    int8_dequantize,
    int8_quantize,
    model_bytes,
    quantize_model,
)


def _linear(n, k, bias=True, seed=0):
    torch.manual_seed(seed)
    lin = nn.Linear(k, n, bias=bias)
    return lin


@pytest.mark.parametrize("bias", [True, False])
def test_int8_layer_matches_its_dequantized_weight(bias):
    lin = _linear(96, 256, bias)
    q, s = int8_quantize(lin.weight)
    ref_w = int8_dequantize(q, s)
    layer = Int8Linear(lin, torch.float32)
    x = torch.randn(2, 5, 256)
    want = x @ ref_w.T + (lin.bias.detach() if bias else 0)
    got = layer(x)
    assert got.shape == (2, 5, 96)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    # and the quantization error itself is small relative to the weights
    assert (ref_w - lin.weight).abs().max() <= s.max() / 2 + 1e-7


@pytest.mark.parametrize("group", [32, 64, 128])
def test_int4_layer_matches_its_dequantized_weight(group):
    lin = _linear(64, 256, True, seed=1)
    q, s, z = int4_quantize(lin.weight, group)
    assert int(q.min()) >= 0 and int(q.max()) <= 15
    ref_w = int4_dequantize(q, s, z, group)
    layer = Int4Linear(lin, torch.float32, group)
    x = torch.randn(7, 256)
    want = x @ ref_w.T + lin.bias.detach()
    torch.testing.assert_close(layer(x), want, rtol=1e-4, atol=1e-4)


def test_int4_rejects_indivisible_width():
    with pytest.raises(ValueError):
        Int4Linear(_linear(8, 100), torch.float32, 64)


def _tiny_qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    return Qwen2ForCausalLM(cfg).eval()


@pytest.mark.parametrize("mode,min_cos", [("int8", 0.999), ("int4", 0.98)])
def test_quantize_tiny_qwen_end_to_end(mode, min_cos):
    model = _tiny_qwen()
    ids = torch.randint(0, 512, (2, 12))
    with torch.no_grad():
        ref = model(input_ids=ids).logits
    before = model_bytes(model)
    rep = quantize_model(model, mode, group_size=64)
    assert rep["layers"] == 2 * 7 and not rep["skipped"]  # q k v o gate up down
    assert rep["linear_bytes_after"] < rep["linear_bytes_before"] / (
        3 if mode == "int8" else 6
    )
    assert model_bytes(model) < before
    lin_left = [
        n for n, m in model.model.layers.named_modules() if isinstance(m, nn.Linear)
    ]
    assert lin_left == []
    assert model.lm_head.weight is model.model.embed_tokens.weight  # tie kept
    with torch.no_grad():
        got = model(input_ids=ids).logits
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0)
    assert cos > min_cos, float(cos)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        quantize_model(_tiny_qwen(), "int3")


def test_int4_clip_search_never_increases_error():
    torch.manual_seed(3)
    w = torch.randn(32, 256)
    w[0, 5] = 40.0  # an outlier stretches its group's grid
    for g in (32, 128):
        q0, s0, z0 = int4_quantize(w, g, clip_search=False)
        q1, s1, z1 = int4_quantize(w, g, clip_search=True)
        e0 = ((int4_dequantize(q0, s0, z0, g) - w) ** 2).view(32, -1, g).sum(-1)
        e1 = ((int4_dequantize(q1, s1, z1, g) - w) ** 2).view(32, -1, g).sum(-1)
        assert (e1 <= e0 + 1e-6).all()
        assert e1.sum() < e0.sum()
