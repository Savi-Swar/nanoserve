"""bench/lora_delta_bench.py --qkv-profile on CPU: the shapes it reads off a config, the
config grid, the paired ratio, and a step's two paths on CPU tensors (where
the launchers take the torch reference): the bit check passes when the
fused path is wired as LoRABank wires it, and fails when it is not."""

from __future__ import annotations

import types

import torch

from bench import lora_delta_bench as lp


def _cfg(**k):
    base = dict(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        num_hidden_layers=3,
    )
    return types.SimpleNamespace(**{**base, **k})


def test_shapes_of_qwen_like_configs():
    assert lp.qkv_shapes(_cfg()) == {
        "K": 64,
        "NQ": 64,
        "NKV": 16,
        "NO": 64,
        "layers": 3,
    }
    # Qwen2.5-1.5B: 1536 hidden, 12 heads, 2 kv heads, 28 layers
    q15 = _cfg(
        hidden_size=1536,
        num_attention_heads=12,
        num_key_value_heads=2,
        num_hidden_layers=28,
    )
    assert lp.qkv_shapes(q15) == {
        "K": 1536,
        "NQ": 1536,
        "NKV": 256,
        "NO": 1536,
        "layers": 28,
    }
    # an explicit head_dim wins over hidden / heads
    assert lp.qkv_shapes(_cfg(head_dim=32))["NQ"] == 128


def test_the_grid_covers_every_combination_once():
    cs = lp.qkv_configs()
    assert len(cs) == 2 * 3 * 2
    assert len({tuple(sorted(c.items())) for c in cs}) == len(cs)
    assert all(c["block_n"] == 256 for c in cs)
    assert lp.qkv_configs(quick=True) == [
        {"block_k": 256, "block_n": 256, "q_split": 0, "num_warps": 4}
    ]


def test_paired_ratio_is_per_repeat():
    r = lp.paired([2.0, 4.0, 1.0], [1.0, 3.0, 1.0])
    assert r["runs"] == [0.5, 0.75, 1.0]
    assert (r["median"], r["min"], r["max"]) == (0.75, 0.5, 1.0)


def _step(rows="mixed", M=5):
    sh = lp.qkv_shapes(_cfg())
    gen = torch.Generator().manual_seed(0)
    bank = lp.QKVBank(sh, S=7, R=4, gen=gen, dev="cpu")
    bank.A, bank.Bw, bank.Bn = bank.A.float(), bank.Bw.float(), bank.Bn.float()
    st = lp.QKVStep(bank, M, rows, gen, dev="cpu")
    st.x, st.xo = st.x.float(), st.xo.float()
    st.y = [[y.float() for y in ys] for ys in st.y]
    return st


def test_a_step_runs_four_deltas_per_layer_on_one_path_and_two_on_the_other():
    from server.kernels import lora_delta as ld

    st = _step()
    n = st.bank.sh["layers"]
    k = ld.KERNEL_CALLS + ld.REFERENCE_CALLS
    st.per_proj()
    assert ld.KERNEL_CALLS + ld.REFERENCE_CALLS == k + 4 * n
    q = ld.QKV_CALLS + ld.QKV_REFERENCE_CALLS
    st.fused()
    assert ld.QKV_CALLS + ld.QKV_REFERENCE_CALLS == q + n
    assert st.slots.tolist() == [1, 2, 3, 4, 5]
    assert _step("idle").slots.tolist() == [0] * 5


def test_the_bit_check_passes_wired_and_fails_miswired(monkeypatch):
    st = _step()
    assert lp.qkv_bitwise(st, None)
    orig = lp.QKVBank.layer

    def swapped(self, li):  # k's and v's B the other way round on the fused path
        A, B = orig(self, li)
        return A, [B[0], B[2], B[1], B[3]]

    real_fused = lp.QKVStep.fused

    def fused(self, qcfg=None, cfg=None):
        monkeypatch.setattr(lp.QKVBank, "layer", swapped)
        try:
            real_fused(self, qcfg, cfg)
        finally:
            monkeypatch.setattr(lp.QKVBank, "layer", orig)

    monkeypatch.setattr(lp.QKVStep, "fused", fused)
    assert not lp.qkv_bitwise(st, None)
