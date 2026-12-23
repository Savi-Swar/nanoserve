"""bench/lora_delta_bench.py --int8-profile on CPU: the int8 bank it builds
equals quantize_int8 of the fp16 one, its step equals the fp step on the
dequantized bank (the launchers take the torch reference on CPU), the bytes
it reads, the config grid, and the whole run with a stand-in timer."""

from __future__ import annotations

import json
import types

import pytest
import torch

from bench import lora_delta_bench as lp
from server.kernels import lora_delta as ld


def _cfg(**k):
    base = dict(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        num_hidden_layers=3,
    )
    return types.SimpleNamespace(**{**base, **k})


def _float_bank():
    sh = lp.qkv_shapes(_cfg())
    gen = torch.Generator().manual_seed(0)
    bank = lp.QKVBank(sh, S=7, R=4, gen=gen, dev="cpu")
    bank.A, bank.Bw, bank.Bn = bank.A.float(), bank.Bw.float(), bank.Bn.float()
    return bank, gen


def test_the_int8_bank_is_quantize_int8_of_each_projection():
    bank, _ = _float_bank()
    ib = lp.Int8Bank(bank)
    for li in range(bank.sh["layers"]):
        A, B = bank.layer(li)
        qA, qB, sA, sB = ib.layer(li)
        for j in range(4):
            qa, sa = ld.quantize_int8(A[j], -1)
            qb, sb = ld.quantize_int8(B[j], -2)
            assert torch.equal(qA[j], qa) and torch.equal(sA[j], sa)
            assert torch.equal(qB[j], qb) and torch.equal(sB[j], sb)
            assert qA[j].dtype == torch.int8 and sA[j].is_contiguous()
    # q and o share the wide B pack, k and v the narrow one, as LoRABank packs
    assert qB[0].data_ptr() != qB[3].data_ptr()


@pytest.mark.parametrize("rows", ["mixed", "idle"])
def test_the_int8_step_is_the_float_step_on_the_dequantized_bank(rows):
    bank, gen = _float_bank()
    ib = lp.Int8Bank(bank)
    st = lp.QKVStep(bank, 5, rows, gen, dev="cpu")
    st.x, st.xo = st.x.float(), st.xo.float()
    st.y = [[y.float() for y in ys] for ys in st.y]
    deq = lp.QKVBank.__new__(lp.QKVBank)
    deq.sh, deq.scale = bank.sh, bank.scale
    deq.A = ld.dequantize_int8(ib.A, ib.As, -1)
    deq.Bw = ld.dequantize_int8(ib.Bw, ib.Bws, -2)
    deq.Bn = ld.dequantize_int8(ib.Bn, ib.Bns, -2)
    ref = lp.QKVStep.__new__(lp.QKVStep)
    ref.bank, ref.slots, ref.x, ref.xo = deq, st.slots, st.x, st.xo
    ref.y = [[y.clone() for y in ys] for ys in st.y]
    calls = ld.REFERENCE_CALLS
    lp.per_proj_int8(st, ib)
    assert ld.REFERENCE_CALLS == calls + 4 * bank.sh["layers"]
    ref.per_proj()
    for ys, rs in zip(st.y, ref.y):
        for y, r in zip(ys, rs):
            torch.testing.assert_close(y, r, rtol=1e-5, atol=1e-5)
            assert bool(y.abs().sum() > 0) == (rows == "mixed")


def test_step_bytes_halve_the_weights_and_add_the_scales():
    sh = {"K": 1536, "NQ": 1536, "NKV": 256, "NO": 1536, "layers": 28}
    fp = lp.step_bytes(sh, 16, 32, False)
    # Qwen2.5-1.5B, rank 16 on q/k/v/o, 32 rows: the 279 MB of the T4 probe
    assert fp == 32 * 28 * 2 * 16 * (4 * 1536 + 1536 + 256 + 256 + 1536)
    assert round(fp / 1e6) == 279
    i8 = lp.step_bytes(sh, 16, 32, True)
    assert i8 == fp // 2 + 32 * 28 * 8 * 4 * 16
    assert 0.5 < i8 / fp < 0.51


def test_the_grid_varies_the_served_config_with_more_warps():
    cs = lp.int8_configs()
    assert len(cs) == 3 * 2 * 2 * 3
    assert len({tuple(sorted(c.items())) for c in cs}) == len(cs)
    assert {c["num_warps"] for c in cs} == {4, 8, 16}
    assert ld.DEFAULT_CFG in cs  # the served config is one of them
    assert lp.int8_configs(quick=True) == [ld.DEFAULT_CFG]
    assert lp.INT8_ORDER == ("fp16", "fp16_best", "int8", "int8_best") * 1 + (
        "int8_best",
        "int8",
        "fp16_best",
        "fp16",
    )


def test_the_profile_runs_end_to_end_with_a_stand_in_timer(monkeypatch, tmp_path):
    import transformers

    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", staticmethod(lambda m: _cfg())
    )
    n = len(lp.int8_configs())
    ms = {"fp16": 3.0, "fp16_best": 2.5, "int8": 2.0, "int8_best": 1.5}
    seen = []

    def cost(cfg, bank):
        # fp16 tunes fastest at 8 warps, int8 at 16; block_n breaks ties
        w = {"fp16": 8, "int8": 16}[bank]
        return abs(cfg["num_warps"] - w) + cfg["block_k"] / 1e3 + cfg["block_n"] / 1e4

    class Timer:
        """The fp16 tuning calls, then the int8 ones, then each repeat's
        eight timings in INT8_ORDER at the arm's ms."""

        def __call__(self, fn):
            fn()
            k = len(seen)
            if k < 2 * n:
                bank = "fp16" if k < n else "int8"
                seen.append((f"tune_{bank}", fn))
                return cost(fn.__defaults__[0], bank) + n
            arm = lp.INT8_ORDER[(k - 2 * n) % 8]
            seen.append((arm, fn))
            return ms[arm]

    out = tmp_path / "p.json"
    args = ["--device", "cpu", "--batch", "4", "--rank", "4", "--adapters", "6"]
    rc = lp.int8_main([*args, "--repeats", "2", "--out", str(out)], timer=Timer())
    assert rc == 0
    got = json.loads(out.read_text())
    want = {"block_k": 128, "block_n": 128, "n_split": 0}
    assert got["best"] == {
        "fp16": {**want, "num_warps": 8},
        "int8": {**want, "num_warps": 16},
    }
    assert {k: len(v) for k, v in got["tried"].items()} == {"fp16": n, "int8": n}
    assert [c["rows"] for c in got["cells"]] == ["mixed", "idle"]
    mixed = got["cells"][0]
    assert mixed["saved_ms"] == pytest.approx(
        {"fp16_best": 0.5, "int8": 1.0, "int8_best": 1.5}
    )
    assert mixed["over_fp16"]["int8"]["median"] == pytest.approx(2.0 / 3.0)
    assert mixed["int8_best_over_fp16_best"]["median"] == pytest.approx(1.5 / 2.5)
    assert mixed["bytes_per_step"]["int8"] < mixed["bytes_per_step"]["fp16"]
    assert set(mixed["gb_per_s"]) == set(lp.INT8_ARMS)
    assert "bytes_per_step" not in got["cells"][1]
    # the fp16 arms time the float step, the int8 arms the int8 one
    timed = seen[2 * n :]
    assert len(timed) == 2 * 2 * 8
    for arm, fn in timed:
        float_step = getattr(fn, "__name__", "") == "per_proj" or (
            "per_proj" in fn.__code__.co_names
            and "per_proj_int8" not in fn.__code__.co_names
        )
        assert float_step == arm.startswith("fp16"), arm


def test_a_config_that_fails_is_recorded_and_skipped(monkeypatch, tmp_path):
    import transformers

    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", staticmethod(lambda m: _cfg())
    )

    def failing(fn):
        cfg = (getattr(fn, "__defaults__", None) or [None])[0]
        if cfg is None:  # a repeat's timing, after the tuning
            fn()
            return 1.0
        if cfg["num_warps"] == 16:
            raise RuntimeError("out of resources")
        fn()
        return 2.0 - cfg["num_warps"] / 100

    out = tmp_path / "p.json"
    args = ["--device", "cpu", "--batch", "4", "--rank", "4", "--adapters", "6"]
    assert (
        lp.int8_main([*args, "--repeats", "1", "--out", str(out)], timer=failing) == 0
    )
    got = json.loads(out.read_text())
    for k in ("fp16", "int8"):
        bad = [t for t in got["tried"][k] if t["ms"] is None]
        assert len(bad) == 12 and all("out of resources" in t["error"] for t in bad)
        assert got["best"][k]["num_warps"] == 8
