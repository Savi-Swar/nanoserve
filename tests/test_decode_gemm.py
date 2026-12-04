"""server/decode_gemm.py on the tiny CPU model: merged q/k/v and gate/up
decode token-for-token like the unmerged model on every paged path, undo
restores the model, LoRA and the merge never run together, and the
skinny-GEMM dispatch leaves CPU calls on F.linear. The Triton kernel itself
is checked on CUDA (tests/test_skinny_gemm.py)."""

from __future__ import annotations

import os

import pytest
import torch
from torch import nn

from server import decode_gemm
from server.kernels import skinny_gemm
from server.request import Request, SamplingParams
from tests.tiny import tiny_runner

PROMPTS = ["hello world", "abc", "The quick brown fox jumps", "x"]
N = 24


def _reqs(n=N):
    return [
        Request(i, p, SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True))
        for i, p in enumerate(PROMPTS)
    ]


def _paged(runner, fused: bool) -> list[list[int]]:
    from server.kernels import paged_attention_triton as pat
    from server.paged_exec import PagedBatchState

    prev = pat.use_triton_attention(runner.model) if fused else None
    try:
        st = PagedBatchState(runner, num_blocks=64, block_size=4, fused=fused)
        reqs = _reqs()
        st.add(reqs[:2])
        for _ in range(3):
            st.step()
        st.add(reqs[2:])  # admission mid-decode
        while st.size:
            done = sorted(st.step())
            if done:
                st.evict(done)
        return [r.output_tokens for r in reqs]
    finally:
        if fused:
            pat.restore_attention(runner.model, prev)


@pytest.fixture(scope="module")
def m():
    return tiny_runner()


@pytest.mark.parametrize("fused", [False, True])
def test_merged_is_token_exact(m, fused):
    ref = _paged(m, fused)
    h = decode_gemm.apply(m, merge=True, gemv=None)
    try:
        assert h.merged == 2 * len(m.model.model.layers)
        attn = m.model.model.layers[0].self_attn
        assert isinstance(attn.qkv_proj, decode_gemm.MergedLinear)
        assert not hasattr(attn, "q_proj")
        got = _paged(m, fused)
    finally:
        h.undo()
    assert got == ref
    assert len({t for o in ref for t in o}) > 20  # outputs actually vary


@torch.no_grad()
def test_merged_logits_match_and_undo_restores(m):
    ids = torch.tensor([list(b"merged projections, same logits")])
    want = m.model(input_ids=ids).logits
    params = sum(p.numel() for p in m.model.parameters())
    h = decode_gemm.apply(m, merge=True)
    assert decode_gemm.is_merged(m.model)
    # one copy of the weights: the merged tensors replace the originals
    assert sum(p.numel() for p in m.model.parameters()) == params
    got = m.model(input_ids=ids).logits
    h.undo()
    assert not decode_gemm.is_merged(m.model)
    for layer in m.model.model.layers:
        assert type(layer.self_attn).__name__ == "Qwen2Attention"
        assert type(layer.mlp).__name__ == "Qwen2MLP"
        for name in ("q_proj", "k_proj", "v_proj"):
            assert type(getattr(layer.self_attn, name)) is nn.Linear
    again = m.model(input_ids=ids).logits
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-5)
    assert torch.equal(got.argmax(-1), want.argmax(-1))
    assert torch.equal(again, want)


def test_engine_kwarg_and_env_flag(m, monkeypatch):
    from server.engine import ENGINES

    want = _paged(m, fused=True)
    for kw, env in (({"merge_proj": True}, None), ({}, "1")):
        if env:
            monkeypatch.setenv("NANOSERVE_MERGE_PROJ", env)
        else:
            monkeypatch.delenv("NANOSERVE_MERGE_PROJ", raising=False)
        done = []
        eng = ENGINES["paged_fused_graph"](
            m, on_finish=done.append, max_batch=4, num_blocks=128, **kw
        )
        assert eng.decode_gemm.merged and decode_gemm.is_merged(m.model)
        eng.start()
        for r in _reqs():
            eng.submit(r)
        import time

        t0 = time.time()
        while len(done) < len(PROMPTS) and time.time() - t0 < 60:
            time.sleep(0.01)
        eng.stop()
        assert not decode_gemm.is_merged(m.model)  # stop() undid it
        got = [r.output_tokens for r in sorted(done, key=lambda r: r.id)]
        assert got == want


def test_off_by_default(m, monkeypatch):
    monkeypatch.delenv("NANOSERVE_MERGE_PROJ", raising=False)
    monkeypatch.delenv("NANOSERVE_GEMV_TABLE", raising=False)
    h = decode_gemm.apply(m)
    assert h.report()["merged_groups"] == 0 and not decode_gemm.is_merged(m.model)


def test_lora_disables_merge_and_bank_unmerges():
    from server.lora import LoRABank

    r = tiny_runner()
    r.lora = object()  # a bank is attached: merge must not apply
    h = decode_gemm.apply(r, merge=True)
    assert h.merged == 0 and "LoRA" in h.notes[0]
    r.lora = None
    decode_gemm.merge_projections(r.model)
    bank = LoRABank(r.model, max_adapters=2, max_rank=4)
    assert not decode_gemm.is_merged(r.model)
    assert len(bank.layers) == 4 * len(r.model.model.layers)


def test_quantized_projections_do_not_merge():
    from server.weight_quant import quantize_model

    r = tiny_runner()
    quantize_model(r.model, "int8", dtype=torch.float32)
    assert decode_gemm.merge_projections(r.model) == 0


def test_gemv_needs_cuda(m, tmp_path):
    h = decode_gemm.apply(m, merge=False, gemv={(1, 64, 64): {"block_n": 32}})
    assert h.table_entries == 0 and "CUDA" in h.notes[0]


def test_dispatch_stays_on_torch_for_cpu_tensors():
    skinny_gemm.set_table({(2, 8, 16): {"block_n": 32, "block_k": 64, "split_k": 1}})
    try:
        x, w, b = torch.randn(2, 16), torch.randn(8, 16), torch.randn(8)
        calls = skinny_gemm.KERNEL_CALLS
        assert torch.equal(skinny_gemm.linear(x, w, b), nn.functional.linear(x, w, b))
        assert skinny_gemm.KERNEL_CALLS == calls
    finally:
        skinny_gemm.set_table(None)


@pytest.mark.parametrize(
    "M,N,K,cfg",
    [
        (1, 64, 1536, {"block_n": 32, "block_k": 128, "split_k": 4}),
        (8, 96, 1000, {"block_n": 64, "block_k": 64, "split_k": 3}),
        (32, 40, 8960, {"block_n": 32, "block_k": 256, "split_k": 16}),
        (5, 16, 64, {"block_n": 32, "block_k": 64, "split_k": 1}),
    ],
)
def test_reference_split_k_partition(M, N, K, cfg):
    """The kernel's partition covers K exactly once (masked tail included)."""
    torch.manual_seed(0)
    x = torch.randn(M, K, dtype=torch.float64)
    w = torch.randn(N, K, dtype=torch.float64)
    b = torch.randn(N, dtype=torch.float64)
    ks = skinny_gemm.k_split_len(K, cfg["split_k"], cfg["block_k"])
    assert ks % cfg["block_k"] == 0 and ks * cfg["split_k"] >= K
    got = skinny_gemm.reference_skinny(x, w, b, cfg)
    assert torch.allclose(got, x @ w.T + b, atol=1e-9)


def test_candidate_configs_cover_the_model_shapes():
    for N, K in ((2048, 1536), (1536, 1536), (17920, 1536), (1536, 8960), (256, 1536)):
        for M in (1, 8, 32):
            cfgs = skinny_gemm.candidate_configs(M, N, K)
            assert cfgs
            for c in cfgs:
                assert K // c["split_k"] >= c["block_k"]
                if not c["dot"]:
                    rows = skinny_gemm.block_m(M, False)
                    assert rows * c["block_k"] * c["block_n"] <= 16384
            assert any(not c["dot"] for c in cfgs)
            assert not any(
                c["dot"] for c in skinny_gemm.candidate_configs(M, N, K, dot_ok=False)
            )


def test_load_table_filters_and_checks_device(tmp_path):
    import json

    p = tmp_path / "t.json"
    cfg = {"block_n": 64, "block_k": 128, "split_k": 2, "num_warps": 4}
    p.write_text(
        json.dumps(
            {
                "device": "Tesla T4",
                "entries": [
                    {"M": 8, "N": 2048, "K": 1536, "use": True, "cfg": cfg},
                    {"M": 32, "N": 2048, "K": 1536, "use": False, "cfg": cfg},
                ],
            }
        )
    )
    assert skinny_gemm.load_table(str(p), "Tesla T4") == {(8, 2048, 1536): cfg}
    assert skinny_gemm.load_table(str(p), "NVIDIA A100") == {}


@pytest.mark.skipif(
    os.environ.get("RUN_SLOW") != "1", reason="RUN_SLOW=1 (inductor compile)"
)
@torch.no_grad()
def test_compiled_layers_over_merged_model():
    from server.kernels.graph_step import compiled_layers

    r = tiny_runner()
    ids = torch.tensor([list(b"compiled merged layers")])
    want = r.model(input_ids=ids).logits
    h = decode_gemm.apply(r, merge=True)
    try:
        with compiled_layers(r.model):
            got = r.model(input_ids=ids).logits
    finally:
        h.undo()
    assert torch.equal(got.argmax(-1), want.argmax(-1))
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)
