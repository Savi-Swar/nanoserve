"""The fused rotary + KV write + paged attention path
(server/kernels/fused_rope_attention.py).

CPU, always: the torch rotary is transformers' apply_rotary_pos_emb bit for
bit; the pure-torch reference of the fused op equals dense attention over
the gathered history plus the new token, and writes the rotated k and v at
the right slots (GQA, mid-block and block-edge lengths, length 1, scattered
block ids, head_dim 64 and 128); and the tiny model decodes token-exactly
through the swapped attention forward with NANOSERVE_FUSED_ATTN on, with the
swap removed on restore.

CUDA + Triton only (skipped here): the fused launch bit-exact against the
unfused Triton path. bench/fused_attn_bench.py correct is the full GPU check.
"""

from __future__ import annotations

import pytest
import torch

from bench.fused_attn_bench import BS, CASES, make_case
from server.kernels import fused_rope_attention as fra
from server.kernels.paged_attention_triton import HAS_TRITON


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_torch_rope_is_transformers_rope(dtype):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    c = make_case(3, 12, 2, 128, [0, 9, 333], dtype=dtype, seed=3)
    q4, k4 = c["q"][:, :, None, :], c["k"][:, :, None, :]  # [B, n, 1, D]
    want_q, want_k = apply_rotary_pos_emb(q4, k4, c["cos"][:, None], c["sin"][:, None])
    assert torch.equal(fra.torch_rope(c["q"], c["cos"], c["sin"]), want_q[:, :, 0])
    assert torch.equal(fra.torch_rope(c["k"], c["cos"], c["sin"]), want_k[:, :, 0])


def _dense(q, k_pool, v_pool, tables, lens_after, bs):
    B, h, d = q.shape
    hkv = k_pool.shape[1]
    out = torch.empty(B, h, d)
    for b in range(B):
        L = int(lens_after[b])
        pos = torch.arange(L)
        slots = tables[b][pos // bs] * bs + pos % bs
        k = k_pool[slots].repeat_interleave(h // hkv, dim=1)  # [L, h, d]
        v = v_pool[slots].repeat_interleave(h // hkv, dim=1)
        s = torch.einsum("hd,lhd->hl", q[b].float(), k.float()) * d**-0.5
        out[b] = torch.einsum("hl,lhd->hd", s.softmax(-1), v.float())
    return out


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"B{c[0]}H{c[1]}kv{c[2]}D{c[3]}")
def test_reference_matches_dense_and_writes_slots(case):
    B, h, hkv, d, lens = case
    c = make_case(B, h, hkv, d, lens, seed=7)
    before_k = c["k_pool"].clone()
    out = fra.reference_fused_rope_kv_attention(
        c["q"], c["k"], c["v"], c["cos"], c["sin"], c["k_pool"], c["v_pool"],
        c["tables"], c["lens"], c["slots"], BS,
    )  # fmt: skip
    # the new token's rotated k / raw v landed at its slot, nothing else moved
    kr = fra.torch_rope(c["k"], c["cos"], c["sin"])
    assert torch.equal(c["k_pool"][c["slots"]], kr)
    assert torch.equal(c["v_pool"][c["slots"]], c["v"])
    other = torch.ones(c["k_pool"].shape[0], dtype=torch.bool)
    other[c["slots"]] = False
    assert torch.equal(c["k_pool"][other], before_k[other])
    qr = fra.torch_rope(c["q"], c["cos"], c["sin"])
    want = _dense(qr, c["k_pool"], c["v_pool"], c["tables"], c["lens"] + 1, BS)
    torch.testing.assert_close(out.float(), want, atol=1e-5, rtol=1e-5)


def test_length_one_is_the_new_token_alone():
    """Before the step the row is empty: the output is exactly v."""
    c = make_case(2, 4, 2, 64, [0, 0], seed=5)
    out = fra.reference_fused_rope_kv_attention(
        c["q"], c["k"], c["v"], c["cos"], c["sin"], c["k_pool"], c["v_pool"],
        c["tables"], c["lens"], c["slots"], BS,
    )  # fmt: skip
    torch.testing.assert_close(out, c["v"].repeat_interleave(2, dim=1))


def _decode(m, reqs_fn, steps_admit=None):
    from server.paged_exec import PagedBatchState

    st = PagedBatchState(m, num_blocks=128, block_size=4, fused=True)
    reqs = reqs_fn()
    st.add(reqs[:2])
    for _ in range(3):
        st.step()
    st.add(reqs[2:])  # mid-stream admission: tables grow, batch reshapes
    while st.any_active:
        done = st.step()
        if done:
            st.evict(done)
    return [r.output_tokens for r in reqs]


def test_tiny_model_token_exact_with_flag(monkeypatch):
    from server.kernels import paged_attention_triton as pat
    from server.request import Request, SamplingParams
    from tests.tiny import tiny_runner

    m = tiny_runner()
    prompts = ["hello world", "abc", "The quick brown fox jumps", "x"]

    def reqs():
        sp = SamplingParams(max_tokens=20, temperature=0.0, ignore_eos=True)
        return [Request(i, p, sp) for i, p in enumerate(prompts)]

    monkeypatch.setattr(fra, "FUSED_ATTN", False)
    prev = pat.use_triton_attention(m.model)
    try:
        off = _decode(m, reqs)
    finally:
        pat.restore_attention(m.model, prev)

    monkeypatch.setattr(fra, "FUSED_ATTN", True)
    calls = fra.FALLBACK_CALLS
    prev = pat.use_triton_attention(m.model)
    attn = [mod for mod in m.model.modules() if type(mod).__name__ == "Qwen2Attention"]
    assert attn and all("forward" in mod.__dict__ for mod in attn)
    try:
        on = _decode(m, reqs)
    finally:
        pat.restore_attention(m.model, prev)
    assert all("forward" not in mod.__dict__ for mod in attn)
    # every decode step of every layer went through the swapped forward
    assert fra.FALLBACK_CALLS - calls >= 2 * 19
    assert len({t for o in off for t in o}) > 10
    assert on == off


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()), reason="needs CUDA + Triton"
)
@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("case", CASES, ids=lambda c: f"B{c[0]}H{c[1]}kv{c[2]}D{c[3]}")
def test_fused_kernel_bitexact_vs_unfused(case, splits):
    from bench.fused_attn_bench import _clone, fused, unfused_triton

    B, h, hkv, d, lens = case
    base = make_case(B, h, hkv, d, lens, "cuda", torch.float16, seed=1)
    u, f = _clone(base), _clone(base)
    assert torch.equal(unfused_triton(u, splits), fused(f, splits))
    assert torch.equal(u["k_pool"], f["k_pool"])
    assert torch.equal(u["v_pool"], f["v_pool"])


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()), reason="needs CUDA + Triton"
)
@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("case", CASES, ids=lambda c: f"B{c[0]}H{c[1]}kv{c[2]}D{c[3]}")
def test_grouped_kernel_close_and_pools_exact(case, splits):
    from bench.fused_attn_bench import _clone, fused, unfused_triton

    B, h, hkv, d, lens = case
    base = make_case(B, h, hkv, d, lens, "cuda", torch.float16, seed=2)
    u, f = _clone(base), _clone(base)
    want = unfused_triton(u, splits)
    got = fused(f, splits, grouped=True)
    torch.testing.assert_close(got, want, atol=4e-3, rtol=0)
    assert torch.equal(u["k_pool"], f["k_pool"])
    assert torch.equal(u["v_pool"], f["v_pool"])


@pytest.mark.parametrize(
    "flags, H, Hkv, want",
    [
        ((False, False), 28, 4, {"grouped": False}),
        ((True, False), 28, 4, {"grouped": True}),
        (
            (False, True),
            28,
            4,
            {"grouped": True, "tc": True, "block_l": 32, "num_warps": 4},
        ),
        # no grouping: the tensor-core kernel would pad a group of 1 to 16 rows
        ((False, True), 8, 8, {"grouped": False}),
    ],
)
def test_served_kernel_args_follow_the_flags(monkeypatch, flags, H, Hkv, want):
    monkeypatch.setattr(fra, "FUSED_GROUPED", flags[0])
    monkeypatch.setattr(fra, "FUSED_TC", flags[1])
    assert fra.served_kernel_args(H, Hkv) == want


def test_flag_3_reads_as_tensor_core_serving():
    import subprocess
    import sys

    code = (
        "import os; os.environ['NANOSERVE_FUSED_ATTN'] = '3'\n"
        "from server.kernels import fused_rope_attention as f\n"
        "print(f.FUSED_ATTN, f.FUSED_GROUPED, f.FUSED_TC, f.TC_BLOCK_L, f.TC_WARPS)"
    )
    got = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert got.stdout.split() == ["True", "False", "True", "32", "4"]


def test_the_decode_step_launches_with_the_served_args(monkeypatch):
    # the tiny model is grouped (4 query heads, 2 kv heads): with flag 3 each
    # decode step's launch gets the tensor-core options; a stub stands in for
    # the GPU kernel with the reference math, so the tokens stay the same
    from server.kernels import paged_attention_triton as pat
    from server.request import Request, SamplingParams
    from tests.tiny import tiny_runner

    m = tiny_runner()

    def reqs():
        sp = SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True)
        return [Request(i, p, sp) for i, p in enumerate(["hello world", "abc"])]

    monkeypatch.setattr(fra, "FUSED_ATTN", False)
    prev = pat.use_triton_attention(m.model)
    try:
        off = _decode(m, reqs)
    finally:
        pat.restore_attention(m.model, prev)

    seen = []

    def stub(
        q,
        k,
        v,
        cos,
        sin,
        kf,
        vf,
        tables,
        lens,
        slots,
        bs,
        scale=None,
        max_len=None,
        **kw,
    ):
        seen.append(kw)
        return fra.reference_fused_rope_kv_attention(
            q, k, v, cos, sin, kf, vf, tables, lens, slots, bs, scale=scale
        )

    monkeypatch.setattr(fra, "FUSED_ATTN", True)
    monkeypatch.setattr(fra, "FUSED_TC", True)
    monkeypatch.setattr(fra, "_on_triton", lambda q: True)
    monkeypatch.setattr(fra, "fused_rope_kv_paged_attention", stub)
    prev = pat.use_triton_attention(m.model)
    try:
        on = _decode(m, reqs)
    finally:
        pat.restore_attention(m.model, prev)
    assert len(seen) >= 2 * 7
    assert all(
        kw == {"grouped": True, "tc": True, "block_l": 32, "num_warps": 4}
        for kw in seen
    )
    assert on == off


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()), reason="needs CUDA + Triton"
)
def test_tensor_core_serving_warms_and_compiles_fp16_dots(monkeypatch):
    from bench.fused_attn_bench import _compiled_dots
    from tests.tiny import tiny_runner

    monkeypatch.setattr(fra, "FUSED_TC", True)
    model = tiny_runner().model.to("cuda", torch.float16)
    fra.warm_fused_kernels(model)
    # Triton 3.9.0 has tensor-core dots from compute capability 8.0 up. Below
    # it (a T4 is 7.5) the dot falls back to FMA and its operands are
    # promoted to the fp32 result (AccelerateMatmul.cpp), so flag 3 compiles
    # no fp16 dot there.
    want = "f16" if torch.cuda.get_device_capability() >= (8, 0) else "f32"
    assert _compiled_dots() == [(want, want), (want, want)]


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()), reason="needs CUDA + Triton"
)
def test_the_warm_up_counts_its_own_launches():
    from tests.tiny import tiny_runner

    model = tiny_runner().model.to("cuda", torch.float16)
    calls, warm = fra.FUSED_CALLS, fra.WARM_CALLS
    fra.warm_fused_kernels(model)
    assert fra.FUSED_CALLS - calls == 4 == fra.WARM_CALLS - warm


def test_last_kernel_is_cleared_before_a_launch(monkeypatch):
    monkeypatch.setattr(fra, "LAST_KERNEL", object())
    monkeypatch.setattr(fra, "HAS_TRITON", False)
    z = torch.zeros(1, 2, 64)
    with pytest.raises(RuntimeError):
        fra.fused_rope_kv_paged_attention(z, z, z, z[:, 0], z[:, 0], z, z, z, z, z, 16)
    assert fra.LAST_KERNEL is None
