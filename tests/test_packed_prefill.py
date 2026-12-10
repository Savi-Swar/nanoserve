"""NANOSERVE_PACKED_PREFILL (server/paged_exec.py): a batched prefill runs
its prompts end to end in one row instead of left-padded, and prefix hits
keep one copy of each distinct cached prefix. Same tokens as the padded
paths, same KV in the pool, and off unless asked for."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from server.paged_exec import PagedBatchState, packed_mask
from server.request import Request, SamplingParams
from tests.tiny import tiny_runner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 12
# prefixes of 160 bytes (above PREFIX_MIN_TOKENS = 128 at block size 16)
PRE_A = "".join(chr(97 + (i * 7) % 26) for i in range(160))
PRE_B = "".join(chr(65 + (i * 5) % 26) for i in range(160))


@pytest.fixture(scope="module")
def m():
    return tiny_runner()


def _reqs(prompts, base=0):
    return [
        Request(
            base + i, p, SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True)
        )
        for i, p in enumerate(prompts)
    ]


def _run(
    m,
    packed: bool,
    batches: list[list[str]],
    prefix_cache: bool = True,
    fused=False,
    attn: str = "mask",
):
    """Admit each batch of prompts at once and decode it to the end.
    fused: the served engines' state, with their attention function
    installed as FusedPagedEngine does; it takes the prefill (q_len > 1) to
    SDPA with the mask it is given."""
    from server.kernels.paged_attention_triton import (
        restore_attention,
        use_triton_attention,
    )

    prev = use_triton_attention(m.model) if fused else None
    try:
        st = PagedBatchState(
            m, num_blocks=512, block_size=16, prefix_cache=prefix_cache, fused=fused
        )
        st.packed_prefill = packed
        st.packed_attn = attn
        out, base = [], 0
        for prompts in batches:
            reqs = _reqs(prompts, base)
            base += len(prompts)
            st.add(reqs)
            while st.any_active:
                st.step()
            out.append([list(r.output_tokens) for r in reqs])
            if st.size:
                st.evict(list(range(st.size)))
        return out, st
    finally:
        if fused:
            restore_attention(m.model, prev)


def test_the_mask_is_block_diagonal_causal_with_each_rows_past():
    m = packed_mask([2, 3], [4, 1], [1, 0], torch.float32, "cpu")
    assert m.shape == (1, 1, 5, 10)
    allow = (m[0, 0] == 0).int().tolist()
    # past: 4 keys of prefix 0, 1 key of prefix 1; row 0 owns prefix 1
    assert allow == [
        [0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 1, 0, 0],
        [1, 1, 1, 1, 0, 0, 0, 1, 1, 0],
        [1, 1, 1, 1, 0, 0, 0, 1, 1, 1],
    ]
    assert (
        packed_mask([3], [], [], torch.float16, "cpu")[0, 0] == 0
    ).int().tolist() == [
        [1, 0, 0],
        [1, 1, 0],
        [1, 1, 1],
    ]


def _spy(monkeypatch, m):
    """Count packed masks built and pasts gathered (rows per gather)."""
    import server.paged_exec as pe

    seen = {"masks": 0, "gathers": []}
    real_mask = pe.packed_mask

    def mask(*a, **k):
        seen["masks"] += 1
        return real_mask(*a, **k)

    store_cls = type(PagedBatchState(m, num_blocks=8, block_size=16).store)
    real_gather = store_cls.gather_packed

    def gather(self, tables, lengths):
        seen["gathers"].append(len(tables))
        return real_gather(self, tables, lengths)

    monkeypatch.setattr(pe, "packed_mask", mask)
    monkeypatch.setattr(store_cls, "gather_packed", gather)
    return seen


@pytest.mark.parametrize("fused", [False, True])
def test_misses_of_different_lengths_match_the_padded_batch(m, monkeypatch, fused):
    prompts = ["hi", "a longer prompt here", "mid length one", "x" * 40]
    a, _ = _run(m, False, [prompts], prefix_cache=False, fused=fused)
    seen = _spy(monkeypatch, m)
    b, _ = _run(m, True, [prompts], prefix_cache=False, fused=fused)
    assert a == b and seen == {"masks": 1, "gathers": []}


@pytest.mark.parametrize("fused", [False, True])
def test_shared_prefix_hits_match_and_read_one_copy(m, monkeypatch, fused):
    warm = [PRE_A + " warm"]
    hits = [PRE_A + s for s in (" one", " second q", " 3", " a fourth, longer suffix")]
    a, _ = _run(m, False, [warm, hits], fused=fused)
    seen = _spy(monkeypatch, m)
    b, _ = _run(m, True, [warm, hits], fused=fused)
    assert a == b
    # four hits on one cached prefix: one packed forward, one copy gathered
    assert seen == {"masks": 1, "gathers": [1]}


@pytest.mark.parametrize("fused", [False, True])
def test_hits_on_two_prefixes_match(m, monkeypatch, fused):
    warm = [PRE_A + " w", PRE_B + " w"]
    hits = [PRE_A + " x1", PRE_B + " y22", PRE_A + " z333", PRE_B + " q"]
    a, _ = _run(m, False, [warm, hits], fused=fused)
    seen = _spy(monkeypatch, m)
    b, _ = _run(m, True, [warm, hits], fused=fused)
    assert a == b
    # the warm pair is a packed miss; the four hits gather two pasts
    assert seen == {"masks": 2, "gathers": [2]}


def test_the_packed_kv_in_the_pool_is_the_padded_kv(m):
    prompts = ["first prompt", "second, longer prompt", "3"]
    pools = []
    for packed in (False, True):
        st = PagedBatchState(m, num_blocks=64, block_size=16)
        st.packed_prefill = packed
        st.add(_reqs(prompts))
        rows = []
        for i in range(st.size):
            tbl = st.alloc.tables[st.sids[i]]
            k, v, _ = st.store.gather_batch([tbl], [st.true_len[i]], st.true_len[i])
            rows.append((torch.stack(k), torch.stack(v)))
        pools.append(rows)
    for (ka, va), (kb, vb) in zip(*pools):
        torch.testing.assert_close(ka, kb, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(va, vb, atol=1e-4, rtol=1e-4)


def test_a_single_request_takes_the_unpacked_path(m, monkeypatch):
    import server.paged_exec as pe

    monkeypatch.setattr(pe, "packed_mask", lambda *a, **k: 1 / 0)
    a, _ = _run(m, True, [["only one"]], prefix_cache=False)
    assert len(a[0][0]) == N


@pytest.mark.parametrize(
    "value,expect", [(None, "False"), ("0", "False"), ("1", "True")]
)
def test_flag_is_off_unless_asked_for(value, expect):
    env = {k: v for k, v in os.environ.items() if k != "NANOSERVE_PACKED_PREFILL"}
    if value is not None:
        env["NANOSERVE_PACKED_PREFILL"] = value
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import server.paged_exec as p; print(p.packed_prefill_enabled())",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == expect
