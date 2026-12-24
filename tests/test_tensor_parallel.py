"""Tensor parallel (server/tensor_parallel.py) on CPU: two gloo processes,
the tiny random Qwen2 split across them, against the unsharded model.

Covers both decode paths (gather and fused), an admission while the batch
is decoding, the control channel's token check (no mismatches), and merged
q/k/v + gate/up shards (server/decode_gemm.py) on both ranks."""

from __future__ import annotations

import socket

import pytest
import torch
import torch.multiprocessing as mp

from tests.tiny import tiny_runner

PROMPTS = ["hello there", "the quick brown fox", "a", "lorem ipsum dolor"]
LATE = "jumps over the lazy dog"
N = 10


def _req(i, prompt):
    from server.request import Request, SamplingParams

    return Request(
        i, prompt, SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True)
    )


def _drive(runner, fused: bool) -> list[list[int]]:
    """Same operation sequence for the sharded and unsharded runs."""
    from server.kernels import paged_attention_triton as pat
    from server.paged_exec import PagedBatchState

    if fused:
        pat.use_triton_attention(runner.model)
    st = PagedBatchState(runner, num_blocks=64, block_size=4, fused=fused)
    reqs = [_req(i, p) for i, p in enumerate(PROMPTS)]
    st.add(reqs)
    late = _req(9, LATE)
    steps = 0
    while st.size:
        done = sorted(st.step())
        if done:
            st.evict(done)
        steps += 1
        if steps == 3:
            st.add([late])
    return [r.output_tokens for r in reqs + [late]]


def _proc(rank, world, port, fused, q, merge=False):
    import torch.distributed as dist

    from server.tensor_parallel import init_process, load_runner, worker_loop

    torch.set_num_threads(1)
    group, tp = init_process(rank, world, port, "cpu")
    base = tiny_runner()
    r = load_runner(
        "tiny",
        rank,
        world,
        group,
        tp,
        "cpu",
        torch.float32,
        model=base.model,
        tokenizer=base.tokenizer,
    )
    try:
        if rank == 0:
            shapes = {
                "q": tuple(r.model.model.layers[0].self_attn.q_proj.weight.shape),
                "o": tuple(r.model.model.layers[0].self_attn.o_proj.weight.shape),
                "kv_heads": r.model.config.num_key_value_heads,
                "head": tuple(r.model.lm_head.weight.shape),
                "head_type": type(r.model.lm_head).__name__,
                # the embedding keeps the full table (the tiny model ties it)
                "embed": tuple(r.model.model.embed_tokens.weight.shape),
            }
            if merge:
                # rank 0 merges its shards; the "init" op tells the worker
                from server.decode_gemm import is_merged, merge_projections

                merge_projections(r.model)
                shapes["merged"] = is_merged(r.model)
            out = _drive(r, fused)
            # the head the steps ran: the state swaps in the local argmax
            shapes["ran"] = type(r.model.lm_head).__name__
            tp.send(("stop",))
            q.put(("tokens", out, shapes))
        else:
            worker_loop(r)
            from server.decode_gemm import is_merged

            q.put(("worker", tp.mismatches, tp.ops, is_merged(r.model)))
    finally:
        dist.destroy_process_group()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize(
    "fused,merge,vocab",
    [
        (False, False, True),
        (True, False, True),
        (True, True, True),
        (True, False, False),
    ],
)
def test_tp2_matches_unsharded(fused, merge, vocab, monkeypatch):
    # spawned ranks inherit the environment
    monkeypatch.setenv("NANOSERVE_TP_VOCAB_HEAD", "1" if vocab else "0")
    # the split head takes the local argmax by default at two ranks; the
    # merged case keeps the full gather covered (tests/test_tp_graph.py runs
    # the default)
    if merge:
        monkeypatch.setenv("NANOSERVE_TP_LOCAL_ARGMAX", "0")
    else:
        monkeypatch.delenv("NANOSERVE_TP_LOCAL_ARGMAX", raising=False)
    ref = _drive(tiny_runner(), fused)
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target=_proc, args=(rank, 2, port, fused, q, merge))
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    got = {}
    for _ in range(2):
        msg = q.get(timeout=120)
        got[msg[0]] = msg[1:]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    tokens, shapes = got["tokens"]
    mismatches, ops, worker_merged = got["worker"]
    # merged q/k/v and gate/up per rank (server/decode_gemm.py), mirrored
    assert shapes.pop("merged", False) == merge and worker_merged == merge
    # tiny model: 4 heads x 16 dims, 2 kv heads; each rank holds half, and
    # half of the 258-row LM head when it is split by vocabulary
    head = ((129, 64), "VocabParallelHead") if vocab else ((258, 64), "Linear")
    assert (shapes.pop("head"), shapes.pop("head_type")) == head
    # the split head runs the local argmax by default; the merged case is set
    # to the full gather, so both stay covered
    ran = "Linear" if not vocab else "VocabParallelHead" if merge else "LocalArgmaxHead"
    assert shapes.pop("ran") == ran
    assert shapes == {"q": (32, 64), "o": (64, 32), "kv_heads": 1, "embed": (258, 64)}
    assert tokens == ref
    assert mismatches == 0 and ops > N


@pytest.mark.parametrize("V,bias", [(258, False), (7, True), (8, True)])
def test_the_vocab_head_halves_join_to_the_full_head(V, bias, monkeypatch):
    """Both ranks' halves, joined as the all-gather joins them (rank order,
    last dim), give the replicated head's logits; an odd vocabulary pads the
    last rank with zero rows and cuts them off."""
    from torch import nn

    from server import tensor_parallel as tpm

    torch.manual_seed(0)
    full = nn.Linear(16, V, bias=bias)
    heads = [tpm.VocabParallelHead(full, r, 2, None) for r in range(2)]
    n = -(-V // 2)
    assert [h.weight.shape for h in heads] == [(n, 16), (n, 16)]
    assert heads[1].weight[V - n :].abs().sum() == 0
    x = torch.randn(3, 1, 16)
    parts = [torch.nn.functional.linear(x, h.weight, h.bias) for h in heads]
    monkeypatch.setattr(tpm, "_all_gather_last", lambda y, g, w: torch.cat(parts, -1))
    got = heads[0](x)
    assert got.shape == (3, 1, V) and heads[0].out_features == V
    torch.testing.assert_close(got, full(x))
    # the head owns copies: the source Linear (a tied embedding) is untouched
    assert heads[0].weight.data_ptr() != full.weight.data_ptr()


def test_the_vocab_head_switch(monkeypatch):
    from server import tensor_parallel as tpm

    for v, want in (
        ("", True),
        ("1", True),
        ("TRUE", True),
        (" on ", True),
        ("yes", True),
        ("0", False),
        ("false", False),
        ("Off", False),
        ("no", False),
    ):
        monkeypatch.setenv("NANOSERVE_TP_VOCAB_HEAD", v)
        assert tpm.vocab_head_on() is want, v
    for bad in ("2", "maybe", "enabled"):
        monkeypatch.setenv("NANOSERVE_TP_VOCAB_HEAD", bad)
        with pytest.raises(ValueError):
            tpm.vocab_head_on()
    monkeypatch.delenv("NANOSERVE_TP_VOCAB_HEAD")
    assert tpm.vocab_head_on() is True


@pytest.mark.parametrize("vocab", [True, False])
def test_shard_model_logs_the_head_each_rank_holds(vocab, capsys):
    """The line a served log carries, read by bench/tp7b_gap_summary.py."""
    from server.tensor_parallel import shard_model

    m = tiny_runner().model
    shard_model(m, 1, 2, None, vocab_head=vocab)
    err = capsys.readouterr().err
    want = "VocabParallelHead [129, 64]" if vocab else "Linear [258, 64]"
    assert err == f"nanoserve tp rank 1/2: lm_head {want}\n"
