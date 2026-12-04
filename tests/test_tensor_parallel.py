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
            }
            if merge:
                # rank 0 merges its shards; the "init" op tells the worker
                from server.decode_gemm import is_merged, merge_projections

                merge_projections(r.model)
                shapes["merged"] = is_merged(r.model)
            out = _drive(r, fused)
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


@pytest.mark.parametrize("fused,merge", [(False, False), (True, False), (True, True)])
def test_tp2_matches_unsharded(fused, merge):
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
    # tiny model: 4 heads x 16 dims, 2 kv heads; each rank holds half
    assert shapes == {"q": (32, 64), "o": (64, 32), "kv_heads": 1}
    assert tokens == ref
    assert mismatches == 0 and ops > N
