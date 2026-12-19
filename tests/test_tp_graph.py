"""Tensor parallel with CUDA graphs (docs/tp_graph.md): the graphed engines
are accepted under --tp, rank 0's "init" op carries the graph settings, a
worker builds its state from them, and the all-reduce stays outside a
dynamo trace. The capture itself needs two GPUs; on CPU graphs stay off and
the sharded run must still match the unsharded one token for token."""

from __future__ import annotations

import sys

import pytest
import torch
import torch.multiprocessing as mp

from tests.test_tensor_parallel import PROMPTS, _free_port, _req
from tests.tiny import tiny_runner


class _Sent:
    """A rank-0 TPControl stand-in that keeps what it would broadcast."""

    rank, world = 0, 2

    def __init__(self):
        self.ops = []

    def send(self, op):
        self.ops.append(op)


def test_rank_zero_sends_the_graph_settings():
    from server.paged_exec import PagedBatchState

    r = tiny_runner()
    r.tp = _Sent()
    PagedBatchState(
        r,
        num_blocks=32,
        block_size=4,
        fused=True,
        graphs=True,
        graph_buckets=[1, 2, 4],
        graph_max_ctx=256,
        graph_compile=True,
        graph_prefill_default=True,
    )
    kind, kw = r.tp.ops[0]
    assert kind == "init"
    assert {k: kw[k] for k in kw if k.startswith("graph")} == {
        "graphs": True,
        "graph_buckets": (1, 2, 4),
        "graph_max_ctx": 256,
        "graph_compile": True,
        "graph_prefill_default": True,
    }
    # a worker builds its own state from exactly those keyword arguments
    w = tiny_runner()
    kw = dict(kw)
    kw.pop("merge_proj")
    PagedBatchState(w, **kw)


def test_tensor_parallel_still_refuses_the_cpp_allocator():
    from server.paged_exec import PagedBatchState

    r = tiny_runner()
    r.tp = _Sent()
    with pytest.raises(ValueError, match="alloc_backend=py"):
        PagedBatchState(r, num_blocks=32, block_size=4, alloc_backend="cpp")


@pytest.mark.parametrize("engine", ["paged_fused_graph", "paged_fused_graph_compiled"])
def test_serve_accepts_graphed_engines_under_tp(monkeypatch, engine):
    import serve

    seen = {}
    monkeypatch.setattr(serve, "_spawn_tp", lambda a, loras: seen.update(e=a.engine))
    monkeypatch.setattr(sys, "argv", ["serve.py", "--tp", "2", "--engine", engine])
    serve.main()
    assert seen == {"e": engine}


def test_serve_refuses_other_engines_under_tp(monkeypatch, capsys):
    import serve

    monkeypatch.setattr(
        sys, "argv", ["serve.py", "--tp", "2", "--engine", "continuous"]
    )
    with pytest.raises(SystemExit):
        serve.main()
    assert "--tp needs --engine paged, paged_fused, paged_fused_graph or" in (
        capsys.readouterr().err
    )


def test_the_all_reduce_is_a_dynamo_graph_break():
    import inspect

    from server import tensor_parallel as tp

    if not (hasattr(torch, "compiler") and hasattr(torch.compiler, "disable")):
        pytest.skip("no torch.compiler.disable")
    src = inspect.getsource(tp)
    assert "_all_reduce = torch.compiler.disable(_all_reduce)" in src
    assert "        _all_reduce(y, self.group)\n" in src
    assert "dist.all_reduce(" not in inspect.getsource(tp.RowParallelLinear)


def _drive_graphed(runner):
    from server.kernels import paged_attention_triton as pat
    from server.paged_exec import PagedBatchState

    pat.use_triton_attention(runner.model)
    st = PagedBatchState(
        runner,
        num_blocks=64,
        block_size=4,
        fused=True,
        graphs=True,
        graph_buckets=[1, 2, 4, 8],
    )
    reqs = [_req(i, p) for i, p in enumerate(PROMPTS)]
    st.add(reqs)
    while st.size:
        done = sorted(st.step())
        if done:
            st.evict(done)
    return [r.output_tokens for r in reqs]


def _proc(rank, world, port, q):
    import torch.distributed as dist

    from server.tensor_parallel import init_process, load_runner, worker_loop

    torch.set_num_threads(1)
    group, tp = init_process(rank, world, port, "cpu")
    base = tiny_runner()
    r = load_runner(
        "tiny", rank, world, group, tp, "cpu", torch.float32,
        model=base.model, tokenizer=base.tokenizer,
    )  # fmt: skip
    try:
        if rank == 0:
            out = _drive_graphed(r)
            tp.send(("stop",))
            q.put(("tokens", out))
        else:
            worker_loop(r)
            q.put(("worker", tp.mismatches))
    finally:
        dist.destroy_process_group()


def test_tp2_with_graphs_asked_matches_unsharded_on_cpu():
    ref = _drive_graphed(tiny_runner())
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_proc, args=(rank, 2, port, q)) for rank in range(2)]
    for p in procs:
        p.start()
    got = {}
    for _ in range(2):
        msg = q.get(timeout=120)
        got[msg[0]] = msg[1]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    assert got["tokens"] == ref
    assert got["worker"] == 0
