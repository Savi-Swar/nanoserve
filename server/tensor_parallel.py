"""Tensor parallel serving: one model split across N GPUs (Megatron-style).

Weights: in every decoder layer q/k/v and gate/up are column-parallel (each
rank holds 1/N of the attention heads and of the MLP width); o_proj and
down_proj are row-parallel, followed by one all-reduce each. So a layer
costs two all-reduces of the hidden state, every rank holds 1/N of the
layer weights and 1/N of the KV cache (its own KV heads). The embeddings stay
replicated. The LM head is split by vocabulary: each rank computes 1/N of the
logits and an all-gather gives every rank the identical full row
(VocabParallelHead; NANOSERVE_TP_VOCAB_HEAD=0 keeps it replicated, as before
2026-12-23).

HF's Qwen2 modules run unchanged on the shards: attention reshapes with -1
heads and the query/KV head ratio is the same on every rank, so only the
Linear weights and a few config counts change.

Control: only rank 0 serves HTTP and schedules. Its PagedBatchState
broadcasts each state operation (init, add, step, evict) over a gloo group
before running it; workers replay the same operations on their own
PagedBatchState over their shard, so every forward's all-reduces line up
across ranks. Each step also carries rank 0's sampled tokens; a worker that
sampled differently adopts rank 0's tokens and counts a mismatch (the
all-reduced logits are identical on every rank, so this stays 0 in
practice; tests assert it).

    python serve.py --tp 2 --engine paged_fused --model Qwen/Qwen2.5-3B-Instruct

CUDA graphs: with --engine paged_fused_graph or paged_fused_graph_compiled
every rank records its decode buckets (and the captured prefill) at init,
from the same "init" op, so the NCCL all-reduces sit inside the recordings
and a step on every rank is one replay (docs/tp_graph.md).
"""

from __future__ import annotations

import os
import sys
import weakref

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

COLUMN = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
ROW = ("o_proj", "down_proj")


class RowParallelLinear(nn.Module):
    """y = all_reduce(x_shard @ W_shard^T) + b: the input dim is split."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, group):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=False)
        self.group = group
        self.in_features = weight.shape[1]
        self.out_features = weight.shape[0]

    def forward(self, x):
        y = F.linear(x, self.weight)
        _all_reduce(y, self.group)
        return y if self.bias is None else y + self.bias


def _all_reduce(y: torch.Tensor, group) -> None:
    """In place. Under torch.cuda.graph the NCCL launch is recorded like
    any kernel, so a replay all-reduces on every rank that replays the same
    recording (docs/tp_graph.md)."""
    dist.all_reduce(y, group=group)


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    # the compiled-graph engine traces decoder layers with dynamo; the
    # collective stays outside the traced graph (a graph break costs
    # nothing once the step is captured in a CUDA graph)
    _all_reduce = torch.compiler.disable(_all_reduce)


_ON = ("1", "true", "on", "yes")
_OFF = ("0", "false", "off", "no")


def vocab_head_on() -> bool:
    """NANOSERVE_TP_VOCAB_HEAD: unset or empty is on; 1/true/on/yes and
    0/false/off/no in any case; anything else is refused."""
    v = os.environ.get("NANOSERVE_TP_VOCAB_HEAD", "").strip().lower()
    if v in ("", *_ON):
        return True
    if v in _OFF:
        return False
    raise ValueError(
        f"NANOSERVE_TP_VOCAB_HEAD={v!r}: use 1/true/on/yes or 0/false/off/no"
    )


# the line every rank prints once its model is sharded, so a served log shows
# which head each rank ran (bench/tp7b_gap_summary.py reads it)
HEAD_LOG = "nanoserve tp rank {rank}/{world}: lm_head {kind} {shape}"


def head_log_line(model: nn.Module, rank: int, world: int) -> str:
    head = getattr(model, "lm_head", None)
    w = getattr(head, "weight", None)
    return HEAD_LOG.format(
        rank=rank,
        world=world,
        kind=type(head).__name__,
        shape=list(w.shape) if w is not None else None,
    )


def _all_gather_last(y: torch.Tensor, group, world: int) -> torch.Tensor:
    """Every rank's y [..., n], joined on the last dim in rank order. Under
    torch.cuda.graph the NCCL all-gather is recorded like the all-reduce."""
    flat = y.reshape(-1, y.shape[-1]).contiguous()
    out = flat.new_empty(world * flat.shape[0], flat.shape[1])
    if dist.get_backend(group) == "nccl":
        dist.all_gather_into_tensor(out, flat, group=group)
    else:
        dist.all_gather(list(out.chunk(world)), flat, group=group)
    out = out.view(world, flat.shape[0], flat.shape[1]).permute(1, 0, 2)
    return out.reshape(*y.shape[:-1], world * flat.shape[1])


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    _all_gather_last = torch.compiler.disable(_all_gather_last)


class VocabParallelHead(nn.Module):
    """The LM head split by vocabulary rows: each rank holds 1/N of them,
    computes 1/N of the logits, and an all-gather gives every rank the full,
    identical row (vLLM's ParallelLMHead splits it the same way). At tp=2 a
    rank reads half the head's weights per step: for Qwen2.5-7B, 0.55 of
    1.09 GB of fp16, which the profile put at about 6 ms of a 57 ms T4
    step (docs/tp7b_gap.md). Rows past the vocabulary (when N does not
    divide it) are zero and cut off after the gather."""

    def __init__(self, head: nn.Linear, rank: int, world: int, group):
        super().__init__()
        V, d = head.weight.shape
        n = -(-V // world)
        w = head.weight.data[rank * n : (rank + 1) * n]
        b = None if head.bias is None else head.bias.data[rank * n : (rank + 1) * n]
        if w.shape[0] < n:
            w = torch.cat([w, w.new_zeros(n - w.shape[0], d)])
            if b is not None:
                b = torch.cat([b, b.new_zeros(n - b.shape[0])])
        self.weight = nn.Parameter(w.clone(), requires_grad=False)
        self.bias = None if b is None else nn.Parameter(b.clone(), requires_grad=False)
        self.group, self.world = group, world
        self.in_features, self.out_features = d, V

    def forward(self, x):
        y = F.linear(x, self.weight, self.bias)
        y = _all_gather_last(y, self.group, self.world)
        return y if y.shape[-1] == self.out_features else y[..., : self.out_features]


def _cols(lin: nn.Linear, rank: int, world: int) -> nn.Linear:
    n = lin.out_features // world
    sl = slice(rank * n, (rank + 1) * n)
    out = nn.Linear(lin.in_features, n, bias=lin.bias is not None)
    out.weight = nn.Parameter(lin.weight.data[sl].clone(), requires_grad=False)
    if lin.bias is not None:
        out.bias = nn.Parameter(lin.bias.data[sl].clone(), requires_grad=False)
    return out


def _rows(lin: nn.Linear, rank: int, world: int, group) -> RowParallelLinear:
    n = lin.in_features // world
    w = lin.weight.data[:, rank * n : (rank + 1) * n].clone()
    b = None if lin.bias is None else lin.bias.data.clone()
    return RowParallelLinear(w, b, group)


def shard_model(
    model: nn.Module, rank: int, world: int, group=None, vocab_head: bool | None = None
) -> None:
    """In place: keep this rank's shard of every decoder layer, and of the LM
    head unless vocab_head is False (None reads NANOSERVE_TP_VOCAB_HEAD)."""
    cfg = model.config
    heads, kv = cfg.num_attention_heads, cfg.num_key_value_heads
    if heads % world or kv % world or cfg.intermediate_size % world:
        raise ValueError(
            f"tp={world} must divide heads {heads}, kv heads {kv} and "
            f"intermediate size {cfg.intermediate_size}"
        )
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name in COLUMN:
                if hasattr(parent, name):
                    setattr(parent, name, _cols(getattr(parent, name), rank, world))
            for name in ROW:
                if hasattr(parent, name):
                    setattr(
                        parent, name, _rows(getattr(parent, name), rank, world, group)
                    )
    vocab_head = vocab_head_on() if vocab_head is None else vocab_head
    head = getattr(model, "lm_head", None)
    if vocab_head and type(head) is nn.Linear:
        # a tied head (small Qwen models) gets its own copy of its rows; the
        # embedding keeps the full table
        model.lm_head = VocabParallelHead(head, rank, world, group)
    print(head_log_line(model, rank, world), file=sys.stderr, flush=True)
    # per-rank counts, read by the paged KV store (n_kv_heads per rank)
    cfg.head_dim = head_dim
    cfg.num_attention_heads = heads // world
    cfg.num_key_value_heads = kv // world
    cfg.intermediate_size //= world
    cfg.tp_size = world


class TPControl:
    """Object channel from rank 0 to the workers (gloo, CPU)."""

    def __init__(self, rank: int, world: int, group):
        self.rank, self.world, self.group = rank, world, group
        self.mismatches = 0
        self.ops = 0
        # this rank's batch states (PagedBatchState registers itself), so
        # close_process can drop their CUDA graphs before the groups go
        self._states: list = []

    def register(self, state) -> None:
        self._states.append(weakref.ref(state))

    def drop_graphs(self) -> int:
        """Release the captured decode and prefill graphs of every live
        registered state; returns how many were dropped. A state used after
        this runs its eager fused step."""
        n = 0
        for ref in self._states:
            st = ref()
            for name in ("_graphed", "_graph_prefill"):
                if st is not None and getattr(st, name, None) is not None:
                    setattr(st, name, None)
                    n += 1
        return n

    def send(self, op) -> None:
        dist.broadcast_object_list([op], src=0, group=self.group)
        self.ops += 1

    def recv(self):
        box = [None]
        dist.broadcast_object_list(box, src=0, group=self.group)
        self.ops += 1
        return box[0]


def init_process(rank: int, world: int, port: int, device_type: str):
    """torch.distributed setup: nccl for the all-reduces on CUDA (gloo on
    CPU), plus a gloo group for control messages."""
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)
    backend = "nccl" if device_type == "cuda" else "gloo"
    kw = {}
    if device_type == "cuda":
        torch.cuda.set_device(rank)
        kw["device_id"] = torch.device("cuda", rank)
    dist.init_process_group(backend, rank=rank, world_size=world, **kw)
    ctrl = dist.new_group(backend="gloo") if backend != "gloo" else dist.group.WORLD
    return dist.group.WORLD, TPControl(rank, world, ctrl)


def close_process(tp: TPControl | None = None, wait_s: float = 20.0) -> None:
    """End this rank's process groups. First the CUDA graphs of its batch
    states are dropped and the device synchronized: their recordings hold
    NCCL launches, and on the 12-19 Kaggle check ranks that had replayed
    graphs did not leave destroy_process_group (docs/tp_graph.md). Then the
    groups are destroyed under a watchdog: a rank still inside after wait_s
    seconds prints every thread's stack to stderr and exits with code 1, so
    a stuck rank never outlives its server holding a GPU."""
    import faulthandler
    import gc

    if tp is not None:
        tp.drop_graphs()
    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()
    faulthandler.dump_traceback_later(wait_s, exit=True)
    try:
        dist.destroy_process_group()
    finally:
        faulthandler.cancel_dump_traceback_later()


def load_runner(
    model_name: str,
    rank: int,
    world: int,
    group,
    tp: TPControl,
    device: str,
    dtype=None,
    model=None,
    tokenizer=None,
):
    """A ModelRunner holding this rank's shard on `device`. Ranks load one
    at a time (full checkpoint on CPU, shard, move, free), so host memory
    peaks at about one full model plus one shard, not N full models."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .model import ModelRunner, pick_dtype

    dtype = dtype or pick_dtype(device.split(":")[0])
    r = ModelRunner.__new__(ModelRunner)
    for turn in range(world):
        if turn == rank:
            m = model
            if m is None:
                m = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
            shard_model(m, rank, world, group)
            r.model = m.to(device).eval()
            r.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        dist.barrier(group=tp.group)
    r.pipeline = False
    r.device = device
    r.dtype = dtype
    r.eos_id = r.tokenizer.eos_token_id
    r.model_name = model_name
    r.quant = None
    r.quant_report = None
    r.tp = tp
    return r


def worker_loop(runner) -> None:
    """Ranks > 0: replay rank 0's batch-state operations until "stop"."""
    from .paged_exec import PagedBatchState
    from .request import Request

    tp = runner.tp
    state = None
    while True:
        op = tp.recv()
        kind = op[0]
        if kind == "init":
            kw = dict(op[1])
            if kw.pop("merge_proj", False):
                from .decode_gemm import is_merged, merge_projections

                if not is_merged(runner.model):
                    merge_projections(runner.model)
            if kw.get("fused"):
                from .kernels.paged_attention_triton import (
                    use_triton_attention,
                    warm_decode_kernels,
                )

                use_triton_attention(runner.model)
                warm_decode_kernels(runner.model, block_size=kw["block_size"])
            state = PagedBatchState(runner, **kw)
        elif kind == "add":
            reqs = []
            for rid, ids, sampling in op[1]:
                r = Request(rid, "", sampling, prompt_ids=list(ids))
                reqs.append(r)
            state.add(reqs)
        elif kind == "step":
            lead = op[1]
            if lead is not None and lead != state.last_tok:
                # adopt rank 0's tokens (see module docstring)
                tp.mismatches += 1
                for i, t in enumerate(lead):
                    state.last_tok[i] = t
                    state.reqs[i].output_tokens[-1] = t
            # rank 0's choice of the local argmax for this step (tp_argmax),
            # set on the state so a wrapped step() (bench.tp_stepprof) works
            state.ids_from_lead = op[2] if len(op) > 2 else None
            state.step()
        elif kind == "evict":
            state.evict(op[1])
        elif kind == "stop":
            return
        else:
            raise RuntimeError(f"unknown tp op {kind!r}")
