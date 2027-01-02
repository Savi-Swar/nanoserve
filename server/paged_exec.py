"""Paged execution: a batch state whose KV lives in a block pool, gathered into
a contiguous cache each decode step and scattered back after.

KV bytes are stored in fixed blocks drawn from a free list
(server/paged_cache.py); attention runs over KV reassembled from a per-sequence
block table.

Gather/scatter is vectorized: a sequence's block table + position maps to a
linear slot (block * block_size + offset), so gathering the whole batch is one
`index_select` per layer, not a Python loop over sequences and blocks. With the
naive per-block loop the serial Python copy dominates at GPU speeds and makes
paging look artificially slow; the slot-table gather keeps the paged-vs-
contiguous comparison about paging itself.

To keep decode OOM-free without a preemption/recompute loop, a sequence reserves
its whole potential span (prompt + max_tokens) at block granularity on
admission; admission control refuses a request the pool can't hold
(backpressure). Scheduling (continuous admit/evict) matches the contiguous
engine; only the memory substrate changes.

Verified token-for-token against naive decoding by the equivalence oracle.
"""

from __future__ import annotations

import contextlib
import os
import time

import torch
from transformers import DynamicCache

from .batched import _sample_batch
from .model import ModelRunner
from .packed_attention import build_plan, packed_attn_mode, per_prompt
from .paged_cache import BlockAllocator
from .prefix_blocks import SharedBlockAllocator
from .request import Request


class _Inflight:
    """A decode step issued by PagedBatchState.launch() and not yet retired:
    its sampled tokens on the device, and on CUDA a pinned host copy plus the
    event that marks the copy done."""

    __slots__ = ("B", "event", "host", "toks")

    def __init__(self, toks: torch.Tensor, B: int):
        self.toks = toks
        self.B = B
        self.host: torch.Tensor | None = None
        self.event = None


class PagedKVStore:
    """Global block pool: per layer, key/value tensors of shape
    [num_blocks, block_size, n_kv_heads, head_dim]. A token at (block b,
    offset o) lives at linear slot b*block_size + o in the flattened pool."""

    def __init__(self, model: ModelRunner, num_blocks: int, block_size: int):
        cfg = model.model.config
        self.n_layers = cfg.num_hidden_layers
        self.n_kv = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        self.head_dim = getattr(
            cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads
        )
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.n_slots = num_blocks * block_size
        dt = model.dtype
        shape = (num_blocks, block_size, self.n_kv, self.head_dim)
        # each layer's pool lives where that layer's weights live, so a
        # pipeline-sharded model writes and reads KV without cross-GPU hops
        self.layer_dev = [model.layer_device(li) for li in range(self.n_layers)]
        self.key = [
            torch.zeros(shape, device=self.layer_dev[li], dtype=dt)
            for li in range(self.n_layers)
        ]
        self.val = [
            torch.zeros(shape, device=self.layer_dev[li], dtype=dt)
            for li in range(self.n_layers)
        ]

    def _flat(
        self, t
    ):  # [num_blocks, block_size, n_kv, head_dim] -> [n_slots, n_kv, head_dim]
        return t.view(self.n_slots, self.n_kv, self.head_dim)

    def _slots(self, table: list[int], start: int, length: int, dev) -> torch.Tensor:
        """Linear slot index for positions [start, start+length) of one seq."""
        pos = torch.arange(start, start + length, device=dev)
        tbl = torch.tensor(table, device=dev, dtype=torch.long)
        return tbl[pos // self.block_size] * self.block_size + (pos % self.block_size)

    def _per_dev(self, t: torch.Tensor) -> dict:
        """One copy of an index tensor per pool device (no-op single-GPU)."""
        out = {}
        for dev in self.layer_dev:
            k = str(dev)
            if k not in out:
                out[k] = t.to(dev)
        return out

    def write_range(
        self, table: list[int], start: int, k_layers, v_layers, length: int
    ):
        """Write `length` contiguous tokens (k_layers[li]/v_layers[li] are
        [n_kv, length, head_dim]) starting at position `start`."""
        slots = self._per_dev(self._slots(table, start, length, self.layer_dev[0]))
        for li in range(self.n_layers):
            s = slots[str(self.layer_dev[li])]
            k = k_layers[li].permute(1, 0, 2).to(s.device).contiguous()
            v = v_layers[li].permute(1, 0, 2).to(s.device).contiguous()
            self._flat(self.key[li]).index_copy_(0, s, k)
            self._flat(self.val[li]).index_copy_(0, s, v)

    def write_batch(
        self, tables, lengths, k_layers, v_layers, starts=None, offsets=None
    ):
        """Write a left-padded prompt batch in one index_copy_ per layer.
        k_layers[li]/v_layers[li] are [B', n_kv, W, head_dim] with prompt j's
        `lengths[j]` tokens at positions W - lengths[j] .. W; rows past
        len(tables) are ignored. Row j lands at sequence positions
        starts[j] .. starts[j] + lengths[j] (default 0: a whole prompt; a
        prefix hit's suffix starts after its cached blocks). Same values as
        one write_range per row, without the per-row launches. With
        `offsets` the batch is packed instead: one row whose prompt j holds
        columns offsets[j] .. offsets[j] + lengths[j]."""
        W = k_layers[0].shape[2]
        rows, cols, slots = [], [], []
        bs = self.block_size
        if starts is None:
            starts = [0] * len(tables)
        for j, (table, n, a) in enumerate(zip(tables, lengths, starts)):
            c0 = W - n if offsets is None else offsets[j]
            r0 = j if offsets is None else 0
            for p in range(n):
                rows.append(r0)
                cols.append(c0 + p)
                q = a + p
                slots.append(table[q // bs] * bs + q % bs)
        dev0 = self.layer_dev[0]
        rows_t = torch.tensor(rows, dtype=torch.long).to(dev0, non_blocking=True)
        cols_t = torch.tensor(cols, dtype=torch.long).to(dev0, non_blocking=True)
        slots_t = torch.tensor(slots, dtype=torch.long).to(dev0, non_blocking=True)
        by_r, by_c, by_s = (
            self._per_dev(rows_t),
            self._per_dev(cols_t),
            self._per_dev(slots_t),
        )
        for li in range(self.n_layers):
            d = str(self.layer_dev[li])
            r, c, s = by_r[d], by_c[d], by_s[d]
            k = k_layers[li].to(s.device)[r, :, c, :]  # [N, n_kv, head_dim]
            v = v_layers[li].to(s.device)[r, :, c, :]
            self._flat(self.key[li]).index_copy_(0, s, k)
            self._flat(self.val[li]).index_copy_(0, s, v)

    def write_tokens(self, slots: torch.Tensor, k_last, v_last):
        """Scatter one new token per row. k_last[li]/v_last[li] are
        [B, n_kv, head_dim]; slots is [B] (one linear slot per row)."""
        by = self._per_dev(slots)
        for li in range(self.n_layers):
            s = by[str(self.layer_dev[li])]
            self._flat(self.key[li]).index_copy_(0, s, k_last[li].to(s.device))
            self._flat(self.val[li]).index_copy_(0, s, v_last[li].to(s.device))

    def gather_packed(self, tables, lengths):
        """The KV of several sequences end to end in one row: keys[li] and
        values[li] are [1, n_kv, sum(lengths), head_dim], sequence j at
        columns sum(lengths[:j]) onward. No padding."""
        dev = self.key[0].device
        idx = torch.cat([self._slots(tb, 0, L, dev) for tb, L in zip(tables, lengths)])
        N = idx.numel()
        flat_by = self._per_dev(idx)
        keys, vals = [], []
        for li in range(self.n_layers):
            flat_idx = flat_by[str(self.layer_dev[li])]
            k = self._flat(self.key[li]).index_select(0, flat_idx)
            v = self._flat(self.val[li]).index_select(0, flat_idx)
            keys.append(k.view(1, N, self.n_kv, self.head_dim).transpose(1, 2))
            vals.append(v.view(1, N, self.n_kv, self.head_dim).transpose(1, 2))
        return keys, vals

    def gather_batch(self, tables, lengths, T_max):
        """Left-padded KV for the whole batch. Returns (keys, values, mask)
        where keys[li]/values[li] are [B, n_kv, T_max, head_dim]. One
        index_select per layer, no Python loop over blocks."""
        dev = self.key[0].device
        B = len(tables)
        slot_idx = torch.zeros(B, T_max, dtype=torch.long, device=dev)
        mask = torch.zeros(B, T_max, dtype=torch.long, device=dev)
        for i, (table, L) in enumerate(zip(tables, lengths)):
            pad = T_max - L
            slot_idx[i, pad:] = self._slots(table, 0, L, dev)
            mask[i, pad:] = 1
        flat_by = self._per_dev(slot_idx.reshape(-1))
        keys, vals = [], []
        for li in range(self.n_layers):
            flat_idx = flat_by[str(self.layer_dev[li])]
            k = self._flat(self.key[li]).index_select(0, flat_idx)
            v = self._flat(self.val[li]).index_select(0, flat_idx)
            keys.append(
                k.view(B, T_max, self.n_kv, self.head_dim)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
            vals.append(
                v.view(B, T_max, self.n_kv, self.head_dim)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
        return keys, vals, mask


class CppAllocator:
    """The Python BlockAllocator's surface over the C++ one, so the paged
    state can run its block bookkeeping in nanoserve_core unchanged. On the
    fused path the allocator is touched only at admission and eviction (blocks
    are reserved up front, steps grow device-side counters), so these
    crossings are rare by design and the per-op boundary tax never applies."""

    class _Tables:
        def __init__(self, core):
            self._core = core

        def __getitem__(self, sid):
            return self._core.table(sid)

    def __init__(self, num_blocks: int, block_size: int):
        import nanoserve_core as nc

        self._core = nc.BlockAllocator(num_blocks, block_size)
        self.tables = self._Tables(self._core)
        self.num_blocks = num_blocks
        self.block_size = block_size

    @property
    def num_free(self) -> int:
        return self._core.num_free

    def blocks_for(self, n_tokens: int) -> int:
        return max(1, -(-n_tokens // self.block_size))

    def can_admit(self, n_tokens: int) -> bool:
        return self._core.can_admit(n_tokens)

    def add_seq(self, sid: int, n_tokens: int):
        from .paged_cache import OutOfBlocks

        if not self._core.can_admit(n_tokens):
            raise OutOfBlocks()
        self._core.add_seq(sid, n_tokens)
        return self._core.table(sid)

    def free_seq(self, sid: int):
        self._core.free_seq(sid)


# A prefix hit is admitted alone: its suffix runs as a batch-1 eager
# forward, which on a T4 costs about as much as a whole batched prefill
# (launch-bound, results/ttft_split_t4_fix.json). A hit that reuses only a
# block or two saves less than that, and serializing many of them cost
# throughput at concurrency 32 (results/fusedpc_t4_short_*.json: 16-token
# prompts, at most one block to reuse). So a hit takes the prefix path only
# when it reuses at least this many tokens; shorter matches are prefilled
# with the batch.
PREFIX_MIN_TOKENS = 128


def packed_prefill_enabled() -> bool:
    """NANOSERVE_PACKED_PREFILL=1: a batched prefill that is not captured
    runs its prompts end to end in one row, with a block-diagonal causal
    mask, instead of left-padded to the longest; prefix hits keep one copy
    of each distinct cached prefix (docs/l4_packed.md)."""
    return os.environ.get("NANOSERVE_PACKED_PREFILL", "0") == "1"


def packed_mask(segs: list[int], past: list[int], past_of: list[int], dtype, dev):
    """Additive [1, 1, T, P + T] mask for a packed prefill. Row j's T_j =
    segs[j] queries sit at columns P + sum(segs[:j]) onward; they see every
    key of past block past_of[j] (past[k] keys each, laid end to end before
    the queries; -1 for none) and their own row's keys causally."""
    T, P = sum(segs), sum(past)
    seg = torch.repeat_interleave(
        torch.arange(len(segs), device=dev), torch.tensor(segs, device=dev)
    )
    q = torch.arange(T, device=dev)
    allow = (seg[:, None] == seg[None, :]) & (q[None, :] <= q[:, None])
    if P:
        pseg = torch.repeat_interleave(
            torch.arange(len(past), device=dev), torch.tensor(past, device=dev)
        )
        owner = torch.tensor(past_of, device=dev)[seg]
        allow = torch.cat([owner[:, None] == pseg[None, :], allow], dim=1)
    neg = torch.finfo(dtype).min
    return torch.where(allow, 0.0, neg).to(dtype)[None, None]


def graph_prefill_enabled(default: bool = False) -> bool:
    """Whether to capture the batched prefill in CUDA graphs on a
    single-device graphed state (kernels/graph_prefill.py).
    NANOSERVE_GRAPH_PREFILL=1 turns it on, 0 turns it off; unset (or empty),
    the engine's default: on for paged_fused_graph and
    paged_fused_graph_compiled (docs/gprefill_default_2.md), off for the rest
    (spec_graph)."""
    return graph_prefill_mode(default) is not None


def graph_prefill_mode(default: bool = False) -> str | None:
    """ "capture", "padded" or None (off). NANOSERVE_GRAPH_PREFILL=padded is
    a diagnostic (bench.gprefill_diag): the same bucketed, padded prefill
    forward run eagerly from the same buffers, with no CUDA graph."""
    v = os.environ.get("NANOSERVE_GRAPH_PREFILL", "")
    if v == "padded":
        return "padded"
    return "capture" if (default if v == "" else v == "1") else None


def _graphs_on(model: ModelRunner) -> bool:
    """Whether graphs=True captures anything: CUDA only (a seam the CPU
    tests patch to run the graphed wiring with an uncaptured stand-in)."""
    return str(model.device).startswith("cuda")


class PagedBatchState:
    """Same public interface as BatchState (add / step / evict / size /
    any_active / reqs), but KV lives in the paged store."""

    def __init__(
        self,
        model: ModelRunner,
        num_blocks: int = 4096,
        block_size: int = 16,
        fused: bool = False,
        alloc_backend: str = "py",
        graphs: bool = False,
        graph_buckets=(1, 2, 4, 8, 16),
        graph_max_ctx: int = 4096,
        prefix_cache: bool = False,
        prefix_min_tokens: int | None = None,
        graph_compile: bool = False,
        verify_attn: bool = False,
        graph_prefill_default: bool = False,
        graph_before_capture=None,
        local_argmax: bool | None = None,
    ):
        self.m = model
        # tensor parallel (server/tensor_parallel.py): rank 0 broadcasts each
        # state operation so the workers' forwards line up with its own
        tp = getattr(model, "tp", None)
        self._tp = tp if tp is not None and tp.rank == 0 and tp.world > 1 else None
        if callable(getattr(tp, "register", None)):
            # every rank: close_process drops this state's graphs first
            tp.register(self)
        # greedy decode steps on the vocabulary-split head take each rank's
        # argmax and gather (value, index) pairs, not the logits
        # (server/tp_argmax.py). None reads NANOSERVE_TP_LOCAL_ARGMAX (on by
        # default at two ranks, 0 turns it off); rank 0 sends what it
        # resolved in "init"
        self.local_argmax = False
        if tp is not None and tp.world > 1 and getattr(model, "lora", None) is None:
            from . import tp_argmax

            want = (
                tp_argmax.local_argmax_on(tp.world)
                if local_argmax is None
                else local_argmax
            )
            self.local_argmax = bool(want) and tp_argmax.enable(model.model, tp.rank)
        if local_argmax and not self.local_argmax:
            raise ValueError(
                "local_argmax needs tensor parallel with the vocabulary-split "
                "head and no LoRA adapters"
            )
        if self._tp is not None:
            from .decode_gemm import is_merged

            if alloc_backend != "py":
                raise ValueError("tensor parallel needs alloc_backend=py")
            self._tp.send(
                (
                    "init",
                    {
                        "num_blocks": num_blocks,
                        "block_size": block_size,
                        "fused": fused,
                        "prefix_cache": prefix_cache,
                        # CUDA graphs (docs/tp_graph.md): every rank records
                        # the same buckets in the same order, so the
                        # all-reduces in each recording line up, and a
                        # replay on rank 0 meets the same replay on the
                        # workers (each runs step() from the same op)
                        "graphs": graphs,
                        "graph_buckets": tuple(graph_buckets),
                        "graph_max_ctx": graph_max_ctx,
                        "graph_compile": graph_compile,
                        "graph_prefill_default": graph_prefill_default,
                        # merged q/k/v, gate/up (server/decode_gemm.py):
                        # the workers mirror rank 0's layout
                        "merge_proj": is_merged(model.model),
                        "local_argmax": self.local_argmax,
                    },
                )
            )
        self.store = PagedKVStore(model, num_blocks, block_size)
        # prefix_cache: leading full blocks shared across sequences with the
        # same token prefix (server/prefix_blocks.py); hits prefill only the
        # suffix. Python allocator only; the fused and graphed paths share it,
        # since a hit's suffix prefill is the eager forward on every path.
        self.prefix_cache = prefix_cache
        # None: the module's PREFIX_MIN_TOKENS, read at admit time
        self.prefix_min_tokens = prefix_min_tokens
        # multi-LoRA (server/lora.py): one adapter slot per row, 0 = base
        self.lora = getattr(model, "lora", None)
        self.row_slots: list[int] = []
        if self.lora is not None and prefix_cache:
            # a cached prefix's KV depends on the adapter that wrote it
            raise ValueError("LoRA adapters need prefix_cache=False")
        if self.lora is not None and graphs and graph_compile:
            # the compiled layers would trace LoRALinear (and the delta
            # kernel) through dynamo: not tried yet
            raise ValueError("LoRA adapters do not run with compiled graph layers yet")
        if self.lora is not None and graphs and getattr(model, "pipeline", False):
            # the per-stage graphs (kernels/pp_graphs.py) call the layers
            # directly and were never captured with the slot bank
            raise ValueError("LoRA adapters do not run with pipeline CUDA graphs yet")
        if prefix_cache:
            if alloc_backend != "py":
                raise ValueError("prefix_cache needs the python allocator")
            self.alloc = SharedBlockAllocator(num_blocks, block_size)
        elif alloc_backend == "cpp":
            self.alloc = CppAllocator(num_blocks, block_size)
        else:
            self.alloc = BlockAllocator(num_blocks, block_size)
        # CUDA-graph decode: capture one graph per batch bucket at init, then
        # each step is a buffer copy plus one replay. Requires the fused path
        # and a CUDA device; silently stays un-graphed otherwise.
        self._graphed = None
        self._graph_prefill = None
        self.packed_prefill = packed_prefill_enabled()
        self.packed_attn = packed_attn_mode()
        # blocks the state holds for itself (graph mode's scratch block);
        # accounting checks should expect num_free == num_blocks - this
        self.reserved_blocks = 0
        # decode steps that went through the captured graphs (forward_async
        # and graph_fill); a bench reads it to show a graphed run replayed
        # rather than falling back to the eager fused step
        self.graph_steps = 0
        # graphed steps that replayed the alternate recording (the ids-mode
        # one under the local argmax, the all-base one under LoRA skip-idle)
        self.alt_steps = 0
        # decode steps that took the local argmax (server/tp_argmax.py)
        self.ids_steps = 0
        # a worker's step: rank 0's decision, set by worker_loop per step
        self.ids_from_lead: bool | None = None
        if graphs and fused and _graphs_on(model):
            self.alloc.add_seq(-7, 1)  # scratch block for pad rows
            self.reserved_blocks = 1
            scratch = self.alloc.tables[-7][0]
            for li in range(self.store.n_layers):
                self.store._flat(self.store.key[li])[
                    scratch * block_size : (scratch + 1) * block_size
                ] = 0
                self.store._flat(self.store.val[li])[
                    scratch * block_size : (scratch + 1) * block_size
                ] = 0
            cap = min(graph_max_ctx // block_size + 1, num_blocks)
            if getattr(model, "pipeline", False):
                # a recording cannot span devices: one graph per stage, the
                # activation handoff done eagerly between replays
                from .kernels.pp_graphs import StagePipelineGraphs

                self._graphed = StagePipelineGraphs(
                    model, self.store, block_size, list(graph_buckets), cap, scratch
                )
            else:
                from .kernels.graph_step import GraphedDecode

                if self.lora is not None:
                    # before capture: the graphs record the bank's fixed
                    # slot tensor and its capturable decode path
                    self.lora.make_static(max(graph_buckets))
                self._graphed = GraphedDecode(
                    model.model,
                    self.store,
                    block_size,
                    list(graph_buckets),
                    cap,
                    scratch,
                    compile_layers=graph_compile,
                    verify_attn=verify_attn,
                    before_capture=graph_before_capture,
                    # a second recording per bucket without the adapter
                    # math, replayed when every row is on slot 0
                    # or, with the local argmax, a recording whose head
                    # returns token ids, replayed on all-greedy steps
                    alt_capture=(
                        self.lora.base_capture
                        if self.lora is not None and self.lora.skip_idle
                        else self._ids_capture
                        if self.local_argmax
                        else None
                    ),
                )
                gp_mode = graph_prefill_mode(graph_prefill_default)
                if gp_mode is not None and self.lora is None:
                    from .kernels.graph_prefill import GraphedPrefill

                    self._graph_prefill = GraphedPrefill(
                        model.model,
                        list(graph_buckets),
                        pad_id=model.tokenizer.pad_token_id or model.eos_id or 0,
                        capture=gp_mode == "capture",
                    )
        self.block_size = block_size
        # fused: decode attention reads the pool directly (Triton kernel on
        # CUDA, gather fallback elsewhere) instead of materializing a
        # contiguous copy each step. Requires the model to be switched to the
        # nanoserve attention implementation (kernels.use_triton_attention).
        self.fused = fused
        self.reqs: list[Request] = []
        self.sids: list[int] = []
        self.ids: list[list[int]] = []  # prompt tokens per row
        self.true_len: list[int] = []
        self.last_tok: list[int] = []
        self.active: list[bool] = []
        self._next_sid = 0
        # fused-path device mirrors of tables/lengths; rebuilt on add/evict
        # (rare), incremented in place per step so the hot loop stays free of
        # per-row python
        self._tables_t: torch.Tensor | None = None
        self._lens_t: torch.Tensor | None = None

    def _rebuild_fused(self):
        dev = self.m.device
        B = self.size
        if B == 0:
            self._tables_t = self._lens_t = None
            return
        tables = [self.alloc.tables[self.sids[i]] for i in range(B)]
        maxb = max(len(t) for t in tables)
        tt = torch.zeros(B, maxb, dtype=torch.long)
        for i, t in enumerate(tables):
            tt[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        self._tables_t = tt.to(dev)
        self._lens_t = torch.tensor(self.true_len, dtype=torch.long, device=dev)

    @property
    def size(self) -> int:
        return len(self.reqs)

    @property
    def any_active(self) -> bool:
        return any(self.active)

    def _hit(self, ids: list[int]) -> list[int]:
        """The cached leading blocks a prompt will reuse: its match, if the
        match covers at least prefix_min_tokens, else none."""
        hit = self.alloc.match(ids)
        least = self.prefix_min_tokens
        if least is None:
            least = PREFIX_MIN_TOKENS
        return hit if hit and len(hit) * self.block_size >= least else []

    def can_admit(self, req: Request) -> bool:
        ids = req.input_ids(self.m)
        need = len(ids) + req.sampling.max_tokens
        if self.prefix_cache:
            return self.alloc.can_admit(need, shared=len(self._hit(ids)))
        return self.alloc.can_admit(need)

    # --- admission -----------------------------------------------------
    @torch.no_grad()
    def add(self, reqs: list[Request]):
        if not reqs:
            return
        enc = [r.input_ids(self.m) for r in reqs]
        for r, ids in zip(reqs, enc):
            r.prompt_len = len(ids)
        if self._tp is not None:
            self._tp.send(
                ("add", [(r.id, ids, r.sampling) for r, ids in zip(reqs, enc)])
            )
        if self.lora is not None:
            self._new_slots = {id(r): self.lora.acquire(r.adapter) for r in reqs}
            self.lora.set_rows([self._new_slots[id(r)] for r in reqs])
        elif any(r.adapter for r in reqs):
            raise ValueError("request names a LoRA adapter but none are loaded")
        if self.prefix_cache:
            # requests whose leading blocks are in the pool prefill only their
            # suffix, all hits in one forward; the rest take the batched path.
            # Each hit is matched and then allocated (add_seq pins its shared
            # blocks) before the next request is matched: match() does not
            # pin, and a fresh block drawn for one hit can evict an
            # unreferenced cached block, so a block matched earlier for
            # another hit could be reused under it. In this order a later
            # request only ever matches blocks that are still cached.
            hits, misses = [], []
            try:
                for r, ids in zip(reqs, enc):
                    hit = self._hit(ids)
                    if hit:
                        sid = self._next_sid
                        self._next_sid += 1
                        self.alloc.add_seq(
                            sid, len(ids) + r.sampling.max_tokens, shared=hit
                        )
                        hits.append((r, ids, hit, sid))
                    else:
                        misses.append((r, ids))
            except Exception:
                for _, _, _, sid in hits:
                    self.alloc.free_seq(sid)
                raise
            if hits:
                try:
                    if self.packed_prefill and len(hits) > 1:
                        self._add_prefix_packed(hits)
                    else:
                        self._add_prefix(hits)
                except Exception:
                    for _, _, _, sid in hits:
                        self.alloc.free_seq(sid)
                    raise
            if misses:
                self._add_batched([r for r, _ in misses], [i for _, i in misses])
        else:
            self._add_batched(reqs, enc)
        if self.fused:
            self._rebuild_fused()

    @torch.no_grad()
    def _add_prefix(self, hits: list[tuple[Request, list[int], list[int], int]]):
        """Admit requests whose leading blocks are cached, in one forward.
        Row i's cached blocks give Lh_i tokens of past; its suffix
        ids[Lh_i:] runs at positions [Lh_i, L_i). The pasts are gathered
        left-padded to the longest (gather_batch) and the suffixes
        left-padded to the longest, so the keys are [past pad | past |
        suffix pad | suffix] with the pads masked; each row's suffix KV is
        then written into its fresh blocks after the shared ones. One
        request at a time used to run one batch-1 forward each, which at
        concurrency 32 on shared-prefix serialized the whole admission.
        Every hit is already allocated (add() pins as it matches), so the
        gathered blocks cannot be evicted while this runs."""
        dev = self.m.device
        bs = self.block_size
        Lh = [len(b) * bs for _, _, b, _ in hits]
        suf = [ids[a:] for (_, ids, _, _), a in zip(hits, Lh)]
        P, S = max(Lh), max(len(x) for x in suf)
        keys, vals, pmask = self.store.gather_batch([b for _, _, b, _ in hits], Lh, P)
        cache = DynamicCache()
        for li in range(self.store.n_layers):
            cache.update(keys[li], vals[li], li)
        pad_id = self.m.tokenizer.pad_token_id or self.m.eos_id or 0
        input_ids, smask, pos = [], [], []
        for x, a in zip(suf, Lh):
            padn = S - len(x)
            input_ids.append([pad_id] * padn + x)
            smask.append([0] * padn + [1] * len(x))
            pos.append([0] * padn + list(range(a, a + len(x))))
        mask = torch.cat([pmask, torch.tensor(smask, device=dev)], dim=1)
        out = self.m.model(
            input_ids=torch.tensor(input_ids, device=dev),
            attention_mask=mask,
            position_ids=torch.tensor(pos, device=dev),
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.arange(P, P + S, device=dev),
            logits_to_keep=1,
        )
        rs = [r for r, _, _, _ in hits]
        first = _sample_batch(out.logits[:, -1, :], rs)
        self.m.sync()
        t = time.perf_counter()
        full = out.past_key_values
        n_l = self.store.n_layers
        sids = [sid for _, _, _, sid in hits]
        tables = [self.alloc.tables[sid] for sid in sids]
        self.store.write_batch(
            tables,
            [len(x) for x in suf],
            [full.layers[li].keys[:, :, P:, :] for li in range(n_l)],
            [full.layers[li].values[:, :, P:, :] for li in range(n_l)],
            starts=Lh,
        )
        for i, ((r, ids, _, sid), a) in enumerate(zip(hits, Lh)):
            self.alloc.register(sid, ids, len(ids))
            self.alloc.note(len(ids), a)
            r.cached_tokens = a
            self._admit_row(r, ids, sid, int(first[i]), t)

    @torch.no_grad()
    def _add_prefix_packed(self, hits):
        """_add_prefix with the suffixes end to end in one row. Rows whose
        cached blocks are the same share one copy of that past (on the
        shared-prefix workload every row does), so the past is gathered once
        per distinct prefix, not once per row, and nothing is padded."""
        dev = self.m.device
        bs = self.block_size
        Lh = [len(b) * bs for _, _, b, _ in hits]
        suf = [ids[a:] for (_, ids, _, _), a in zip(hits, Lh)]
        uniq: dict[tuple, int] = {}
        for _, _, b, _ in hits:
            uniq.setdefault(tuple(b), len(uniq))
        past_of = [uniq[tuple(b)] for _, _, b, _ in hits]
        tables = list(uniq)
        plen = [len(b) * bs for b in tables]
        keys, vals = self.store.gather_packed([list(b) for b in tables], plen)
        P = sum(plen)
        cache = DynamicCache()
        for li in range(self.store.n_layers):
            cache.update(keys[li], vals[li], li)
        segs = [len(x) for x in suf]
        T = sum(segs)
        offs = [sum(segs[:j]) for j in range(len(segs))]
        ids_cat = [tok for x in suf for tok in x]
        pos = [p for x, a in zip(suf, Lh) for p in range(a, a + len(x))]
        with self._packed_attention(segs, plen, past_of):
            out = self.m.model(
                input_ids=torch.tensor([ids_cat], device=dev),
                attention_mask=packed_mask(segs, plen, past_of, self.m.dtype, dev),
                position_ids=torch.tensor([pos], device=dev),
                past_key_values=cache,
                use_cache=True,
                cache_position=torch.arange(P, P + T, device=dev),
                logits_to_keep=torch.tensor(
                    [o + n - 1 for o, n in zip(offs, segs)], device=dev
                ),
            )
        rs = [r for r, _, _, _ in hits]
        first = _sample_batch(out.logits[0], rs)
        self.m.sync()
        t = time.perf_counter()
        full = out.past_key_values
        n_l = self.store.n_layers
        sids = [sid for _, _, _, sid in hits]
        self.store.write_batch(
            [self.alloc.tables[sid] for sid in sids],
            segs,
            [full.layers[li].keys[:, :, P:, :] for li in range(n_l)],
            [full.layers[li].values[:, :, P:, :] for li in range(n_l)],
            starts=Lh,
            offsets=offs,
        )
        for i, ((r, ids, _, sid), a) in enumerate(zip(hits, Lh)):
            self.alloc.register(sid, ids, len(ids))
            self.alloc.note(len(ids), a)
            r.cached_tokens = a
            self._admit_row(r, ids, sid, int(first[i]), t)

    def _packed_attention(self, segs, past, past_of):
        """The context a packed forward runs in: attention per prompt under
        NANOSERVE_PACKED_ATTN=per_prompt (server/packed_attention.py), else
        nothing, and the block-diagonal mask does the work."""
        if self.packed_attn != "per_prompt":
            return contextlib.nullcontext()
        plan = build_plan(segs, past, past_of, self.m.dtype, self.m.device)
        return per_prompt(self.m.model, plan)

    def _admit_row(
        self,
        r: Request,
        ids: list[int],
        sid: int,
        tok: int,
        t: float,
        lp: float | None = None,
    ):
        r.output_tokens.append(tok)
        if r.sampling.logprobs:
            r.output_logprobs.append(lp)
        r.first_token_time = t
        self.reqs.append(r)
        self.sids.append(sid)
        self.ids.append(ids)
        self.true_len.append(len(ids))
        self.last_tok.append(tok)
        self.active.append(True)
        if self.lora is not None:
            self.row_slots.append(self._new_slots.pop(id(r)))

    @torch.no_grad()
    def _add_batched(self, reqs: list[Request], enc: list[list[int]]):
        dev = self.m.device
        Lp = max(len(ids) for ids in enc)

        pad_id = self.m.tokenizer.pad_token_id or self.m.eos_id or 0
        input_ids, gmask, gpos = [], [], []
        for ids in enc:
            padn = Lp - len(ids)
            input_ids.append([pad_id] * padn + ids)
            gmask.append([0] * padn + [1] * len(ids))
            gpos.append([0] * padn + list(range(len(ids))))
        box = []  # the first tokens' log-probs, when a request asks (_sample_batch)
        gp = self._graph_prefill.run(enc) if self._graph_prefill is not None else None
        if gp is not None:
            # captured prefill: the batch left-padded to a length bucket
            _, last_logits, gk, gv = gp
            first = _sample_batch(last_logits, reqs, box)
        elif self.packed_prefill and len(reqs) > 1:
            # packed: the prompts end to end in one row, block-diagonal
            # causal mask, no padded rows for the GEMMs to run
            segs = [len(x) for x in enc]
            offs = [sum(segs[:j]) for j in range(len(segs))]
            with self._packed_attention(segs, [], []):
                out = self.m.model(
                    input_ids=torch.tensor([[t for x in enc for t in x]], device=dev),
                    attention_mask=packed_mask(segs, [], [], self.m.dtype, dev),
                    position_ids=torch.tensor(
                        [[p for x in enc for p in range(len(x))]], device=dev
                    ),
                    past_key_values=DynamicCache(),
                    use_cache=True,
                    logits_to_keep=torch.tensor(
                        [o + n - 1 for o, n in zip(offs, segs)], device=dev
                    ),
                )
            gcache = out.past_key_values
            first = _sample_batch(out.logits[0], reqs, box)
        elif self._graphed is not None and hasattr(self._graphed, "prefill"):
            # direct-stage prefill: hook-free layer calls, last-position
            # lm_head only. Same padded batch, same additive semantics the
            # stock path would build (causal, pad keys masked for everyone).
            km = torch.tensor(gmask, device=dev, dtype=torch.bool)
            q = torch.arange(Lp, device=dev)
            allow = (q[None, :] <= q[:, None])[None, :, :] & km[:, None, :]
            neg = torch.finfo(self.m.dtype).min
            mask_add = torch.where(allow, 0.0, neg).to(self.m.dtype)[:, None, :, :]
            last_logits, gcache = self._graphed.prefill(
                torch.tensor(input_ids, device=dev),
                mask_add,
                torch.tensor(gpos, device=dev),
            )
            first = _sample_batch(last_logits, reqs, box)
        else:
            out = self.m.model(
                input_ids=torch.tensor(input_ids, device=dev),
                attention_mask=torch.tensor(gmask, device=dev),
                position_ids=torch.tensor(gpos, device=dev),
                past_key_values=DynamicCache(),
                use_cache=True,
                # the first token needs the last position's logits only; the
                # LM head over every prompt position is 151,936 x hidden per
                # token on Qwen2.5 (results/ttft_prediction_t4.md)
                logits_to_keep=1,
            )
            gcache = out.past_key_values
            first = _sample_batch(out.logits[:, -1, :], reqs, box)
        if gp is None:
            gk = [gcache.layers[li].keys for li in range(self.store.n_layers)]
            gv = [gcache.layers[li].values for li in range(self.store.n_layers)]

        self.m.sync()
        t = time.perf_counter()
        lps = box[0].tolist() if box else None
        sids = []
        for r in reqs:
            sid = self._next_sid
            self._next_sid += 1
            self.alloc.add_seq(sid, r.prompt_len + r.sampling.max_tokens)
            sids.append(sid)
        # every row's prompt KV in one scatter per layer
        packed = gp is None and self.packed_prefill and len(reqs) > 1
        lens = [len(x) for x in enc]
        self.store.write_batch(
            [self.alloc.tables[sid] for sid in sids],
            lens,
            gk,
            gv,
            offsets=[sum(lens[:j]) for j in range(len(lens))] if packed else None,
        )
        for j, (r, ids, sid) in enumerate(zip(reqs, enc, sids)):
            L = len(ids)
            if self.prefix_cache:
                self.alloc.register(sid, ids, L)
                self.alloc.note(L, 0)
            self._admit_row(r, ids, sid, int(first[j]), t, lps and lps[j])

    def _ids_capture(self):
        from .tp_argmax import ids_mode

        return ids_mode(self.m.model)

    def ids_step_ok(self) -> bool:
        """This step may take the local argmax: it is on, and every row is
        greedy with no decoding constraint (a constraint masks the logits
        before the argmax, and sampling needs them all)."""
        return self.local_argmax and all(
            r.sampling.greedy and getattr(r, "constraint", None) is None
            for r in self.reqs
        )

    # --- one decode iteration ------------------------------------------
    @torch.no_grad()
    def step(self, ids: bool | None = None) -> list[int]:
        """One decode step. ids: take the local argmax (server/tp_argmax.py);
        None takes rank 0's decision on a worker (ids_from_lead) or decides
        from the rows (rank 0), and rank 0 sends its decision to the workers
        with the step."""
        if ids is None:
            ids = self.ids_from_lead
        if ids is None:
            ids = self.ids_step_ok()
        if self._tp is not None:
            self._tp.send(("step", list(self.last_tok), ids))
        if ids:
            from .tp_argmax import ids_mode

            self.ids_steps += 1
            with ids_mode(self.m.model):
                return self._step_fused() if self.fused else self._step_gather()
        if self.fused:
            return self._step_fused()
        return self._step_gather()

    @torch.no_grad()
    def _step_fused(self) -> list[int]:
        return self._finish_step(self.forward_async())

    def _last_to_dev(self, B, dev):
        """The step's token upload, through a pinned staging buffer. A
        pageable host-to-device copy blocks the HOST until it completes in
        stream order, so when the target device is mid-replay for another
        half-batch, a plain torch.tensor(..., device=dev) stalls the issuing
        thread for the whole replay (measured 27.7 ms in the interleaved
        engine). Pinned memory plus non_blocking makes the upload truly
        asynchronous."""
        if str(dev).startswith("cuda"):
            pin = getattr(self, "_last_pin", None)
            if pin is None or pin.shape[0] < B:
                pin = torch.empty(max(B, 16), 1, dtype=torch.long, pin_memory=True)
                self._last_pin = pin
            pin[:B, 0] = torch.tensor(self.last_tok, dtype=torch.long)
            return pin[:B].to(dev, non_blocking=True)
        return torch.tensor(self.last_tok, device=dev).unsqueeze(1)

    @torch.no_grad()
    def forward_async(self, last: torch.Tensor | None = None) -> torch.Tensor:
        """Issue the fused decode forward and return this step's last-token
        logits WITHOUT synchronizing. CUDA work is queued, not finished; the
        sync happens when the caller reads the logits (sampling). Splitting
        the step here is what lets a pipeline-sharded model interleave two
        half-batches: issue A, issue B (B's first stage overlaps A's second),
        then sample both. `last` [B] is this step's input tokens already on
        the device (the previous step's samples, see launch()); by default
        they are uploaded from last_tok."""
        from .kernels.paged_runtime import NanoPagedCache

        dev = self.m.device
        B = self.size
        bs = self.block_size
        T_max = max(self.true_len)
        if self._tables_t is None:
            self._rebuild_fused()
        tables_t, lens_t = self._tables_t, self._lens_t

        if self.lora is not None:
            # before a replay too: it writes the bank's fixed slot tensor
            self.lora.set_rows(self.row_slots)
        g = self._graphed
        if (
            g is not None
            and g.bucket_for(B) is not None
            and tables_t.shape[1] <= g.cap
            and T_max + 1 < g.cap * bs
        ):
            last = self._last_to_dev(B, dev) if last is None else last.view(B, 1)
            # every row on slot 0 (set_rows left no adapter rows): the
            # all-base recording, when the state captured one
            alt = (
                self.lora.rows is None
                if self.lora is not None
                else getattr(getattr(self.m.model, "lm_head", None), "ids", False)
            )
            logits = g.step(B, last, lens_t.unsqueeze(1), tables_t, lens_t, alt=alt)
            self.graph_steps += 1
            self.alt_steps += bool(alt)
            lens_t += 1
            for i in range(B):
                self.true_len[i] += 1
            return logits[:, -1, :]

        # each row's write slot for this step's token, no per-row python
        blk = tables_t.gather(1, (lens_t // bs).unsqueeze(1)).squeeze(1)
        slots = blk * bs + lens_t % bs

        cache = NanoPagedCache(self.store, tables_t, lens_t, slots, bs, max_len=T_max)
        last = self._last_to_dev(B, dev) if last is None else last.view(B, 1)
        pos = lens_t.unsqueeze(1)
        out = self.m.model(
            input_ids=last,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.tensor([T_max], device=dev),
        )
        lens_t += 1
        for i in range(B):
            self.true_len[i] += 1
        return out.logits[:, -1, :]

    @torch.no_grad()
    def graph_fill(self):
        """Phase one of a stage-graph step for the interleaved engine: all
        host-side prep and static fills, no replays. Returns (graphs, Bp, B)
        for the engine to chain replays across states, or None when the
        graphed path does not apply (the caller falls back to
        forward_async)."""
        g = self._graphed
        if g is None or not hasattr(g, "fill"):
            return None
        dev = self.m.device
        B = self.size
        bs = self.block_size
        T_max = max(self.true_len)
        if self._tables_t is None:
            self._rebuild_fused()
        tables_t, lens_t = self._tables_t, self._lens_t
        if not (
            g.bucket_for(B) is not None
            and tables_t.shape[1] <= g.cap
            and T_max + 1 < g.cap * bs
        ):
            return None
        last = self._last_to_dev(B, dev)
        Bp = g.fill(B, last, lens_t.unsqueeze(1), tables_t, lens_t)
        self.graph_steps += 1
        lens_t += 1
        for i in range(B):
            self.true_len[i] += 1
        return (g, Bp, B)

    # --- pipelined steps (engine overlap) --------------------------------
    def can_overlap(self) -> bool:
        """Whether step N+1 may be issued before step N's tokens reach the
        host: the fused single-device path, greedy unconstrained rows (the
        sample stays on the device), and no LoRA rows or tensor-parallel
        workers, which read host state per step. The prefix index is read
        only at admit and evict, which the engine runs with no step in
        flight. A row asking for sampling log-probs takes the plain step,
        which records them (launch does not)."""
        return (
            self.fused
            and self._tp is None
            and self.lora is None
            and all(
                r.sampling.greedy
                and getattr(r, "constraint", None) is None
                and not getattr(r.sampling, "logprobs", False)
                for r in self.reqs
            )
        )

    @torch.no_grad()
    def launch(self, prev: _Inflight | None = None) -> _Inflight:
        """Issue one decode step and its greedy sample without waiting for
        either. Input tokens come from `prev`'s samples on the device when
        given (no host round trip), else from last_tok. On CUDA the samples
        are copied to a pinned buffer behind an event, so retire() waits for
        this step only, not for a step issued after it."""
        logits = self.forward_async(last=prev.toks if prev is not None else None)
        toks = _sample_batch(logits, self.reqs)
        f = _Inflight(toks, self.size)
        if toks.is_cuda:
            pins = getattr(self, "_tok_pins", None)
            if pins is None or pins[0].shape[0] < f.B:
                n = max(f.B, 64)
                pins = [
                    torch.empty(n, dtype=torch.long, pin_memory=True) for _ in range(2)
                ]
                self._tok_pins, self._tok_flip = pins, 0
            buf = pins[self._tok_flip]
            self._tok_flip ^= 1
            buf[: f.B].copy_(toks, non_blocking=True)
            f.host = buf
            f.event = torch.cuda.Event()
            f.event.record()
        return f

    @torch.no_grad()
    def retire(self, f: _Inflight) -> tuple[list[int], list[int]]:
        """Read a launched step's tokens and append them. Returns (rows that
        got a token, rows that finished). Rows already inactive (finished at
        the step before, still in the batch because this step was issued
        before that was known) get nothing: their sample is discarded."""
        if f.event is not None:
            f.event.synchronize()
            toks = f.host[: f.B].tolist()
        else:
            self.m.sync()
            toks = f.toks.tolist()
        return self._take_tokens(toks)

    @torch.no_grad()
    def finish_async(self, logits: torch.Tensor) -> list[int]:
        """Sample and retire for a forward_async() issued earlier."""
        return self._finish_step(logits)

    @torch.no_grad()
    def _step_gather(self) -> list[int]:
        dev = self.m.device
        B = self.size
        T_max = max(self.true_len)
        bs = self.block_size

        tables = [self.alloc.tables[self.sids[i]] for i in range(B)]
        keys, vals, mask = self.store.gather_batch(tables, self.true_len, T_max)
        cache = DynamicCache()
        for li in range(self.store.n_layers):
            cache.update(keys[li], vals[li], li)

        if self.lora is not None:
            self.lora.set_rows(self.row_slots)
        last = torch.tensor(self.last_tok, device=dev).unsqueeze(1)
        pos = torch.tensor(self.true_len, device=dev).unsqueeze(1)
        full_mask = torch.cat(
            [mask, torch.ones(B, 1, device=dev, dtype=torch.long)], dim=1
        )
        out = self.m.model(
            input_ids=last,
            attention_mask=full_mask,
            position_ids=pos,
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.tensor([T_max], device=dev),
        )
        # scatter the just-appended token's KV back to each row's next slot.
        # Rows that already finished (not yet evicted by the caller) neither
        # write nor advance: their reservation ends at prompt + max_tokens,
        # and a write past it would index beyond the row's block table.
        new_cache = out.past_key_values
        act = [i for i in range(B) if self.active[i]]
        if act:
            slots = torch.tensor(
                [
                    tables[i][self.true_len[i] // bs] * bs + self.true_len[i] % bs
                    for i in act
                ],
                device=dev,
                dtype=torch.long,
            )
            rows = None if len(act) == B else torch.tensor(act, device=dev)
            k_last, v_last = [], []
            for li in range(self.store.n_layers):
                k = new_cache.layers[li].keys[:, :, -1, :]
                v = new_cache.layers[li].values[:, :, -1, :]
                if rows is not None:
                    k, v = k.index_select(0, rows), v.index_select(0, rows)
                k_last.append(k)
                v_last.append(v)
            self.store.write_tokens(slots, k_last, v_last)
        for i in act:
            self.true_len[i] += 1

        return self._finish_step(out.logits[:, -1, :])

    def _finish_step(self, logits) -> list[int]:
        """Sample the next token per row and retire whatever finished."""
        box = []  # the step's log-probs, when a request asks (_sample_batch)
        nxt = _sample_batch(logits, self.reqs, box)
        self.m.sync()
        return self._take_tokens(nxt.tolist(), box[0].tolist() if box else None)[1]

    def _take_tokens(
        self, toks: list[int], lps: list[float] | None = None
    ) -> tuple[list[int], list[int]]:
        t = time.perf_counter()
        got, finished = [], []
        for i, (r, tok) in enumerate(zip(self.reqs, toks)):
            if not self.active[i]:
                continue
            got.append(i)
            self.last_tok[i] = tok
            r.output_tokens.append(tok)
            if lps is not None and r.sampling.logprobs:
                r.output_logprobs.append(lps[i])
            done = r.num_output >= r.sampling.max_tokens or (
                not r.sampling.ignore_eos and tok == self.m.eos_id
            )
            if done:
                r.finish_time = t
                self.active[i] = False
                finished.append(i)
        return got, finished

    # --- eviction ------------------------------------------------------
    def evict(self, rows: list[int]):
        if self._tp is not None:
            self._tp.send(("evict", list(rows)))
        drop = set(rows)
        for i in rows:
            if self.prefix_cache:
                # index the full blocks holding prompt plus generated tokens
                # whose KV is written: true_len positions, of which the last
                # sampled token's is not yet written (one decode behind)
                # unless an overlapped step already wrote it; never more
                # positions than there are known tokens
                stored = min(
                    self.true_len[i], len(self.ids[i]) + len(self.reqs[i].output_tokens)
                )
                toks = (
                    self.ids[i]
                    + self.reqs[i].output_tokens[: stored - len(self.ids[i])]
                )
                self.alloc.register(self.sids[i], toks, stored)
            self.alloc.free_seq(self.sids[i])
            if self.lora is not None:
                self.lora.release(self.row_slots[i])
        keep = [i for i in range(self.size) if i not in drop]
        if self.lora is not None:
            self.row_slots = [self.row_slots[i] for i in keep]
        self.reqs = [self.reqs[i] for i in keep]
        self.sids = [self.sids[i] for i in keep]
        self.ids = [self.ids[i] for i in keep]
        self.true_len = [self.true_len[i] for i in keep]
        self.last_tok = [self.last_tok[i] for i in keep]
        self.active = [self.active[i] for i in keep]
        if self.fused:
            self._rebuild_fused()
