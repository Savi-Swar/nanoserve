"""Multi-LoRA serving: many adapters over one base model, mixed in one batch.

Every target projection (q/k/v/o by default) is wrapped once at startup by
LoRALinear. The adapters live in per-projection slot banks:

    A[slot]  [S + 1, R, in]     zero-padded to the bank's max rank R
    B[slot]  [S + 1, out, R]
    scale[slot]                 lora_alpha / r

Slot 0 is all zeros and means "no adapter", so a batch can mix base-model
rows with any number of adapters. Each forward reads one int per row (the
row's slot) and adds  scale * (x A[slot]^T) B[slot]^T  to the base output:
two batched matmuls over per-row gathered weights, the BGMV shape from
Punica / S-LoRA written in plain torch. A batch where every row is slot 0
skips the adapter math entirely.

The per-row gather (A[slot]^T and scale * B[slot]^T, made contiguous) is
cached on each projection and rebuilt only when the bank's epoch moves:
set_rows with a different slot list, or any load/unload. In decode a row
keeps its slot until a request joins or leaves, so a steady batch pays two
ops per projection per step (bmm, then baddbmm into the base output)
instead of seven. The cache costs batch x (in + out) x R values per
projection.

With kernel=True (NANOSERVE_LORA_KERNEL=1) a decode forward skips the
gathered copies: one launch per projection reads the bank by slot and adds
the delta in place (server/kernels/lora_delta.py), so neither a row
changing adapter nor a hot swap rebuilds anything. Prefill (more than one
position per row) keeps the two-matmul path.

CUDA graphs (engine paged_fused_graph): a captured decode step replays the
kernels it recorded, at the addresses it recorded, with no Python in
between. So the graphed engine calls make_static(max bucket): from then on
set_rows writes the row slots in place into one fixed tensor (rows past the
batch, a bucket's pad rows, get slot 0), and a decode forward of up to that
many rows always runs the adapter math, read by slot from that tensor:
either the delta kernel, or the gather and two matmuls redone every step.
Unless the kernel was chosen explicitly (kernel= or NANOSERVE_LORA_KERNEL,
"0" included), make_static turns it on: under graphs the two matmuls
regather every row's adapter each step, and on a T4 the kernel was 29.5%
faster there (docs/lora_graphs_t4.md), where eager the two are within
noise.
Neither the all-base shortcut nor the epoch cache can sit inside a
recording, since both are decided in Python. The packed banks and scale_t
are only ever written in place, so a replay after a hot swap reads the new
weights. The same code runs on CPU, where the tests check it against the
eager path; prefill stays eager.

Hot swap: load() and unload() only queue work; the engine thread applies it
at the start of its next forward (apply_pending), so the slot tensors never
change under a running forward. The slot banks of every projection with the
same width are slices of one packed tensor ([projections, S + 1, R, in] for
A, [projections, S + 1, out, R] for B), and load() stages an adapter's
weights on the host in that layout, on the caller's thread. Applying a load
is then one copy per packed tensor (three for q/k/v/o on Qwen2.5: one A
width, two B widths) and a free is one zeroing each, not four small writes
per projection. A slot is reused only after every request that was admitted
with the old adapter has finished (refcount), so an in-flight request never
sees its weights replaced.

Adapters are read in PEFT's format: adapter_config.json (r, lora_alpha,
target_modules) and adapter_model.safetensors with keys like
base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight.
"""

from __future__ import annotations

import json
import os
import re
import threading

import torch
from torch import nn

from .kernels.lora_delta import (
    cfg_from_env,
    env_enabled,
    lora_delta_,
    lora_qkv_delta_,
    qkv_cfg_from_env,
    quantize_int8,
)

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
_KEY = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.weight$")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, bank: LoRABank, key: tuple[int, str]):
        super().__init__()
        self.base = base
        self.bank = bank
        self.key = key
        # [S + 1, R, in] and [S + 1, out, R]: slices of the bank's packed
        # tensors, set by LoRABank._pack once every projection is wrapped
        self.A: torch.Tensor | None = None
        self.B: torch.Tensor | None = None
        # an int8 bank's per-rank scales, [S + 1, R] fp32 each; None on a
        # float bank (lora_delta.quantize_int8)
        self.As: torch.Tensor | None = None
        self.Bs: torch.Tensor | None = None
        self._epoch = -1
        self._aT: torch.Tensor | None = None  # [B, in, R]
        self._bT: torch.Tensor | None = None  # [B, R, out], scale folded in

    @property
    def weight(self):  # code that inspects q_proj.weight still works
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        bank = self.bank
        decode = x.dim() == 3 and x.shape[1] == 1
        st = bank.static_rows
        if st is not None and decode and x.shape[0] <= st.shape[0]:
            # graph-capturable decode: the same ops whatever the rows hold
            # (slot-0 rows add zero), slots read from the fixed tensor
            if bank._capture_base:
                # recording the all-base variant (LoRABank.base_capture)
                return y
            idx = st[: x.shape[0]]
            if bank.kernel:
                lora_delta_(
                    y[:, 0],
                    x[:, 0],
                    self.A,
                    self.B,
                    bank.scale_t,
                    idx,
                    bank.cfg,
                    self.As,
                    self.Bs,
                )
                return y
            aT, bT = self._gather(idx)
            return torch.baddbmm(y, torch.bmm(x, aT), bT)
        idx = bank.rows
        if idx is None:
            return y
        if bank.kernel and decode:
            # decode: one launch, the bank read by slot, added in place
            lora_delta_(
                y[:, 0],
                x[:, 0],
                self.A,
                self.B,
                bank.scale_t,
                idx,
                bank.cfg,
                self.As,
                self.Bs,
            )
            return y
        if self._epoch != bank.epoch:
            # per-row adapter weights gathered by slot, once per epoch
            self._aT, self._bT = self._gather(idx)
            self._epoch = bank.epoch
        # x [B, T, in] -> [B, T, R] -> += [B, T, out]
        return torch.baddbmm(y, torch.bmm(x, self._aT), self._bT)

    def _gather(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-row A^T [B, in, R] and scale * B^T [B, R, out] by slot. One
        function for the cached and the capturable path, so both do the
        same arithmetic. An int8 bank's rows are dequantized to the base
        weight's dtype first."""
        a, b = self.A.index_select(0, idx), self.B.index_select(0, idx)
        if self.As is not None:
            dt = self.base.weight.dtype
            a = (a.float() * self.As.index_select(0, idx)[:, :, None]).to(dt)
            b = (b.float() * self.Bs.index_select(0, idx)[:, None, :]).to(dt)
        s = self.bank.scale_t.index_select(0, idx).to(b.dtype)[:, None, None]
        aT = a.transpose(1, 2).contiguous()
        bT = (b * s).transpose(1, 2).contiguous()
        return aT, bT


class LoRAQKV(nn.Module):
    """q, k and v of one attention layer as decode_gemm's merged attention
    forward calls them (q, k, v = self.qkv_proj(x)): the three base GEMMs as
    the wrappers run them, then on the kernel's decode paths one launch for
    the three deltas (lora_qkv_delta_) instead of one per projection.
    Everything else (prefill, the two-matmul path, a batch with no adapter
    rows) is the three wrappers called in turn. Installed by
    LoRABank.set_qkv_fused."""

    def __init__(self, q: LoRALinear, k: LoRALinear, v: LoRALinear):
        super().__init__()
        # a tuple, so the wrappers stay registered under q_proj/k_proj/v_proj
        # only
        self.parts = (q, k, v)

    def forward(self, x):
        q, k, v = self.parts
        bank = q.bank
        decode = x.dim() == 3 and x.shape[1] == 1
        if bank.kernel and decode:
            st = bank.static_rows
            if st is not None and x.shape[0] <= st.shape[0]:
                # capturable: the same launch whatever the rows hold, none
                # while recording the all-base variant
                idx = None if bank._capture_base else st[: x.shape[0]]
            else:
                idx = bank.rows
                if idx is None:  # eager, every row on slot 0: base outputs
                    return q(x), k(x), v(x)
            ys = (q.base(x), k.base(x), v.base(x))
            if idx is not None:
                lora_qkv_delta_(
                    tuple(y[:, 0] for y in ys),
                    x[:, 0],
                    (q.A, k.A, v.A),
                    (q.B, k.B, v.B),
                    bank.scale_t,
                    idx,
                    bank.qkv_cfg,
                )
            return ys
        return q(x), k(x), v(x)


class LoRABank:
    def __init__(
        self,
        model: nn.Module,
        max_adapters: int = 64,
        max_rank: int = 16,
        targets: tuple[str, ...] = DEFAULT_TARGETS,
        kernel: bool | None = None,
        async_copy: bool = True,
        skip_idle: bool = True,
        pinned_sets: int = 2,
        quant: str | None = None,
    ):
        self.max_adapters = max_adapters
        # quant="int8": the slot banks hold A and B as int8 with per-rank
        # fp32 scales (lora_delta.quantize_int8), quantized when an adapter
        # is staged; half the bytes a decode step reads per adapter row.
        # Lossy: off by default (None keeps the base weights' dtype)
        if quant not in (None, "int8"):
            raise ValueError(f"quant must be None or 'int8', not {quant!r}")
        self.quant = quant
        # async_copy (CUDA only; on by default since docs/lora_swap_t4.md):
        # load() stages into pinned host buffers and apply_pending() copies on
        # a side stream, committing the slot once the copy's event has
        # completed, so the engine thread does not wait for the transfer.
        # The pinned buffers are allocated here, pinned_sets adapters' worth,
        # before any engine captures a CUDA graph: allocating pinned memory is
        # not allowed while a capture is running, and a server's load() runs
        # on its HTTP thread while the engine may be capturing a new bucket.
        # load() never allocates pinned memory; with the pool taken it stages
        # in pageable memory and that load copies synchronously.
        self.async_copy = bool(async_copy)
        self._inflight: list[tuple] = []  # (name, slot, scale, event, staged)
        self._pinned: dict[tuple, list] = {}  # group -> free pinned buffers
        self._copy_stream = None
        self.max_rank = max_rank
        self.targets = tuple(targets)
        # decode deltas through server/kernels/lora_delta.py; None reads
        # NANOSERVE_LORA_KERNEL. cfg (NANOSERVE_LORA_KERNEL_CFG) overrides
        # the kernel's block sizes.
        self.kernel = env_enabled() if kernel is None else bool(kernel)
        # chosen by the caller or the environment: make_static leaves it be
        self._kernel_chosen = (
            kernel is not None or "NANOSERVE_LORA_KERNEL" in os.environ
        )
        self.cfg: dict | None = cfg_from_env()
        # q/k/v deltas in one launch on the kernel's decode paths (LoRAQKV);
        # off by default, switched by set_qkv_fused
        # (its mixed-row gain did not hold in both run orders on the T4,
        # docs/lora_qkv_t4.md)
        self.qkv_fused = False
        self.qkv_cfg: dict | None = qkv_cfg_from_env()
        self._qkv: dict[int, LoRAQKV] = {}  # layer -> installed module
        # graphed decode: also capture, per bucket, a variant without any
        # adapter math, replayed for steps where every row is on slot 0
        # (server/kernels/graph_step.py, alt graphs; same memory pool). Read
        # when a state is built; on by default since docs/lora_qkv_t4.md
        self.skip_idle = bool(skip_idle)
        self._capture_base = False
        self.layers: dict[tuple[int, str], LoRALinear] = {}
        self._parents: dict[tuple[int, str], nn.Module] = {}
        # merged q/k/v or gate/up (server/decode_gemm.py) would run one GEMM
        # past the per-projection wrappers: split them back first
        from .decode_gemm import is_merged, unmerge_projections

        if is_merged(model):
            unmerge_projections(model)
        layers = model.model.layers
        for li, layer in enumerate(layers):
            for parent in (layer.self_attn, getattr(layer, "mlp", None)):
                if parent is None:
                    continue
                for name in self.targets:
                    lin = getattr(parent, name, None)
                    if isinstance(lin, nn.Linear):
                        wrapped = LoRALinear(lin, self, (li, name))
                        setattr(parent, name, wrapped)
                        self.layers[(li, name)] = wrapped
                        self._parents[(li, name)] = parent
        if not self.layers:
            raise ValueError(f"no target projections {self.targets} found")
        self._pack()
        first = next(iter(self.layers.values()))
        self.device = first.A.device
        self.scale = [0.0] * (max_adapters + 1)
        # written in place, so its address stays the one a kernel was given
        self.scale_t = torch.zeros(max_adapters + 1, device=self.device)
        self.slots: dict[str, int] = {}  # adapter name -> slot
        self.refs = [0] * (max_adapters + 1)
        self.draining: set[str] = set()
        self.rows: torch.Tensor | None = None
        self._row_slots: list[int] | None = None
        # graphed decode: the fixed-address slot tensor captured forwards
        # read (make_static); None on the eager engines
        self.static_rows: torch.Tensor | None = None
        # bumped whenever rows or slot contents change; LoRALinear caches its
        # gathered weights per epoch
        self.epoch = 0
        self._lock = threading.Lock()
        self._pending: list[tuple] = []
        self.loads = 0
        self.pinned_allocs = 0  # pinned buffers allocated (reserve_pinned)
        if self._pinning():
            self.reserve_pinned(pinned_sets)

    def reserve_pinned(self, sets: int) -> None:
        """Add `sets` adapters' worth of pinned host buffers to the pool.
        Call it outside any CUDA graph capture (the bank calls it when built);
        it is the only place the bank allocates pinned memory."""
        for _ in range(sets):
            for g, (t, _) in self._packs.items():
                buf = self._alloc_pinned((t.shape[0], *t.shape[2:]), t.dtype)
                self.pinned_allocs += 1
                with self._lock:
                    self._pinned.setdefault(g, []).append(buf)

    def _take_pinned(self) -> dict | None:
        """One free pinned buffer per packed group, or None when async copies
        are off or the pool lacks a buffer for any group (never allocates)."""
        if not self._pinning():
            return None
        with self._lock:
            if not all(self._pinned.get(g) for g in self._packs):
                return None
            return {g: self._pinned[g].pop() for g in self._packs}

    def _pack(self) -> None:
        """Allocate the slot banks: one tensor per (A or B, width, device,
        dtype), each projection's bank a slice of it. An int8 bank adds one
        fp32 scale tensor per A and B group ("As", "Bs": [L, S, R])."""
        S, R = self.max_adapters + 1, self.max_rank
        groups: dict[tuple, list[tuple[int, str]]] = {}
        for key, lin in self.layers.items():
            w = lin.base.weight
            dt = torch.int8 if self.quant else w.dtype
            for kind, width in (
                ("A", lin.base.in_features),
                ("B", lin.base.out_features),
            ):
                groups.setdefault((kind, width, w.device, dt), []).append(key)
                if self.quant:
                    groups.setdefault(
                        (kind + "s", width, w.device, torch.float32), []
                    ).append(key)
        # (kind, width, device, dtype) -> (packed tensor, its projections in order)
        self._packs: dict[tuple, tuple[torch.Tensor, list[tuple[int, str]]]] = {}
        for g, keys in groups.items():
            kind, width, dev, dt = g
            shape = {
                "A": (len(keys), S, R, width),
                "B": (len(keys), S, width, R),
            }.get(kind, (len(keys), S, R))
            t = torch.zeros(shape, device=dev, dtype=dt)
            self._packs[g] = (t, keys)
            for i, key in enumerate(keys):
                setattr(self.layers[key], kind, t[i])

    def slot_bytes(self) -> int:
        """Bytes one adapter slot holds across every packed tensor (weights,
        and an int8 bank's scales): what a decode row on that adapter reads
        through the delta kernel."""
        return sum(t[:, 0].numel() * t.element_size() for t, _ in self._packs.values())

    def _stage(self, parsed: dict) -> dict:
        """An adapter's weights on the host in the packed layout, zero-padded
        to the bank's rank: one tensor per packed tensor, ready for one copy
        each (any thread; touches no device)."""
        r, weights = parsed["r"], parsed["weights"]
        pinned = self._take_pinned()
        staged = {}
        # int8 bank: (A or B, width) -> (int8 weights, scales), quantized
        # once for the weight group and its scale group
        quantized: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
        try:
            for g, (t, keys) in self._packs.items():
                kind = g[0]
                j = 0 if kind[0] == "A" else 1
                if pinned is None:
                    buf = torch.zeros((t.shape[0], *t.shape[2:]), dtype=t.dtype)
                else:
                    buf = pinned[g].zero_()
                rows = [i for i, key in enumerate(keys) if key in weights]
                if rows:
                    # one stack and one cast for the whole group
                    w = torch.stack([weights[keys[i]][j] for i in rows])
                    if self.quant:
                        qk = (kind[0], g[1])
                        if qk not in quantized:
                            # A [n, r, K]: a scale per rank row over K;
                            # B [n, N, r]: a scale per rank column over N
                            quantized[qk] = quantize_int8(w, -1 if j == 0 else -2)
                        w = quantized[qk][1 if kind.endswith("s") else 0]
                    w = w.to(t.dtype)
                    if len(rows) == len(keys):
                        rows = slice(None)
                    if j == 0 or kind.endswith("s"):
                        buf[rows, :r] = w
                    else:
                        buf[rows, :, :r] = w
                staged[g] = buf
        except BaseException:
            if pinned is not None:  # an adapter that does not fit: set back
                with self._lock:
                    self._recycle({**pinned, "_pinned": True})
            raise
        if pinned is not None:
            staged["_pinned"] = True
        return staged

    def _pinning(self) -> bool:
        return self.async_copy and self.device.type == "cuda"

    def _alloc_pinned(self, shape, dtype) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, pin_memory=True)

    def _recycle(self, staged: dict) -> None:
        """Caller holds the lock: the copy from these buffers has completed."""
        if staged.get("_pinned"):
            for g, buf in staged.items():
                if g != "_pinned":
                    self._pinned.setdefault(g, []).append(buf)

    def _commit(self, name: str, slot: int, scale: float) -> None:
        """Caller holds the lock: the slot's weights are in place."""
        self._set_scale(slot, scale)
        self.draining.discard(name)
        self.slots[name] = slot
        self.loads += 1

    def _land(self, wait: str | None = None) -> bool:
        """Caller holds the lock: commit every async copy that has completed
        (and, if `wait` names one in flight, wait for that one first).
        True if any slot was committed."""
        done, left = [], []
        for item in self._inflight:
            name, _, _, ev, _ = item
            if name == wait:
                ev.synchronize()
            (done if ev.query() else left).append(item)
        self._inflight = left
        for name, slot, scale, _, staged in done:
            self._commit(name, slot, scale)
            self._recycle(staged)
        return bool(done)

    def detach(self) -> None:
        """Put the plain projections back (the no-LoRA baseline); the slot
        banks are kept, so attach() restores every loaded adapter."""
        self._unfuse_qkv()
        for key, lin in self.layers.items():
            setattr(self._parents[key], key[1], lin.base)
        self.rows = None
        self._row_slots = None
        self.epoch += 1

    def attach(self) -> None:
        for key, lin in self.layers.items():
            setattr(self._parents[key], key[1], lin)
        if self.qkv_fused:
            self._fuse_qkv()

    def set_qkv_fused(self, on: bool) -> int:
        """Route each attention layer's q/k/v through one LoRAQKV (on) or
        back through transformers' own forward (off). A layer is switched
        only when its q, k and v are all wrapped and nothing has replaced
        its forward on the instance. Returns the layers switched. Do it
        before a state captures its graphs: a recording keeps the kernels
        it saw."""
        if on and self.quant:
            raise ValueError("the fused q/k/v delta has no int8 path")
        self.qkv_fused = bool(on)
        if not on:
            self._unfuse_qkv()
            return 0
        n = self._fuse_qkv()
        if not n:
            raise ValueError("no attention layer with q, k and v all adapted")
        return n

    def _fuse_qkv(self) -> int:
        from .decode_gemm import _merged_class

        for li in sorted({k[0] for k in self.layers}):
            if li in self._qkv:
                continue
            parts = [self.layers.get((li, n)) for n in ("q_proj", "k_proj", "v_proj")]
            if any(p is None for p in parts):
                continue
            parent = self._parents[(li, "q_proj")]
            if "forward" in parent.__dict__ or hasattr(parent, "_ns_base"):
                continue  # a hook, a wrapper or a merge owns this forward
            m = LoRAQKV(*parts)
            parent.__class__ = _merged_class(type(parent), "attn")
            parent.qkv_proj = m
            self._qkv[li] = m
        return len(self._qkv)

    def _unfuse_qkv(self) -> None:
        for li in list(self._qkv):
            parent = self._parents[(li, "q_proj")]
            parent.__class__ = parent._ns_base
            delattr(parent, "qkv_proj")
            del self._qkv[li]

    def base_capture(self):
        """Context for recording the all-base graph variant: inside it the
        capturable decode paths add no delta (no launch at all)."""
        import contextlib

        @contextlib.contextmanager
        def ctx():
            self._capture_base = True
            try:
                yield
            finally:
                self._capture_base = False

        return ctx()

    # --- control plane (any thread) -----------------------------------
    def load(self, name: str, source) -> None:
        """Queue adapter `name` from a PEFT directory or a parsed dict
        {"r", "alpha", "weights": {(layer, proj): (A [r,in], B [out,r])}}."""
        parsed = read_peft(source) if isinstance(source, (str, os.PathLike)) else source
        if parsed["r"] > self.max_rank:
            raise ValueError(f"rank {parsed['r']} above the bank's {self.max_rank}")
        unknown = [k for k in parsed["weights"] if k not in self.layers]
        if unknown:
            raise ValueError(
                f"adapter targets modules the bank does not wrap: {unknown[:3]}"
            )
        staged = self._stage(parsed)  # host work, outside the lock
        with self._lock:
            taken = (
                set(self.slots.values())
                | {p[2] for p in self._pending if p[0] == "load"}
                | {p[1] for p in self._inflight}
            )
            free = [
                s
                for s in range(1, self.max_adapters + 1)
                if s not in taken and self.refs[s] == 0
            ]
            err = None
            if name in self.slots and name not in self.draining:
                err = ValueError(f"adapter {name!r} already loaded")
            elif not free:
                err = RuntimeError(f"all {self.max_adapters} adapter slots in use")
            if err is not None:
                self._recycle(staged)  # a refused load keeps the pool whole
                raise err
            scale = parsed["alpha"] / parsed["r"]
            self._pending.append(("load", name, free[0], staged, scale))

    def unload(self, name: str) -> None:
        """Queue `name`'s removal. Any name names() lists is accepted: loaded,
        still copying, or a load still queued (applied in order, so the load
        lands and is then removed)."""
        with self._lock:
            known = (
                name in self.slots
                or any(p[0] == name for p in self._inflight)
                or any(p[0] == "load" and p[1] == name for p in self._pending)
            )
            if not known:
                raise KeyError(name)
            self._pending.append(("unload", name))

    def names(self) -> list[str]:
        with self._lock:
            pend = [p[1] for p in self._pending if p[0] == "load"]
            pend += [p[0] for p in self._inflight]
            gone = {p[1] for p in self._pending if p[0] == "unload"}
            return sorted((set(self.slots) - self.draining - gone) | set(pend))

    # --- data plane (engine thread) -----------------------------------
    def apply_pending(self, wait: str | None = None) -> None:
        if self._inflight:
            with self._lock:
                if self._land(wait):
                    self.epoch += 1
        if not self._pending:
            return
        # The lock is held until every slot is recorded: load() picks a free
        # slot from slots and pending, and a load taken out of pending but not
        # yet in slots would be in neither (two names on one slot). Staging
        # happened in load(), but the copies here read pageable host memory,
        # so on CUDA each waits for its transfer, and load(), unload() and
        # names() wait for one adapter's weights to cross (not measured).
        with self._lock:
            work, self._pending = self._pending, []
            for item in work:
                if item[0] == "load":
                    _, name, slot, staged, scale = item
                    if staged.get("_pinned"):
                        self._copy_async(name, slot, scale, staged)
                        continue
                    for g, (t, _) in self._packs.items():
                        t[:, slot].copy_(staged[g])
                    self._commit(name, slot, scale)
                else:
                    name = item[1]
                    if any(p[0] == name for p in self._inflight):
                        # its load is still copying: unload once it lands
                        self._pending.append(item)
                        continue
                    slot = self.slots.get(name)
                    if slot is None:
                        continue
                    self.draining.add(name)
                    if self.refs[slot] == 0:
                        self._free(name)
            self.epoch += 1
            if wait is not None and any(p[0] == wait for p in self._inflight):
                if self._land(wait):  # a request names it: wait for its copy
                    self.epoch += 1

    def drain(self) -> None:
        """Engine thread: apply every queued change and wait for every copy
        in flight, so slots, names and the pinned pool are settled."""
        self.apply_pending()
        if self._inflight:
            with self._lock:
                for item in self._inflight:
                    item[3].synchronize()
                if self._land():
                    self.epoch += 1
        self.apply_pending()  # unloads held for loads that have now landed

    def _set_scale(self, slot: int, value: float) -> None:
        self.scale[slot] = value
        self.scale_t[slot] = value

    def _free(self, name: str) -> None:
        """Caller holds the lock (load() reads slots and refs under it)."""
        slot = self.slots.pop(name)
        self.draining.discard(name)
        for t, _ in self._packs.values():
            t[:, slot].zero_()
        self._set_scale(slot, 0.0)

    def _copy_async(self, name: str, slot: int, scale: float, staged: dict) -> None:
        """Caller holds the lock: copy a load's pinned buffers into its slot
        on the side stream. The stream first waits for the engine's stream,
        so an earlier zeroing of this slot (_free) lands before the copy; rows
        never name the slot until _land() commits it."""
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream(device=self.device)
        s = self._copy_stream
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for g, (t, _) in self._packs.items():
                t[:, slot].copy_(staged[g], non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(s)
        self._inflight.append((name, slot, scale, ev, staged))

    def has(self, name: str) -> bool:
        """Engine thread: is `name` loaded and accepting new requests? A load
        still copying is waited for, so a request may name it at once."""
        self.apply_pending(wait=name)
        return name in self.slots and name not in self.draining

    def acquire(self, name: str | None) -> int:
        """Slot for a newly admitted request (0 = base model)."""
        if not name:
            return 0
        self.apply_pending(wait=name)
        if name not in self.slots or name in self.draining:
            raise KeyError(f"adapter {name!r} not loaded")
        with self._lock:
            slot = self.slots[name]
            self.refs[slot] += 1
        return slot

    def release(self, slot: int) -> None:
        if slot == 0:
            return
        with self._lock:
            self.refs[slot] -= 1
            if self.refs[slot] == 0:
                for name, s in list(self.slots.items()):
                    if s == slot and name in self.draining:
                        self._free(name)
                        self.epoch += 1

    def set_rows(self, slots: list[int]) -> None:
        """Slots of the rows in the next forward, in batch order."""
        self.apply_pending()
        slots = list(slots)
        bad = [s for s in slots if not 0 <= s <= self.max_adapters]
        if bad:
            # the delta kernel indexes the bank by these without a bound check
            raise ValueError(f"slots outside 0..{self.max_adapters}: {bad[:3]}")
        if slots == self._row_slots:
            return  # same rows as the last forward: keep the cached gathers
        self._row_slots = slots
        self.epoch += 1
        st = self.static_rows
        if st is not None and len(slots) <= st.shape[0]:
            # in place, so a captured graph reads this step's slots; the rows
            # past the batch (a bucket's pad rows) on slot 0, the zero adapter
            pad = [0] * (st.shape[0] - len(slots))
            st.copy_(torch.tensor(slots + pad, dtype=torch.long))
            self.rows = st[: len(slots)] if any(slots) else None
        elif not any(slots):
            self.rows = None
        else:
            self.rows = torch.tensor(slots, device=self.device, dtype=torch.long)

    def make_static(self, max_rows: int) -> None:
        """Switch decode forwards of up to max_rows rows to the capturable
        path (module docstring): allocate the fixed slot tensor once, before
        any capture. Wider batches (and prefill) keep the eager path."""
        if self.static_rows is None or self.static_rows.shape[0] < max_rows:
            self.static_rows = torch.zeros(
                max_rows, dtype=torch.long, device=self.device
            )
        self._row_slots = None  # the next set_rows writes the new tensor
        if not self._kernel_chosen:
            # the graphed default: the kernel (module docstring)
            self.kernel = True


def read_peft(path) -> dict:
    """PEFT adapter directory -> {"r", "alpha", "weights"}."""
    from safetensors.torch import load_file

    with open(os.path.join(path, "adapter_config.json")) as f:
        cfg = json.load(f)
    st = os.path.join(path, "adapter_model.safetensors")
    raw = load_file(st)
    pairs: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    for k, v in raw.items():
        m = _KEY.search(k)
        if m:
            pairs.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = v
    weights = {k: (d["A"], d["B"]) for k, d in pairs.items() if "A" in d and "B" in d}
    if not weights:
        raise ValueError(f"no lora_A/lora_B pairs in {st}")
    r = int(cfg["r"])
    return {"r": r, "alpha": float(cfg.get("lora_alpha", r)), "weights": weights}


def write_peft(path, parsed: dict, targets=DEFAULT_TARGETS) -> None:
    """Inverse of read_peft (tests and the synthetic-adapter study)."""
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    out = {}
    for (li, proj), (A, B) in parsed["weights"].items():
        group = "mlp" if proj in ("gate_proj", "up_proj", "down_proj") else "self_attn"
        pre = f"base_model.model.model.layers.{li}.{group}.{proj}"
        out[f"{pre}.lora_A.weight"] = A.contiguous()
        out[f"{pre}.lora_B.weight"] = B.contiguous()
    save_file(out, os.path.join(path, "adapter_model.safetensors"))
    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        json.dump(
            {
                "r": parsed["r"],
                "lora_alpha": parsed["alpha"],
                "target_modules": sorted({p for _, p in parsed["weights"]}),
                "peft_type": "LORA",
            },
            f,
        )


def random_adapter(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    seed: int = 0,
    targets=DEFAULT_TARGETS,
    std: float = 0.05,
) -> dict:
    """A synthetic adapter shaped for `model` (B nonzero, unlike a freshly
    initialized PEFT adapter, so it actually changes outputs)."""
    g = torch.Generator().manual_seed(seed)
    weights = {}
    for li, layer in enumerate(model.model.layers):
        for parent in (layer.self_attn, getattr(layer, "mlp", None)):
            if parent is None:
                continue
            for name in targets:
                lin = getattr(parent, name, None)
                base = lin.base if isinstance(lin, LoRALinear) else lin
                if isinstance(base, nn.Linear):
                    A = torch.randn(r, base.in_features, generator=g) * std
                    B = torch.randn(base.out_features, r, generator=g) * std
                    weights[(li, name)] = (A, B)
    return {"r": r, "alpha": alpha, "weights": weights}


def merged_state(model: nn.Module, parsed: dict) -> dict[str, torch.Tensor]:
    """The base weights with one adapter merged in (W + scale * B @ A): the
    reference a LoRA row must reproduce."""
    scale = parsed["alpha"] / parsed["r"]
    sd = {}
    for (li, proj), (A, B) in parsed["weights"].items():
        layer = model.model.layers[li]
        parent = (
            layer.mlp
            if proj in ("gate_proj", "up_proj", "down_proj")
            else layer.self_attn
        )
        lin = getattr(parent, proj)
        base = lin.base if isinstance(lin, LoRALinear) else lin
        W = base.weight.detach().float() + scale * (B.float() @ A.float())
        sd[(li, proj)] = W.to(base.weight.dtype)
    return sd
