"""CUDA-graph capture of the fused decode step.

At small batches the step is dominated not by GPU work but by launching it:
a 24-layer decode is ~200 kernel launches, each a few microseconds of CPU
that the GPU spends idle. A CUDA graph records the whole step once and
replays it as one launch.

What makes the fused path capturable:

- The paged kernel's loop bound is loaded from the lens tensor on device, so
  a replayed graph scans each row's true current length. Nothing about
  sequence growth is baked into the recording.
- All inputs live in static buffers (tokens, positions, tables, lens,
  slots); each step copies the batch's state in, replays, and reads logits
  from the static output the capture produced.
- Buckets by batch size only (never by length): one graph per bucket, rows
  padded up to the bucket with a scratch sequence whose writes land in a
  reserved scratch block and whose outputs are ignored.
- Split-K is pinned to 1 during capture: the split variant sizes its chunks
  from a host value at launch, which a recording would fossilize. The
  non-split kernel is exact at every length; splits only ever bought
  occupancy, and at graphed batch sizes the launch overhead they fought is
  gone anyway.

Capture happens at engine construction (after the attention switch and the
JIT warmup), never inside a request.

compile_layers=True (engine paged_fused_graph_compiled) captures the step
over inductor-compiled decoder layers instead of eager ones. Dynamo breaks
each layer's graph at the paged attention call (a custom kernel plus a cache
object), so what it compiles is the work between the GEMMs: RMSNorm,
rotary, the residual adds and SiLU-times-up, each chain fused into a few
Triton kernels. The compiled layers are swapped in only for the capture;
prefill and every eager path keep the plain modules, and after capture the
graphs hold the fused kernels, so replay pays nothing for dynamo.
emulate_precision_casts keeps fp16 intermediates rounded where eager
rounds them, which is what lets the fused step stay token-exact.
"""

from __future__ import annotations

import contextlib

import torch

from . import paged_attention_triton as pat
from .paged_runtime import NanoPagedCache


class GraphedDecode:
    """Owns the static buffers and one captured graph per batch bucket."""

    def __init__(
        self,
        model,
        store,
        block_size: int,
        buckets: list[int],
        table_cap: int,
        scratch_block: int,
        compile_layers: bool = False,
        verify_attn: bool = False,
        before_capture=None,
        alt_capture=None,
    ):
        self.m = model
        # speculative verify (kernels/verify_attention_triton.py): the graphs
        # also take each row's draft-segment count, so attention reads a
        # segment's KV once for all its virtual rows
        self.verify_attn = verify_attn
        self.compiled = compile_layers
        self.store = store
        self.bs = block_size
        self.buckets = sorted(buckets)
        self.cap = table_cap
        self.scratch_block = scratch_block
        dev = next(model.parameters()).device
        Bm = self.buckets[-1]

        # static inputs, shared across buckets (bucket graphs use [:Bp] views)
        self.tok = torch.zeros(Bm, 1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(Bm, 1, dtype=torch.long, device=dev)
        self.tables = torch.full(
            (Bm, table_cap), scratch_block, dtype=torch.long, device=dev
        )
        self.lens = torch.ones(Bm, dtype=torch.long, device=dev)
        self.slots = torch.zeros(Bm, dtype=torch.long, device=dev)
        self.seg = torch.ones(Bm, dtype=torch.long, device=dev)
        self.cpos = torch.zeros(1, dtype=torch.long, device=dev)
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.out: dict[int, torch.Tensor] = {}
        # alt_capture (a callable returning a context manager): each bucket
        # is recorded a second time inside it, and step(alt=True) replays
        # that recording instead. The LoRA bank's base_capture uses it for a
        # variant with no adapter math, for steps where every row is on
        # the zero adapter. Same pool and static buffers as the main graphs
        self.alt: dict[int, torch.cuda.CUDAGraph] = {}
        self.alt_out: dict[int, torch.Tensor] = {}
        self.alt_capture = alt_capture
        self._pool = None
        self.alt_steps = 0  # replays of an alt recording

        prev_force = pat.FORCE_NUM_SPLITS
        pat.FORCE_NUM_SPLITS = 1
        prev_mask = self._register_no_mask()
        try:
            with compiled_layers(model) if compile_layers else contextlib.nullcontext():
                for Bp in self.buckets:
                    # a caller that records buckets with different kernels
                    # (spec_draft.GraphedDrafter: the fused launch for one
                    # row, not for a row's virtual rows) switches here
                    if before_capture is not None:
                        before_capture(Bp)
                    self._capture(Bp)
                    if alt_capture is not None:
                        with alt_capture():
                            self._capture(Bp, alt=True)
        finally:
            pat.FORCE_NUM_SPLITS = prev_force
            self._register_mask(prev_mask)

    @staticmethod
    def _register_no_mask():
        """The transformers mask builder allocates a device scalar with
        torch.tensor(0.0, device=...), a host-to-device copy that CUDA
        forbids mid-capture. The fused decode ignores the mask anyway (the
        kernel bounds itself by each row's length), so during capture the
        mask interface for our attention name returns None. Restored after,
        because the prefill fallback path does use masks."""
        try:
            from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        except ImportError:
            return None
        prev = ALL_MASK_ATTENTION_FUNCTIONS[pat.ATTN_NAME]
        GraphedDecode._register_mask(lambda *a, **k: None)
        return prev

    @staticmethod
    def _register_mask(fn):
        if fn is None:
            return
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        try:
            ALL_MASK_ATTENTION_FUNCTIONS.register(pat.ATTN_NAME, fn)
        except Exception:
            try:
                ALL_MASK_ATTENTION_FUNCTIONS[pat.ATTN_NAME] = fn
            except Exception:
                ALL_MASK_ATTENTION_FUNCTIONS._global_mapping[pat.ATTN_NAME] = fn

    def _forward(self, Bp: int):
        # slot arithmetic is recorded too, so replays recompute it from the
        # current tables/lens contents
        lens = self.lens[:Bp]
        blk = self.tables[:Bp].gather(1, (lens // self.bs).unsqueeze(1)).squeeze(1)
        self.slots[:Bp].copy_(blk * self.bs + lens % self.bs)
        cache = NanoPagedCache(
            self.store,
            self.tables[:Bp],
            lens,
            self.slots[:Bp],
            self.bs,
            max_len=self.cap * self.bs - 1,
            seg_cnt=self.seg[:Bp] if self.verify_attn else None,
        )
        out = self.m(
            input_ids=self.tok[:Bp],
            position_ids=self.pos[:Bp],
            past_key_values=cache,
            use_cache=True,
            cache_position=self.cpos,
        )
        return out.logits

    @torch.no_grad()
    def _capture(self, Bp: int, alt: bool = False):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._forward(Bp)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        kw = {"pool": self._pool} if self._pool is not None else {}
        with torch.cuda.graph(g, **kw):
            out = self._forward(Bp)
        if self._pool is None:
            self._pool = g.pool()
        (self.alt_out if alt else self.out)[Bp] = out
        (self.alt if alt else self.graphs)[Bp] = g

    def bucket_for(self, B: int) -> int | None:
        for b in self.buckets:
            if b >= B:
                return b
        return None

    @torch.no_grad()
    def step(
        self, B: int, tok, pos, tables, lens, seg=None, alt: bool = False
    ) -> torch.Tensor:
        """Copy the live batch into the static buffers, replay, return
        logits[:B]. tables is [B, w] with w <= table_cap. Pad rows B..Bp-1
        are reset to the scratch sequence on every step: a pad row writes its
        KV at slot tables[row][lens // bs], and a row that held a live
        sequence in an earlier step would otherwise still point into that
        sequence's blocks (or into blocks since freed and handed to another
        one) and overwrite its KV at position 1."""
        Bp = self.bucket_for(B)
        self.tok[:B].copy_(tok)
        self.pos[:B].copy_(pos)
        self.tables[:B, : tables.shape[1]].copy_(tables)
        self.lens[:B].copy_(lens)
        if self.verify_attn:
            # pad rows stay their own one-row segments (filled with 1 at init
            # and below); a plain step without counts is one row per segment
            if seg is not None:
                self.seg[:B].copy_(seg)
            else:
                self.seg[:B].fill_(1)
        if Bp > B:
            self.lens[B:Bp].fill_(1)
            self.tables[B:Bp].fill_(self.scratch_block)
            if self.verify_attn:
                self.seg[B:Bp].fill_(1)
        if alt and Bp in self.alt:
            self.alt[Bp].replay()
            self.alt_steps += 1
            return self.alt_out[Bp][:B]
        self.graphs[Bp].replay()
        return self.out[Bp][:B]


def _decoder_layers(model) -> list:
    inner = getattr(model, "model", model)
    return list(getattr(inner, "layers", []))


# what compiled_layers hands torch.compile; the CPU recompile test sets
# "eager", which keeps dynamo's guards and recompiles but skips inductor
COMPILE_BACKEND = "inductor"
# while the layers are compiled, each attention module's int layer_idx is a
# 0-d CPU tensor, so dynamo does not guard on it (False: the old int, kept
# for the test that counts the per-layer recompiles it caused)
TENSOR_LAYER_INDEX = True


def _indexed_modules(layers) -> list:
    """The modules under the decoder layers that carry an int layer_idx (the
    attention modules, which pass it to the cache's update)."""
    return [
        m
        for layer in layers
        for m in layer.modules()
        if type(getattr(m, "layer_idx", None)) is int
    ]


@contextlib.contextmanager
def compiled_layers(model):
    """Swap each decoder layer's forward and the final norm's for
    torch.compile'd versions for the duration of the block, then restore the
    plain ones. The layers share one code object, and with inbuilt nn.Module
    inlining (torch >= 2.5) their parameters are graph inputs, so all of them
    can reuse one compiled graph per input shape. One int still differs per
    layer: the attention's layer_idx, which dynamo guards as a constant, so
    each layer used to take its own cache entry (layers x buckets entries,
    past the limit of 64 at 28 layers and 9 buckets: the rest ran eager).
    For the block each layer_idx is a 0-d CPU tensor instead (a graph input,
    no value guard) and the cache reads it outside dynamo
    (NanoPagedCache.update, fused_rope_attention._paged_block). The recompile
    limit is raised for the block because each graph bucket is a new batch
    size."""
    import torch._dynamo
    import torch._inductor.config as icfg

    layers = _decoder_layers(model)
    mods = list(layers)
    norm = getattr(getattr(model, "model", model), "norm", None)
    if norm is not None:
        mods.append(norm)
    prev = (
        torch._dynamo.config.cache_size_limit,
        getattr(icfg, "emulate_precision_casts", None),
    )
    torch._dynamo.config.cache_size_limit = max(prev[0], 64)
    if prev[1] is not None:
        icfg.emulate_precision_casts = True
    indexed = _indexed_modules(layers) if TENSOR_LAYER_INDEX else []
    try:
        for m in indexed:
            m.layer_idx = torch.tensor(m.layer_idx, device="cpu")
        for mod in mods:
            mod.forward = torch.compile(
                mod.forward, dynamic=False, backend=COMPILE_BACKEND
            )
        yield mods
    finally:
        for mod in mods:
            mod.__dict__.pop("forward", None)
        for m in indexed:
            if isinstance(m.layer_idx, torch.Tensor):
                m.layer_idx = int(m.layer_idx)
        torch._dynamo.config.cache_size_limit = prev[0]
        if prev[1] is not None:
            icfg.emulate_precision_casts = prev[1]
