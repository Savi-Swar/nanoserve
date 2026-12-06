"""Per-stage CUDA graphs for a pipeline-sharded model.

The sharded decode step measured 52.3 ms of python issue against 73.6 ms
end to end: walking the hooked layers through transformers costs more CPU
than the GPUs spend computing, which is why no interleaving schedule could
fill the pipeline bubble. This removes the python the same way the
single-GPU step did, except a CUDA graph cannot span devices, so the step
becomes two graphs and one handoff:

    replay stage0 (gpu0: embeddings, rotary, layers up to the cut)
    copy hidden states + rotary cos/sin across the cut     (3 small copies)
    replay stage1 (gpu1: remaining layers, norm, lm_head)

Capture-time python calls the decoder layers directly, bypassing the
transformers model forward entirely (no mask builder, no hook bookkeeping in
the hot path afterward). Each stage owns static buffers on its device and
its own NanoPagedCache view over the shared pool, so nothing inside either
capture touches the other GPU. Slot arithmetic is recorded per stage from
that device's own static tables/lens, exactly like the single-GPU capture.

Same external contract as GraphedDecode (bucket_for / cap / step), so the
fused state's graphed branch works unchanged.
"""

from __future__ import annotations

import inspect

import torch

from . import paged_attention_triton as pat
from .paged_runtime import NanoPagedCache


def _layer_call(layer, h, pos, cache, cpos, cos_sin, mask=None):
    # transformers has renamed the cache kwarg across 5.x minors; resolve
    # against the layer's real signature so the cache is never silently
    # dropped (capture-time python only, costs nothing at serve time)
    params = inspect.signature(type(layer).forward).parameters
    kw = {
        "attention_mask": mask,
        "position_ids": pos,
        "use_cache": True,
        "cache_position": cpos,
        "position_embeddings": cos_sin,
    }
    kw = {
        k: v
        for k, v in kw.items()
        if k in params or any(p.kind == p.VAR_KEYWORD for p in params.values())
    }
    if "past_key_value" in params:
        kw["past_key_value"] = cache
    elif "past_key_values" in params:
        kw["past_key_values"] = cache
    else:
        assert any(p.kind == p.VAR_KEYWORD for p in params.values()), (
            "decoder layer accepts no cache kwarg"
        )
        kw["past_key_values"] = cache
    out = layer(h, **kw)
    return out[0] if isinstance(out, tuple) else out


class StagePipelineGraphs:
    """One captured graph per (stage, batch bucket) for a two-stage split."""

    def __init__(
        self,
        runner,
        store,
        block_size: int,
        buckets: list[int],
        table_cap: int,
        scratch_block: int,
    ):
        model = runner.model
        self.store = store
        self.bs = block_size
        self.buckets = sorted(buckets)
        self.cap = table_cap
        self.scratch_block = scratch_block

        core = model.model
        self.embed = core.embed_tokens
        self.rotary = core.rotary_emb
        self.norm = core.norm
        self.head = model.lm_head
        layers = list(core.layers)
        devs = [runner.layer_device(i) for i in range(len(layers))]
        cut = next(i for i, d in enumerate(devs) if str(d) != str(devs[0]))
        self.d0, self.d1 = devs[0], devs[cut]
        self.layers0, self.layers1 = layers[:cut], layers[cut:]

        Bm = self.buckets[-1]
        H = model.config.hidden_size
        rd = getattr(model.config, "head_dim", H // model.config.num_attention_heads)

        def statics(dev):
            return {
                "tok": torch.zeros(Bm, 1, dtype=torch.long, device=dev),
                "pos": torch.zeros(Bm, 1, dtype=torch.long, device=dev),
                "tables": torch.full(
                    (Bm, table_cap), scratch_block, dtype=torch.long, device=dev
                ),
                "lens": torch.ones(Bm, dtype=torch.long, device=dev),
                "slots": torch.zeros(Bm, dtype=torch.long, device=dev),
                "cpos": torch.zeros(1, dtype=torch.long, device=dev),
            }

        self.s0 = statics(self.d0)
        self.s1 = statics(self.d1)
        dt = next(model.parameters()).dtype
        self.dt = dt
        # rotary runs EAGERLY each step, outside the graphs: under an
        # accelerate device map the module's forward routes through a
        # dynamo-compiled wrapper, and capturing that bakes the positions
        # into the recording (measured: replayed cos identical for pos 3 and
        # pos 9). Both stages read these static tables instead.
        self.cos0 = torch.zeros(Bm, 1, rd, dtype=dt, device=self.d0)
        self.sin0 = torch.zeros(Bm, 1, rd, dtype=dt, device=self.d0)
        self._rope_x = torch.zeros(1, 1, dtype=dt, device=self.d0)
        # the handoff buffers: hidden states and rotary tables on stage 1
        self.hid1 = torch.zeros(Bm, 1, H, dtype=dt, device=self.d1)
        self.cos1 = torch.zeros(Bm, 1, rd, dtype=dt, device=self.d1)
        self.sin1 = torch.zeros(Bm, 1, rd, dtype=dt, device=self.d1)

        self.g0: dict[int, torch.cuda.CUDAGraph] = {}
        self.g1: dict[int, torch.cuda.CUDAGraph] = {}
        self.out0: dict[int, tuple] = {}
        self.out1: dict[int, torch.Tensor] = {}
        self._pool0 = self._pool1 = None

        # accelerate's dispatch leaves some non-persistent buffers on the
        # cpu (the rotary inv_freq, notably); eager code pays a silent tiny
        # H2D copy per call, but a pageable H2D inside capture is illegal
        # (cudaErrorStreamCaptureImplicit). Pin every stage module's stray
        # tensors to its own device; a no-op for everything already placed.
        for mod in (self.embed, self.rotary):
            mod.to(self.d0)
        for mod in (self.norm, self.head):
            mod.to(self.d1)
        for layer in self.layers0:
            layer.to(self.d0)
        for layer in self.layers1:
            layer.to(self.d1)

        prev_force = pat.FORCE_NUM_SPLITS
        pat.FORCE_NUM_SPLITS = 1
        saved_hooks = self._strip_hooks()
        try:
            for Bp in self.buckets:
                self._capture(Bp)
        finally:
            pat.FORCE_NUM_SPLITS = prev_force
            self._restore_hooks(saved_hooks)

    def _stage_modules(self):
        return [
            self.embed,
            self.rotary,
            self.norm,
            self.head,
            *self.layers0,
            *self.layers1,
        ]

    def _strip_hooks(self):
        """accelerate's device hooks poison capture: their send_to_device
        creates a dependency on uncaptured work even for same-device inputs
        (cudaErrorStreamCaptureIsolation). The stage forwards manage devices
        explicitly and a replay never runs hooks, so detach them for the
        captures and put them back for the eager paths (prefill, fallback,
        the hf-generate exactness check)."""
        try:
            from accelerate.hooks import remove_hook_from_module
        except ImportError:
            return []
        saved = []
        for root in self._stage_modules():
            for m in root.modules():
                hook = getattr(m, "_hf_hook", None)
                if hook is not None:
                    saved.append((m, hook))
                    remove_hook_from_module(m)
        return saved

    @staticmethod
    def _restore_hooks(saved):
        if not saved:
            return
        from accelerate.hooks import add_hook_to_module

        for m, hook in saved:
            add_hook_to_module(m, hook)

    # --- capture-time forwards (python here, never at serve time) --------
    def _slots_of(self, s, Bp):
        lens = s["lens"][:Bp]
        blk = s["tables"][:Bp].gather(1, (lens // self.bs).unsqueeze(1)).squeeze(1)
        s["slots"][:Bp].copy_(blk * self.bs + lens % self.bs)
        return lens

    def _cache_of(self, s, Bp, lens):
        return NanoPagedCache(
            self.store,
            s["tables"][:Bp],
            lens,
            s["slots"][:Bp],
            self.bs,
            max_len=self.cap * self.bs - 1,
        )

    def _fwd0(self, Bp):
        s = self.s0
        lens = self._slots_of(s, Bp)
        cache = self._cache_of(s, Bp, lens)
        h = self.embed(s["tok"][:Bp])
        cs = (self.cos0[:Bp], self.sin0[:Bp])
        for layer in self.layers0:
            h = _layer_call(layer, h, s["pos"][:Bp], cache, s["cpos"], cs)
        return h

    def _fwd1(self, Bp):
        s = self.s1
        lens = self._slots_of(s, Bp)
        cache = self._cache_of(s, Bp, lens)
        h = self.hid1[:Bp]
        cs = (self.cos1[:Bp], self.sin1[:Bp])
        for layer in self.layers1:
            h = _layer_call(layer, h, s["pos"][:Bp], cache, s["cpos"], cs)
        return self.head(self.norm(h))

    def _stream_of(self, dev):
        # one long-lived stream per device, used for BOTH warmup and capture:
        # cublas allocates its workspace lazily per stream, and that
        # allocation inside a capture is an unsupported operation. Warming on
        # the same stream the graph records on puts the workspace in place
        # before capture begins.
        key = str(dev)
        if not hasattr(self, "_streams"):
            self._streams = {}
        if key not in self._streams:
            self._streams[key] = torch.cuda.Stream(dev)
        return self._streams[key]

    @torch.no_grad()
    def _capture(self, Bp):
        for dev, fwd, graphs, outs, pool_attr in (
            (self.d0, self._fwd0, self.g0, self.out0, "_pool0"),
            (self.d1, self._fwd1, self.g1, self.out1, "_pool1"),
        ):
            with torch.cuda.device(dev):
                torch.cuda.synchronize(dev)
                st = self._stream_of(dev)
                st.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(st):
                    for _ in range(2):
                        fwd(Bp)
                torch.cuda.synchronize(dev)
                g = torch.cuda.CUDAGraph()
                pool = getattr(self, pool_attr)
                kw = {"pool": pool} if pool is not None else {}
                with torch.cuda.graph(g, stream=st, **kw):
                    outs[Bp] = fwd(Bp)
                if pool is None:
                    setattr(self, pool_attr, g.pool())
                graphs[Bp] = g

    # --- direct-stage prefill (eager, hook-free) --------------------------
    @torch.no_grad()
    def prefill(self, input_ids, mask_add, pos):
        """Run a padded prompt batch through the stages directly: no hooks,
        no dynamo wrapper, no mask builder, and lm_head over the LAST
        position only (the stock path pays the full-vocab matmul at every
        prompt position). Returns (last-position logits, a DynamicCache
        whose per-layer K/V the caller scatters into the pool exactly as it
        did for the stock prefill). This is the fifth bottleneck's fix: at
        7B the hooked eager prefill cost as much as all decoding."""
        from transformers import DynamicCache

        saved = self._strip_hooks()
        try:
            L = input_ids.shape[1]
            ids0 = input_ids.to(self.d0)
            pos0 = pos.to(self.d0)
            h = self.embed(ids0)
            cos, sin = self.rotary(h, pos0)
            cache = DynamicCache()
            m0 = mask_add.to(self.d0)
            cp0 = torch.arange(L, device=self.d0)
            for layer in self.layers0:
                h = _layer_call(layer, h, pos0, cache, cp0, (cos, sin), m0)
            h = h.to(self.d1)
            cs1 = (cos.to(self.d1), sin.to(self.d1))
            m1 = mask_add.to(self.d1)
            pos1 = pos.to(self.d1)
            cp1 = cp0.to(self.d1)
            for layer in self.layers1:
                h = _layer_call(layer, h, pos1, cache, cp1, cs1, m1)
            logits = self.head(self.norm(h[:, -1:]))
            return logits[:, -1, :], cache
        finally:
            self._restore_hooks(saved)

    # --- the GraphedDecode contract --------------------------------------
    def bucket_for(self, B: int) -> int | None:
        for b in self.buckets:
            if b >= B:
                return b
        return None

    @torch.no_grad()
    def fill(self, B: int, tok, pos, tables, lens):
        """Host-side half of a step: statics and rotary for both stages,
        no replays. The interleaved engine fills BOTH halves first, then
        chains the replays, so no staged host-blocking copy ever lands
        between one half's stage0 and the other's."""
        Bp = self.bucket_for(B)
        w = tables.shape[1]
        for s in (self.s0, self.s1):
            s["tok"][:B].copy_(tok)
            s["pos"][:B].copy_(pos)
            s["tables"][:B, :w].copy_(tables)
            s["lens"][:B].copy_(lens)
            if Bp > B:  # pad rows back to the scratch sequence (graph_step.py)
                s["lens"][B:Bp].fill_(1)
                s["tables"][B:Bp].fill_(self.scratch_block)
        cos, sin = self.rotary(self._rope_x.expand(B, 1), pos.to(self.d0))
        self.cos0[:B].copy_(cos.to(self.dt))
        self.sin0[:B].copy_(sin.to(self.dt))
        self.cos1[:Bp].copy_(self.cos0[:Bp])
        self.sin1[:Bp].copy_(self.sin0[:Bp])
        return Bp

    def replay0(self, Bp: int):
        self.g0[Bp].replay()

    def handoff(self, Bp: int):
        self.hid1[:Bp].copy_(self.out0[Bp])

    def replay1(self, Bp: int, B: int) -> torch.Tensor:
        self.g1[Bp].replay()
        return self.out1[Bp][:B]

    @torch.no_grad()
    def step(self, B: int, tok, pos, tables, lens) -> torch.Tensor:
        Bp = self.bucket_for(B)
        w = tables.shape[1]
        for s in (self.s0, self.s1):
            s["tok"][:B].copy_(tok)
            s["pos"][:B].copy_(pos)
            s["tables"][:B, :w].copy_(tables)
            s["lens"][:B].copy_(lens)
            if Bp > B:  # pad rows back to the scratch sequence (graph_step.py)
                s["lens"][B:Bp].fill_(1)
                s["tables"][B:Bp].fill_(self.scratch_block)
        # rotary eagerly from the LIVE positions (tiny, and immune to the
        # compiled-wrapper bake the captures suffered)
        cos, sin = self.rotary(self._rope_x.expand(B, 1), pos.to(self.d0))
        self.cos0[:B].copy_(cos.to(self.dt))
        self.sin0[:B].copy_(sin.to(self.dt))
        self.cos1[:Bp].copy_(self.cos0[:Bp])
        self.sin1[:Bp].copy_(self.sin0[:Bp])
        self.g0[Bp].replay()
        self.hid1[:Bp].copy_(self.out0[Bp])  # the cut, one copy
        self.g1[Bp].replay()
        return self.out1[Bp][:B]
