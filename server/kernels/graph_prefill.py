"""CUDA-graph capture of the batched prefill. On by default for
paged_fused_graph and paged_fused_graph_compiled (docs/gprefill_default_2.md);
NANOSERVE_GRAPH_PREFILL=0 turns it off, =1 turns it on for spec_graph too.

On a T4 the eager prefill of Qwen2.5-1.5B spends 36.6 to 38.9 ms issuing
kernels from the CPU at every prompt length from 32 to 512 tokens
(results/ttft_split_t4_fix.json): it is launch-bound, like decode was
before graphs/graph_step.py. This captures the prefill forward once per
(batch bucket, length bucket) and replays it.

- Hook-free: the decoder layers are called directly (kernels/pp_graphs.py's
  _layer_call), with a precomputed additive mask and rotary tables, and the
  LM head runs over the last position only.
- Static inputs per bucket: token ids [Bp, Lb], the additive mask
  [Bp, 1, Lb, Lb] and cos/sin [Bp, Lb, D], filled before each replay.
  Rotary is computed eagerly (two small kernels) so nothing about positions
  is baked into a recording.
- A prompt batch is left-padded to the length bucket instead of to its own
  longest prompt, the same layout the eager path uses with more pad on the
  left; pad keys are masked for every query. Batch rows past B are all pad
  and fully masked; their outputs are ignored.
- The K/V each layer produces are recorded outputs ([Bp, n_kv, Lb, D] per
  layer); the caller scatters the real positions into the paged pool with
  one index_copy_ per layer (PagedKVStore.write_batch).
- Only buckets with Bp * Lb <= max_tokens are captured: past that the
  prefill is compute-bound, launch overhead is amortized, and the eager path
  is used. So is any batch with no bucket. On the T4
  (results/gprefill_check_t4_s1.json, Qwen2.5-1.5B, buckets 32 to 512) the eager admission has a
  floor of about 45 ms at 23 to 184 tokens, the captured one took 25 ms for
  one 23-token prompt padded to 32, 43 ms for 8 prompts padded to 8 x 32,
  and lost from 1,024 padded tokens up (32 x 32: 148 against 118 ms; one
  338-token prompt padded to 512: 78 against 59 ms). So the cap is 192
  tokens and the length buckets are fine-grained: padding is the cost.

Capture happens at engine construction, after the decode graphs, on its
own memory pool.
"""

from __future__ import annotations

import torch

from .pp_graphs import _layer_call

DEFAULT_LENGTHS = (16, 24, 32, 48, 64, 96, 128, 192)
DEFAULT_MAX_TOKENS = 192


class _RecordCache:
    """Duck-typed cache for a prefill with no past: update() records each
    layer's K/V and returns them unchanged."""

    def __init__(self, n_layers: int):
        self.keys: list = [None] * n_layers
        self.values: list = [None] * n_layers

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        self.keys[layer_idx] = key_states
        self.values[layer_idx] = value_states
        return key_states, value_states


def _inner(model):
    return getattr(model, "model", model)


class GraphedPrefill:
    def __init__(
        self,
        model,
        batch_buckets,
        lengths=DEFAULT_LENGTHS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        pad_id: int = 0,
        capture: bool = True,
    ):
        self.m = model
        inner = _inner(model)
        self.embed = inner.embed_tokens
        self.layers = list(inner.layers)
        self.norm = inner.norm
        self.rotary = inner.rotary_emb
        self.head = model.lm_head
        self.dev = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.pad_id = pad_id
        self.lengths = sorted(lengths)
        self.max_tokens = max_tokens
        self.buckets = sorted(
            (Bp, Lb)
            for Bp in sorted(set(batch_buckets))
            for Lb in self.lengths
            if Bp * Lb <= max_tokens
        )
        self.ids: dict = {}
        self.mask: dict = {}
        self.cos: dict = {}
        self.sin: dict = {}
        self.out: dict = {}
        self.kv: dict = {}
        self.graphs: dict = {}
        self._pool = None
        self.replays = 0
        # capture=False runs the same forward eagerly from the same static
        # buffers (CPU tests of the padding, mask and pool-write logic)
        self.capture = capture
        for key in self.buckets:
            if capture:
                self._capture(*key)
            else:
                self._alloc(*key)

    # --- capture ------------------------------------------------------
    def _alloc(self, Bp: int, Lb: int):
        ids = torch.full((Bp, Lb), self.pad_id, dtype=torch.long, device=self.dev)
        pos = torch.arange(Lb, device=self.dev).unsqueeze(0).expand(Bp, Lb)
        h = self.embed(ids[:, :1])
        cos, sin = self.rotary(h, pos)
        self.ids[(Bp, Lb)] = ids
        self.mask[(Bp, Lb)] = torch.zeros(
            Bp, 1, Lb, Lb, dtype=self.dtype, device=self.dev
        )
        self.cos[(Bp, Lb)] = cos.contiguous()
        self.sin[(Bp, Lb)] = sin.contiguous()

    def _forward(self, Bp: int, Lb: int):
        key = (Bp, Lb)
        ids = self.ids[key]
        h = self.embed(ids)
        cache = _RecordCache(len(self.layers))
        pos = torch.arange(Lb, device=self.dev).unsqueeze(0)
        cpos = torch.arange(Lb, device=self.dev)
        cs = (self.cos[key], self.sin[key])
        for layer in self.layers:
            h = _layer_call(layer, h, pos, cache, cpos, cs, self.mask[key])
        logits = self.head(self.norm(h[:, -1:]))[:, -1, :]
        return logits, cache.keys, cache.values

    @torch.no_grad()
    def _capture(self, Bp: int, Lb: int):
        self._alloc(Bp, Lb)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._forward(Bp, Lb)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        kw = {"pool": self._pool} if self._pool is not None else {}
        with torch.cuda.graph(g, **kw):
            logits, keys, values = self._forward(Bp, Lb)
        if self._pool is None:
            self._pool = g.pool()
        self.out[(Bp, Lb)] = logits
        self.kv[(Bp, Lb)] = (keys, values)
        self.graphs[(Bp, Lb)] = g

    # --- use ----------------------------------------------------------
    def bucket_for(self, B: int, L: int):
        for Bp, Lb in self.buckets:  # sorted: smallest batch, then length
            if Bp >= B and Lb >= L:
                return Bp, Lb
        return None

    @torch.no_grad()
    def run(self, enc: list[list[int]]):
        """Prefill a batch of prompts. Returns (bucket, last-position logits
        [B, V], per-layer keys, per-layer values) with K/V as
        [Bp, n_kv, Lb, D] (prompt j's tokens at positions Lb - len_j .. Lb),
        or None when no bucket fits."""
        B, L = len(enc), max(len(x) for x in enc)
        key = self.bucket_for(B, L)
        if key is None:
            return None
        Bp, Lb = key
        ids = torch.full((Bp, Lb), self.pad_id, dtype=torch.long)
        km = torch.zeros(Bp, Lb, dtype=torch.bool)
        pos = torch.zeros(Bp, Lb, dtype=torch.long)
        for j, x in enumerate(enc):
            n = len(x)
            ids[j, Lb - n :] = torch.tensor(x, dtype=torch.long)
            km[j, Lb - n :] = True
            pos[j, Lb - n :] = torch.arange(n)
        ids = ids.to(self.dev, non_blocking=True)
        km = km.to(self.dev, non_blocking=True)
        pos = pos.to(self.dev, non_blocking=True)
        q = torch.arange(Lb, device=self.dev)
        allow = (q[None, :] <= q[:, None])[None, :, :] & km[:, None, :]
        neg = torch.finfo(self.dtype).min
        self.ids[key].copy_(ids)
        self.mask[key].copy_(torch.where(allow, 0.0, neg).to(self.dtype)[:, None, :, :])
        h = self.embed(ids[:, :1])
        cos, sin = self.rotary(h, pos)
        self.cos[key].copy_(cos)
        self.sin[key].copy_(sin)
        if self.capture:
            self.graphs[key].replay()
        else:
            logits, keys_, values_ = self._forward(Bp, Lb)
            self.out[key], self.kv[key] = logits, (keys_, values_)
        self.replays += 1
        keys, values = self.kv[key]
        return key, self.out[key][:B], keys, values
