"""Speculative decoding on the graphed decode step (engine spec_graph).

spec_cont (server/spec_batched.py) verifies drafts with a dense KV copy and
the eager Hugging Face forward over a padded [B, 1+D] block. On a T4 that
step cost about 49 ms at concurrency 1 (results/beat_screen_t4_*.md), and
that is why it served 36% of vLLM with n-gram speculation.

Here verification is a plain decode step over "virtual rows". Row i, with
last token t and draft d_1..d_k, becomes 1+k decode rows that all use row
i's block table: virtual row q feeds token (t, d_1, ..., d_k)[q] at position
len_i + q and attends over len_i + q + 1 tokens. Every virtual row writes
its KV into its own slot before attention reads the pool (the KV write and
the attention are separate kernels in each layer), so row q sees the draft
tokens before it, which is causal attention over context plus draft. The
step is then the existing fused decode, so it replays the captured CUDA
graph (compiled layers by default) for a bucket of virtual rows, and rows
with short or empty drafts take only the rows they need: no padding to the
longest draft.

Acceptance is greedy and exact, as in spec_cont: a draft token is accepted
only when it equals the model's argmax at the position before it, and every
committed token is an argmax. KV written for rejected drafts sits beyond the
row's length, is never read, and is overwritten when those positions are
decoded for real.

The fused rotary + KV write + attention launch (NANOSERVE_FUSED_ATTN) writes
and reads the pool inside one launch, so a virtual row could read a slot
before the row before it has written it; this engine refuses that flag.
"""

from __future__ import annotations

import time

import torch

from .engine import graph_buckets_for
from .spec_batched import BatchedSpecEngine, SpecPagedState


class SpecGraphState(SpecPagedState):
    """Paged batch state whose decode step verifies every row's draft as
    extra rows of one fused (graphed on CUDA) decode step."""

    def __init__(
        self,
        model,
        num_blocks=4096,
        block_size=16,
        ngram=3,
        draft=8,
        max_batch=16,
        graph_compile=True,
        lookup=None,
    ):
        from .kernels import fused_rope_attention as fra

        if fra.FUSED_ATTN:
            raise ValueError(
                "spec_graph needs NANOSERVE_FUSED_ATTN off: the fused launch "
                "reads KV slots that other rows of the same step write"
            )
        self.max_rows = max_batch * (1 + draft)
        super().__init__(
            model,
            num_blocks=num_blocks,
            block_size=block_size,
            ngram=ngram,
            draft=draft,
            lookup=lookup,
            fused=True,
            graphs=True,
            graph_buckets=graph_buckets_for(self.max_rows),
            graph_compile=graph_compile,
        )
        self.graph_steps = 0  # verify steps that replayed a captured graph

    def _drafts(self) -> list[list[int]]:
        """Each row's draft, cut so that it fits the row's reserved blocks,
        the tokens it may still emit, and the graph's context cap."""
        g = self._graphed
        cap = g.cap * self.block_size if g is not None else None
        out = []
        for i in range(self.size):
            d = self._lookup(self.context[i]) if self.active[i] else []
            r = self.reqs[i]
            room = len(self.alloc.tables[self.sids[i]]) * self.block_size
            limit = min(
                room - self.true_len[i] - 1,  # slots the row owns
                r.sampling.max_tokens - r.num_output - 1,  # tokens it may emit
            )
            if cap is not None:
                limit = min(limit, cap - self.true_len[i] - 2)
            out.append(d[: max(0, limit)])
        return out

    def _virtual_rows(self, drafts):
        """Host lists for the verify step: token, position (= KV length
        before the token) and source row of every virtual row."""
        tok, pos, src = [], [], []
        for i, d in enumerate(drafts):
            seq = [self.last_tok[i]] + d
            tok.extend(seq)
            pos.extend(range(self.true_len[i], self.true_len[i] + len(seq)))
            src.extend([i] * len(seq))
        return tok, pos, src

    def _upload(self, tok, pos, src):
        """One host-to-device copy for the three index vectors, through a
        pinned buffer on CUDA (see PagedBatchState._last_to_dev)."""
        dev = self.m.device
        n = len(tok)
        host = torch.tensor([tok, pos, src], dtype=torch.long)
        if str(dev).startswith("cuda"):
            # contiguous [3, n] view of a flat pinned buffer; safe to reuse
            # because every step syncs on its argmax before the next upload
            pin = getattr(self, "_vr_pin", None)
            if pin is None or pin.numel() < 3 * n:
                pin = torch.empty(3 * max(n, self.max_rows), dtype=torch.long)
                pin = pin.pin_memory()
                self._vr_pin = pin
            view = pin[: 3 * n].view(3, n)
            view.copy_(host)
            return view.to(dev, non_blocking=True)
        return host.to(dev)

    def _verify(self, tok, pos, src) -> list[int]:
        """Argmax of every virtual row (one sync)."""
        from .kernels.paged_runtime import NanoPagedCache

        if self._tables_t is None:
            self._rebuild_fused()
        n = len(tok)
        dev_rows = self._upload(tok, pos, src)
        tok_t, pos_t, src_t = dev_rows[0], dev_rows[1], dev_rows[2]
        tables = self._tables_t.index_select(0, src_t)
        g = self._graphed
        if (
            g is not None
            and g.bucket_for(n) is not None
            and tables.shape[1] <= g.cap
            and max(pos) + 1 < g.cap * self.block_size
        ):
            logits = g.step(n, tok_t.view(n, 1), pos_t.view(n, 1), tables, pos_t)
            self.graph_steps += 1
        else:
            bs = self.block_size
            blk = tables.gather(1, (pos_t // bs).unsqueeze(1)).squeeze(1)
            slots = blk * bs + pos_t % bs
            T_max = max(pos)
            cache = NanoPagedCache(self.store, tables, pos_t, slots, bs, max_len=T_max)
            logits = self.m.model(
                input_ids=tok_t.view(n, 1),
                position_ids=pos_t.view(n, 1),
                past_key_values=cache,
                use_cache=True,
                cache_position=torch.tensor([T_max], device=self.m.device),
            ).logits
        return logits[:, -1, :].argmax(-1).tolist()

    @torch.no_grad()
    def step(self) -> list[int]:
        drafts = self._drafts()
        self.draft_proposed += sum(len(d) for d in drafts)
        tok, pos, src = self._virtual_rows(drafts)
        preds = self._verify(tok, pos, src)
        self.forwards += 1
        return self._accept(drafts, preds)

    def _accept(self, drafts, preds) -> list[int]:
        """Commit each row's longest matching draft prefix plus the model's
        next token; the KV of every committed position is already in the
        pool, so committing is bookkeeping only."""
        t = time.perf_counter()
        finished = []
        k = 0
        for i, d in enumerate(drafts):
            p = preds[k : k + 1 + len(d)]
            k += 1 + len(d)
            if not self.active[i]:
                continue
            committed = [p[0]]
            for j, dt in enumerate(d):
                if dt != p[j]:
                    break
                committed.append(p[j + 1])
            self.draft_accepted += len(committed) - 1
            r = self.reqs[i]
            take = committed[: max(0, r.sampling.max_tokens - r.num_output)]
            eos_cut = None
            if not r.sampling.ignore_eos:
                for q, tk in enumerate(take):
                    if tk == self.m.eos_id:
                        eos_cut = q + 1
                        break
            if eos_cut is not None:
                take = take[:eos_cut]
            if take:
                # positions true_len .. true_len + len(take) - 1 hold the KV of
                # last_tok and the accepted drafts; the newest token's KV is
                # written when it is fed next step
                self.true_len[i] += len(take)
                for tk in take:
                    r.output_tokens.append(tk)
                    self.context[i].append(tk)
                self.last_tok[i] = take[-1]
                self.committed_tokens += len(take)
            if r.num_output >= r.sampling.max_tokens or eos_cut is not None:
                r.finish_time = t
                self.active[i] = False
                finished.append(i)
        return finished


class SpecGraphEngine(BatchedSpecEngine):
    """spec_cont's scheduling (continuous batching, per-row prompt lookup)
    with the verify step on the fused, graphed and compiled decode path."""

    name = "spec_graph"

    def __init__(
        self,
        model,
        on_finish=None,
        on_token=None,
        on_event=None,
        max_batch=16,
        num_blocks=4096,
        block_size=16,
        ngram=3,
        draft=8,
        graph_compile=True,
        lookup=None,
    ):
        from .engine import Engine
        from .kernels.paged_attention_triton import (
            use_triton_attention,
            warm_decode_kernels,
        )

        Engine.__init__(self, model, on_finish, on_token, on_event)
        self.max_batch = max_batch
        self._attn_model = model.model
        self._prev_attn_impl = use_triton_attention(model.model)
        try:
            warm_decode_kernels(model.model, block_size=block_size)
            self.state = SpecGraphState(
                model,
                num_blocks=num_blocks,
                block_size=block_size,
                ngram=ngram,
                draft=draft,
                max_batch=max_batch,
                graph_compile=graph_compile,
                lookup=lookup,
            )
        except Exception:
            from .kernels.paged_attention_triton import restore_attention

            restore_attention(self._attn_model, self._prev_attn_impl)
            raise

    def stats(self) -> dict:
        out = super().stats()
        out["graph_steps"] = self.state.graph_steps
        return out

    def stop(self):
        super().stop()
        from .kernels.paged_attention_triton import restore_attention

        restore_attention(self._attn_model, self._prev_attn_impl)


from .engine import ENGINES  # noqa: E402

ENGINES["spec_graph"] = SpecGraphEngine
