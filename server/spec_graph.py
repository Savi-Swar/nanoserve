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
before the row before it has written it; this engine refuses that flag. It
is not one of the engines that turn the launch on when the variable is unset
(kernels/fused_rope_attention.engine_default), and its attention swap takes
the fused forward off a model an earlier engine left it on.
"""

from __future__ import annotations

import os
import time

import torch

from .engine import graph_buckets_for
from .kernels.verify_attention_triton import segments
from .spec_batched import BatchedSpecEngine, SpecPagedState


def verify_attn_enabled() -> bool:
    return os.environ.get("NANOSERVE_VERIFY_ATTN", "0") == "1"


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
        graph_before_capture=None,
    ):
        from .kernels import fused_rope_attention as fra

        if fra.FUSED_ATTN:
            raise ValueError(
                "spec_graph needs NANOSERVE_FUSED_ATTN off: the fused launch "
                "reads KV slots that other rows of the same step write"
            )
        self.max_rows = max_batch * (1 + draft)
        # NANOSERVE_VERIFY_ATTN=1: attention reads each draft segment's KV
        # once for all its virtual rows (kernels/verify_attention_triton.py)
        # (single-device graphs only: the pipeline graphs take no counts)
        self.verify_attn = verify_attn_enabled() and not getattr(
            model, "pipeline", False
        )
        if self.verify_attn and str(model.device).startswith("cuda"):
            from .kernels.verify_attention_triton import pick_config

            cfg = model.model.config
            pick_config(
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                getattr(cfg, "head_dim", None)
                or cfg.hidden_size // cfg.num_attention_heads,
                block_size,
                model.device,
                model.dtype,
            )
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
            verify_attn=self.verify_attn,
            graph_before_capture=graph_before_capture,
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
        """One host-to-device copy for the index vectors (token, position,
        source row, draft-segment count), through a pinned buffer on CUDA
        (see PagedBatchState._last_to_dev)."""
        dev = self.m.device
        n = len(tok)
        host = torch.tensor([tok, pos, src, segments(src)], dtype=torch.long)
        if str(dev).startswith("cuda"):
            # contiguous [4, n] view of a flat pinned buffer; safe to reuse
            # because every step syncs on its argmax before the next upload
            pin = getattr(self, "_vr_pin", None)
            if pin is None or pin.numel() < 4 * n:
                pin = torch.empty(4 * max(n, self.max_rows), dtype=torch.long)
                pin = pin.pin_memory()
                self._vr_pin = pin
            view = pin[: 4 * n].view(4, n)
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
        seg_t = dev_rows[3] if self.verify_attn else None
        tables = self._tables_t.index_select(0, src_t)
        g = self._graphed
        if (
            g is not None
            and g.bucket_for(n) is not None
            and tables.shape[1] <= g.cap
            and max(pos) + 1 < g.cap * self.block_size
        ):
            kw = {"seg": seg_t} if seg_t is not None else {}
            logits = g.step(n, tok_t.view(n, 1), pos_t.view(n, 1), tables, pos_t, **kw)
            self.graph_steps += 1
        else:
            bs = self.block_size
            blk = tables.gather(1, (pos_t // bs).unsqueeze(1)).squeeze(1)
            slots = blk * bs + pos_t % bs
            T_max = max(pos)
            cache = NanoPagedCache(
                self.store, tables, pos_t, slots, bs, max_len=T_max, seg_cnt=seg_t
            )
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
