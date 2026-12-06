"""Speculative decoding *inside* a continuous batch: tests whether speculation,
a batch-1 win, survives batching.

Each active row drafts its own tokens (prompt-lookup from its own context),
padded to a common draft length D. One batched forward over B*(1+D) tokens
verifies all of them; each row accepts the longest greedy-matching prefix and
commits a *different* number of tokens (1 + accepted). That raggedness is why
this is built on the paged cache: each row writes its committed tokens to its
own blocks, so rows growing by different amounts is free, which a contiguous
batch cache can't do.

Exact under greedy: a row only accepts a drafted token when it equals the target
model's own argmax at that position, and always emits the target's argmax.
Output is token-identical to naive; speculation changes the number of forward
passes, never the result. (Checked by the equivalence oracle.)

The finding this enables: at batch 1 the extra draft tokens are nearly free
(memory-bound step, spare compute) so speculation wins; as the batch grows past
the roofline crossover the step is compute-bound and the drafts cost real time,
so on low-acceptance (generic) traffic speculation becomes a net loss. Measure
tokens/forward and wall-clock vs the plain continuous engine across load.
"""

from __future__ import annotations

import torch
from transformers import DynamicCache

from .engine import _SENTINEL, ContinuousBatchEngine
from .paged_exec import PagedBatchState
from .request import Request
from .spec_draft import match_lookup, parse_lookup


class SpecPagedState(PagedBatchState):
    """Paged batch state whose decode step speculates per row."""

    def __init__(
        self,
        model,
        num_blocks=4096,
        block_size=16,
        ngram=3,
        draft=8,
        lookup=None,
        **kw,
    ):
        super().__init__(model, num_blocks=num_blocks, block_size=block_size, **kw)
        self.ngram = ngram
        self.draft_len = draft
        # lookup policy (server/spec_draft.parse_lookup); None = the most
        # recent occurrence of the last `ngram` tokens, "recent<ngram>"
        self.lookup = lookup or f"recent{ngram}"
        self._pick, self._n_max, self._n_min = parse_lookup(self.lookup)
        self.context: list[list[int]] = []  # full token sequence per row
        # instrumentation
        self.forwards = 0
        self.committed_tokens = 0
        self.draft_proposed = 0
        self.draft_accepted = 0

    def add(self, reqs: list[Request]):
        before = self.size
        super().add(reqs)
        # rows [before, size) are new: context = prompt ids + the first sampled token
        for i in range(before, self.size):
            r = self.reqs[i]
            self.context.append(list(r.input_ids(self.m)) + list(r.output_tokens))

    def evict(self, rows):
        keep = [i for i in range(self.size) if i not in set(rows)]
        self.context = [self.context[i] for i in keep]
        super().evict(rows)

    def _lookup(self, context: list[int]) -> list[int]:
        return match_lookup(
            context, self._n_max, self._n_min, self.draft_len, self._pick
        )

    @torch.no_grad()
    def step(self) -> list[int]:
        dev = self.m.device
        B = self.size
        nL = self.store.n_layers
        pad_id = self.m.tokenizer.pad_token_id or self.m.eos_id or 0

        drafts = [self._lookup(self.context[i]) for i in range(B)]
        D = max((len(d) for d in drafts), default=0)
        Q = 1 + D
        self.draft_proposed += sum(len(d) for d in drafts)

        T_max = max(self.true_len)
        tables = [self.alloc.tables[self.sids[i]] for i in range(B)]
        keys, vals, ctx_mask = self.store.gather_batch(tables, self.true_len, T_max)
        cache = DynamicCache()
        for li in range(nL):
            cache.update(keys[li], vals[li], li)

        input_ids, posids, newmask = self._build_inputs(drafts, Q, pad_id)

        full_mask = torch.cat([ctx_mask, newmask], dim=1)
        out = self.m.model(
            input_ids=input_ids,
            attention_mask=full_mask,
            position_ids=posids,
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.arange(T_max, T_max + Q, device=dev),
        )
        self.forwards += 1
        preds = out.logits.argmax(-1)  # [B, Q]
        new_cache = out.past_key_values
        self.m.sync()
        return self._commit(drafts, preds, new_cache, tables, T_max)

    def _build_inputs(self, drafts: list[list[int]], Q: int, pad_id: int):
        """The verify inputs: each row's last token then its draft, padded
        to Q; RoPE positions continue each row's own length (pads masked)."""
        dev = self.m.device
        B = self.size
        input_ids = torch.full((B, Q), pad_id, device=dev, dtype=torch.long)
        posids = torch.zeros((B, Q), device=dev, dtype=torch.long)
        newmask = torch.zeros((B, Q), device=dev, dtype=torch.long)
        for i in range(B):
            seq = [self.last_tok[i]] + drafts[i]
            for q in range(Q):
                posids[i, q] = (
                    self.true_len[i] + q
                )  # valid RoPE positions (pads masked)
            for q, tok in enumerate(seq):
                input_ids[i, q] = tok
                newmask[i, q] = 1
        return input_ids, posids, newmask

    def _commit(self, drafts, preds, new_cache, tables, T_max) -> list[int]:
        """Accept each row's longest matching draft prefix, write the
        committed tokens' KV back to its blocks, finish rows that are done."""
        import time

        B = self.size
        nL = self.store.n_layers
        t = time.perf_counter()

        finished = []
        for i in range(B):
            di = len(drafts[i])
            preds_i = preds[i].tolist()
            committed = [preds_i[0]]  # model's real next token
            acc = 0
            for j in range(di):
                if drafts[i][j] == preds_i[j]:  # draft matched the model -> accept
                    committed.append(preds_i[j + 1])
                    acc += 1
                else:
                    break
            self.draft_accepted += acc

            r = self.reqs[i]
            # respect max_tokens and EOS so KV never exceeds the reserved span
            remaining = r.sampling.max_tokens - r.num_output
            take = committed[: max(0, remaining)]
            eos_cut = None
            if not r.sampling.ignore_eos:
                for k, tok in enumerate(take):
                    if tok == self.m.eos_id:
                        eos_cut = k + 1
                        break
            if eos_cut is not None:
                take = take[:eos_cut]

            n = len(take)
            if n and self.active[i]:
                k_layers = [
                    new_cache.layers[li].keys[i, :, T_max : T_max + n, :]
                    for li in range(nL)
                ]
                v_layers = [
                    new_cache.layers[li].values[i, :, T_max : T_max + n, :]
                    for li in range(nL)
                ]
                self.store.write_range(
                    tables[i], self.true_len[i], k_layers, v_layers, n
                )
                self.true_len[i] += n
                for tok in take:
                    r.output_tokens.append(tok)
                    self.context[i].append(tok)
                self.last_tok[i] = take[-1]
                self.committed_tokens += n

            done = (r.num_output >= r.sampling.max_tokens) or (eos_cut is not None)
            if done and self.active[i]:
                r.finish_time = t
                self.active[i] = False
                finished.append(i)
        return finished

    def stats(self) -> dict:
        tpf = self.committed_tokens / self.forwards if self.forwards else 0.0
        ar = self.draft_accepted / self.draft_proposed if self.draft_proposed else 0.0
        return {
            "tokens_per_forward": tpf,
            "draft_accept_rate": ar,
            "forwards": self.forwards,
        }


class BatchedSpecEngine(ContinuousBatchEngine):
    """Continuous batching + per-row speculation (paged KV). Same admit/evict
    scheduling as the continuous engine; the decode step speculates."""

    name = "spec_cont"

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
        lookup=None,
    ):
        # skip ContinuousBatchEngine.__init__ (it builds a contiguous BatchState)
        from .engine import Engine

        Engine.__init__(self, model, on_finish, on_token, on_event)
        self.max_batch = max_batch
        self.state = SpecPagedState(
            model,
            num_blocks=num_blocks,
            block_size=block_size,
            ngram=ngram,
            draft=draft,
            lookup=lookup,
        )

    @property
    def proposed(self) -> int:
        return self.state.draft_proposed

    def stats(self) -> dict:
        """The service's speculation counters (GET /metrics), the same keys
        spec_draft reports. forwards counts batched verify steps; there is no
        fallback path."""
        s = self.state
        return {
            "forwards": s.forwards,
            "proposed": s.draft_proposed,
            "accepted": s.draft_accepted,
            "committed": s.committed_tokens,
            "fallback_requests": 0,
            "tokens_per_forward": s.committed_tokens / s.forwards
            if s.forwards
            else 0.0,
        }

    def _stream(self, sent: dict):
        """Push every token committed since the last call (a speculative step
        commits a different number per row)."""
        if not self.on_token:
            return
        for i in range(self.state.size):
            r = self.state.reqs[i]
            for t in r.output_tokens[sent.get(r.id, 0) :]:
                self.on_token(r, t)
            sent[r.id] = r.num_output

    def _run(self):
        import time

        from .loopprof import LoopProf

        # NANOSERVE_LOOP_PROF: the same per-pass split as the paged engine
        # (admit, evict, step, deliver), by batch size
        prof = LoopProf.from_env()
        stop = False
        pending: list[Request] = []
        sent: dict[int, int] = {}  # request id -> tokens already streamed
        while True:
            if self.state.size == 0 and not pending and self._q.empty():
                item = self._q.get()
                if item is _SENTINEL:
                    if prof is not None:
                        prof.dump()
                    return
                pending.append(item)
            while not self._q.empty() and len(pending) < self.max_batch:
                item = self._q.get_nowait()
                if item is _SENTINEL:
                    stop = True
                    break
                pending.append(item)

            now = time.perf_counter()
            t_admit = now
            pending = [r for r in pending if not self._skip_before_admit(r, now)]
            still = []
            for req in pending:
                room = self.state.size < self.max_batch
                fits = self.state.can_admit(req)
                force = self.state.size == 0 and not still
                if room and (fits or force):
                    req.schedule_time = time.perf_counter()
                    req.status = "running"
                    self._emit("scheduled", req)
                    self.state.add([req])
                    self._emit("first_token", req)
                else:
                    still.append(req)
            pending = still
            self._stream(sent)

            t_evict = time.perf_counter()
            dead = self._collect_dead(self.state, t_evict)
            if dead:
                dead_reqs = [self.state.reqs[i] for i in dead]
                self.state.evict(dead)
                for r in dead_reqs:
                    sent.pop(r.id, None)
                    self._emit(r.status, r)
                    self.on_finish(r)

            if self.state.size > 0:
                B = self.state.size
                t_step = time.perf_counter()
                finished = sorted(self.state.step())
                t_deliver = time.perf_counter()
                self._stream(sent)
                done_reqs = [self.state.reqs[i] for i in finished]
                if finished:
                    self.state.evict(finished)
                for r in done_reqs:
                    sent.pop(r.id, None)
                    r.status = "done"
                    self._emit("finish", r)
                    self.on_finish(r)
                if prof is not None:
                    t_end = time.perf_counter()
                    prof.record(
                        B,
                        admit=t_evict - t_admit,
                        evict=t_step - t_evict,
                        step=t_deliver - t_step,
                        deliver=t_end - t_deliver,
                    )

            if stop and self.state.size == 0 and not pending and self._q.empty():
                if prof is not None:
                    prof.dump()
                return


from .engine import ENGINES  # noqa: E402

ENGINES["spec_cont"] = BatchedSpecEngine
