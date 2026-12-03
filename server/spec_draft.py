"""Speculative decoding with a draft model, in the serving path.

A small model from the same tokenizer family (Qwen2.5-0.5B-Instruct drafting
for 1.5B/3B) proposes k tokens greedily from its own KV cache; the target
verifies all k in one forward (`decode_many`) and keeps the longest prefix
that equals its own argmax, plus its own token at the first mismatch. Both
caches are cropped back to the committed length. Under greedy this is exact:
the output is token-identical to naive decoding by construction, and
`tests/test_spec_draft.py` checks it, including the rejection path.

Requests the draft cannot help exactly fall back to plain target decoding on
the same worker: sampled requests (temperature > 0; speculative *sampling*
with rejection is not built) and constrained requests (the mask applies to
the target's distribution, and a drafted token outside it would be wasted
work at best). Draft length adapts per request: it grows by one after a fully
accepted round and halves after a round that accepted nothing, between 1 and
`max_k`, so a request the draft predicts badly stops paying for long drafts.

Batch-1 by design (one request at a time, like the naive engine): the
roadmap's claim is "1.8x or better on greedy generation", which is a latency
claim at low concurrency. The batched variant with prompt-lookup drafting is
`spec_batched.py`; how speculation behaves under batching is measured there.
"""

from __future__ import annotations

import time

from .engine import _SENTINEL, ENGINES, Engine, _sample_one
from .request import Request


class GreedyDrafter:
    """Draft model side: its own KV cache over the committed context.

    `propose(context, k)` returns k greedy tokens following `context`.
    `commit(n)` tells it that the first n tokens of the last `propose`'s
    context + drafts are now committed, so it can crop its cache to them.
    """

    def __init__(self, model):
        self.m = model
        self.cache = None
        self.cur = 0  # tokens of the committed context held in the cache

    def start(self, ids: list[int]):
        """Prefill all but the last prompt token; propose() feeds the rest."""
        if len(ids) > 1:
            _, self.cache, self.cur = self.m.prefill(ids[:-1])
        else:
            self.cache, self.cur = None, 0

    def propose(self, context: list[int], k: int) -> list[int]:
        m = self.m
        pending = context[self.cur :]
        if self.cache is None:
            logits, self.cache, self.cur = m.prefill(pending)
            last = logits
        else:
            logits, self.cache, self.cur = m.decode_many(pending, self.cache, self.cur)
            last = logits[-1:]
        out = [int(last.argmax(-1))]
        while len(out) < k:
            logits, self.cache, self.cur = m.decode(out[-1], self.cache, self.cur)
            out.append(int(logits.argmax(-1)))
        return out

    def commit(self, n: int):
        """Keep only the first n context tokens in the cache (n <= cur)."""
        if n < self.cur:
            self.m.crop_cache(self.cache, n)
            self.cur = n


class DraftSpecEngine(Engine):
    name = "spec_draft"

    def __init__(
        self,
        model,
        on_finish=None,
        on_token=None,
        on_event=None,
        draft_model=None,
        max_k: int = 6,
        start_k: int = 4,
        drafter_factory=None,
        **_ignored,
    ):
        super().__init__(model, on_finish, on_token, on_event)
        if draft_model is None and drafter_factory is None:
            raise ValueError("spec_draft needs a draft model (serve.py --draft-model)")
        self.draft_model = draft_model
        self.drafter_factory = drafter_factory or (lambda: GreedyDrafter(draft_model))
        self.max_k = max_k
        self.start_k = min(start_k, max_k)
        # instrumentation
        self.forwards = 0
        self.committed = 0
        self.proposed = 0
        self.accepted = 0
        self.fallback = 0

    # --- worker ----------------------------------------------------------
    def _run(self):
        while True:
            item = self._q.get()
            if item is _SENTINEL:
                return
            if self._skip_before_admit(item, time.perf_counter()):
                continue
            self._process(item)

    def _dead(self, req: Request) -> bool:
        """Cancelled (client gone or a stop string matched) or past deadline."""
        with self._lock:
            hit = self._cancelled.pop(req.id, None) if self._cancelled else None
        if hit:
            req.status = hit
            return True
        if req.deadline is not None and time.perf_counter() >= req.deadline:
            req.status = "timeout"
            return True
        return False

    def _push(self, req: Request, tok: int):
        req.output_tokens.append(tok)
        self.committed += 1
        if self.on_token:
            self.on_token(req, tok)

    def _finish(self, req: Request):
        self.model.sync()
        req.finish_time = time.perf_counter()
        if req.status in ("queued", "running"):
            req.status = "done"
            self._emit("finish", req)
        else:
            self._emit(req.status, req)
        self.on_finish(req)

    def _process(self, req: Request):
        m = self.model
        req.schedule_time = time.perf_counter()
        req.status = "running"
        self._emit("scheduled", req)
        ids = req.input_ids(m)
        req.prompt_len = len(ids)
        sp = req.sampling
        max_new = sp.max_tokens
        eos = m.eos_id

        logits, cache, cur = m.prefill(ids)
        self.forwards += 1
        tok = _sample_one(logits, req)
        m.sync()
        req.first_token_time = time.perf_counter()
        self._emit("first_token", req)
        self._push(req, tok)

        speculate = sp.greedy and req.constraint is None
        if not speculate:
            self.fallback += 1
            while req.num_output < max_new:
                if not sp.ignore_eos and tok == eos:
                    break
                if self._dead(req):
                    break
                logits, cache, cur = m.decode(tok, cache, cur)
                self.forwards += 1
                tok = _sample_one(logits, req)
                self._push(req, tok)
            return self._finish(req)

        drafter = self.drafter_factory()
        drafter.start(ids)
        context = ids + [tok]  # context[cur] = tok: committed, not in the target cache
        k = self.start_k
        while req.num_output < max_new:
            if not sp.ignore_eos and tok == eos:
                break
            if self._dead(req):
                break
            remaining = max_new - req.num_output - 1  # -1: the target's own token
            draft = drafter.propose(context, min(k, remaining)) if remaining > 0 else []
            logits, cache, _ = m.decode_many([context[cur]] + draft, cache, cur)
            self.forwards += 1
            self.proposed += len(draft)
            preds = logits.argmax(-1).tolist()
            acc = 0
            while acc < len(draft) and draft[acc] == preds[acc]:
                acc += 1
            self.accepted += acc
            committed = draft[:acc] + [preds[acc]]
            cur += 1 + acc
            m.crop_cache(cache, cur)
            # the drafter holds context + draft[:-1]; draft[:acc] is committed
            drafter.commit(len(context) + min(acc, max(0, len(draft) - 1)))
            if draft:
                if acc == len(draft):
                    k = min(self.max_k, k + 1)
                elif acc == 0:
                    k = max(1, k // 2)
            for t in committed:
                if req.num_output >= max_new:
                    break
                self._push(req, t)
                context.append(t)
                tok = t
                if not sp.ignore_eos and t == eos:
                    break
        return self._finish(req)

    def stats(self) -> dict:
        return {
            "tokens_per_forward": self.committed / self.forwards
            if self.forwards
            else 0.0,
            "draft_accept_rate": self.accepted / self.proposed
            if self.proposed
            else 0.0,
            "forwards": self.forwards,
            "committed": self.committed,
            "proposed": self.proposed,
            "accepted": self.accepted,
            "fallback_requests": self.fallback,
        }


ENGINES["spec_draft"] = DraftSpecEngine
