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

Hybrid drafting (`lookup=N`, `serve.py --draft-lookup N`): before asking
the draft model, look for the last N context tokens earlier in the context
(prompt lookup) and, on a hit, propose what followed them, up to
`lookup_max` tokens, at the cost of no forward at all. Only on a miss does
the draft model run; its cache catches up lazily on the tokens committed
meanwhile (one multi-token forward). Code edits, rewrites and quoted
material hit often; open prose rarely does and costs what plain draft-model
speculation costs. The adaptive k only learns from draft-model rounds.

Batch-1 by design (one request at a time, like the naive engine): the
roadmap's claim is "1.8x or better on greedy generation", which is a latency
claim at low concurrency. The batched variant with prompt-lookup drafting is
`spec_batched.py`; how speculation behaves under batching is measured there.
"""

from __future__ import annotations

import time

from .engine import _SENTINEL, ENGINES, Engine, _sample_one
from .request import Request


def prompt_lookup(context: list[int], ngram: int, max_len: int) -> list[int]:
    """The continuation after the most recent earlier occurrence of the last
    `ngram` tokens of `context`, at most `max_len` tokens; [] when none."""
    if max_len <= 0 or len(context) <= ngram:
        return []
    pat = context[-ngram:]
    first = pat[0]
    for i in range(len(context) - ngram - 1, -1, -1):
        if context[i] == first and context[i : i + ngram] == pat:
            return context[i + ngram : i + ngram + max_len]
    return []


def match_lookup(
    context: list[int],
    n_max: int,
    n_min: int,
    k: int,
    pick: str = "recent",
) -> list[int]:
    """The k tokens after an earlier occurrence of the longest suffix of
    `context`, n_max tokens long down to n_min, that occurs earlier. `pick`
    chooses among that suffix's occurrences: "recent" (the last one),
    "earliest" (the first one) or "longest" (the one with the most tokens
    after it, up to k; ties go to the most recent). match_lookup(c, n, n,
    k) is prompt_lookup(c, n, k)."""
    L = len(context)
    for n in range(n_max, n_min - 1, -1):
        if L <= n:
            continue
        pat = context[-n:]
        first = pat[0]
        hits = [
            i
            for i in range(L - n - 1, -1, -1)
            if context[i] == first and context[i : i + n] == pat
        ]
        if not hits:
            continue
        if pick == "recent":
            i = hits[0]
        elif pick == "earliest":
            i = hits[-1]
        elif pick == "longest":
            i = max(hits, key=lambda h: (min(k, L - (h + n)), h))
        else:
            raise ValueError(pick)
        return context[i + n : i + n + k]
    return []


LOOKUP_RE = r"(recent|earliest|longest)(\d+)(?:-(\d+))?"


def parse_lookup(spec: str) -> tuple[str, int, int]:
    """'recent3' -> ('recent', 3, 3); 'longest2-4' -> ('longest', 4, 2):
    pick, longest n-gram tried, shortest n-gram tried."""
    import re

    m = re.fullmatch(LOOKUP_RE, spec)
    if not m:
        raise ValueError(
            f"lookup policy {spec!r}: want recent|earliest|longest + N or N-M"
        )
    lo = int(m.group(2))
    hi = int(m.group(3)) if m.group(3) else lo
    if not 1 <= lo <= hi:
        raise ValueError(f"lookup policy {spec!r}: want 1 <= N <= M")
    return m.group(1), hi, lo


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
        # profiling (DraftSpecEngine(profile=True)): one entry per propose,
        # (tokens fed to catch up, seconds of that forward, seconds of each
        # further one-token forward). int(argmax) waits for the device, so
        # the clock reads are per forward.
        self.times: list | None = None

    def start(self, ids: list[int]):
        """Prefill all but the last prompt token; propose() feeds the rest."""
        if len(ids) > 1:
            _, self.cache, self.cur = self.m.prefill(ids[:-1])
        else:
            self.cache, self.cur = None, 0

    last_source = "model"

    def propose(self, context: list[int], k: int, limit=None) -> list[int]:
        m = self.m
        pending = context[self.cur :]
        timed = self.times is not None
        t0 = time.perf_counter() if timed else 0.0
        if self.cache is None:
            logits, self.cache, self.cur = m.prefill(pending)
            last = logits
        else:
            logits, self.cache, self.cur = m.decode_many(pending, self.cache, self.cur)
            last = logits[-1:]
        out = [int(last.argmax(-1))]
        steps = []
        prev = time.perf_counter() if timed else 0.0
        t1 = prev
        while len(out) < k:
            logits, self.cache, self.cur = m.decode(out[-1], self.cache, self.cur)
            out.append(int(logits.argmax(-1)))
            if timed:
                now = time.perf_counter()
                steps.append(now - prev)
                prev = now
        if timed:
            self.times.append((len(pending), t1 - t0, steps))
        return out

    def commit(self, n: int):
        """Keep only the first n context tokens in the cache (n <= cur)."""
        if n < self.cur:
            self.m.crop_cache(self.cache, n)
            self.cur = n


class GraphedDrafter:
    """The draft model's side through the CUDA-graphed decode step
    (server/paged_exec.py, one row): every drafted token is one graph replay
    instead of one eager Hugging Face forward, which on a host-bound card is
    most of a draft step's cost. Same contract as GreedyDrafter. Built once
    per engine (the capture is paid once); `start` replaces the row.

    The paged state is one decode behind by construction: forward_async(t)
    writes t's KV at the row's length and returns the logits that follow it,
    which is ModelRunner.decode. Rolling back is resetting the length: the
    replay attends only below it and overwrites what is past it. Off CUDA
    the state runs its eager fused step, token for token the same.
    """

    last_source = "model"

    def __init__(
        self,
        model,
        max_ctx: int = 4096,
        block_size: int = 16,
        compile: bool = False,
        merge_catchup: bool = False,
    ):
        from .kernels import fused_rope_attention as fra
        from .kernels.paged_attention_triton import (
            use_triton_attention,
            warm_decode_kernels,
        )
        from .paged_exec import PagedBatchState
        from .spec_graph import SpecGraphState

        self.m = model
        self.max_ctx = max_ctx
        # tokens to reserve past the prompt; the engine sets it per request
        self.budget = 1024
        self.cur = 0
        self.times: list | None = None
        # forwards asked for; equal to graph_steps when every one replayed
        self.feeds = 0
        # merge_catchup: after a fully accepted round the row is two tokens
        # behind (the draft's last and the target's bonus); feed both as the
        # virtual rows of one step (server/spec_graph.py) instead of two
        # steps. merged counts those steps (each is one of the feeds)
        self.merge = merge_catchup
        self.merged = 0
        # the paged fused engines' attention, their default launch included
        self._fused_rope = fra.FUSED_ATTN or fra.engine_default(model)
        self._prev_attn = use_triton_attention(model.model, fused_rope=self._fused_rope)
        warm_decode_kernels(model.model, block_size=block_size)
        blocks = max_ctx // block_size + 2  # the row, and the scratch block
        if merge_catchup:
            # buckets 1 and 2. The fused launch writes a row's KV and attends
            # in one kernel, so two rows of one sequence must not share it:
            # bucket 1 is recorded with the launch (when it is on), bucket 2
            # with KV write and attention apart
            self.st = SpecGraphState(
                model,
                num_blocks=blocks,
                block_size=block_size,
                draft=1,
                max_batch=1,
                graph_compile=compile,
                graph_before_capture=self._before_capture,
            )
            use_triton_attention(model.model, fused_rope=self._fused_rope)
        else:
            self.st = PagedBatchState(
                model,
                num_blocks=blocks,
                block_size=block_size,
                fused=True,
                graphs=True,
                graph_buckets=(1,),
                graph_max_ctx=max_ctx,
                # the layers' torch.compile'd bodies inside the recording
                graph_compile=compile,
            )

    def _before_capture(self, bucket: int):
        from .kernels.paged_attention_triton import use_triton_attention

        use_triton_attention(self.m.model, fused_rope=self._fused_rope and bucket == 1)

    @property
    def graph_steps(self) -> int:
        return self.st.graph_steps

    def release(self):
        """Give the model its own attention back, for a caller that also runs
        it eagerly (the patched attention would change those forwards);
        acquire() before the next start() or propose()."""
        from .kernels.paged_attention_triton import restore_attention

        restore_attention(self.m.model, self._prev_attn)

    def acquire(self):
        from .kernels.paged_attention_triton import use_triton_attention

        use_triton_attention(self.m.model, fused_rope=self._fused_rope)

    def start(self, ids: list[int]):
        """Prefill the whole prompt (the state samples a first token, which
        is dropped: the target's own first token is what gets fed)."""
        from .request import Request, SamplingParams

        st = self.st
        if st.size:
            st.evict(list(range(st.size)))
        room = self.max_ctx - len(ids) - 1
        if room < 2:
            raise ValueError(f"prompt of {len(ids)} tokens leaves the drafter no room")
        r = Request(
            0,
            "",
            SamplingParams(
                max_tokens=min(self.budget, room), temperature=0.0, ignore_eos=True
            ),
            prompt_ids=list(ids),
        )
        r.status = "queued"
        st.add([r])
        self.cur = len(ids)

    def _feed_two(self, toks: list[int]):
        """Both catch-up tokens in one step, as two virtual rows of the row
        at its length and the one after; the argmax after the second, on
        the device."""
        import torch

        st = self.st
        n = st.true_len[0]
        self.feeds += 1
        self.merged += 1
        pred = st._verify(list(toks), [n, n + 1], [0, 0])[-1]
        st.true_len[0] = n + 2
        st._lens_t[0] = n + 2
        return torch.tensor(pred, device=self.m.device)

    def _feed(self, tok):
        """One step: tok (an int, or the previous argmax still on the device)
        in, the next token's argmax out, on the device."""
        import torch

        st = self.st
        last = (
            tok.view(1)
            if isinstance(tok, torch.Tensor)
            else torch.tensor([tok], device=self.m.device)
        )
        self.feeds += 1
        return st.forward_async(last=last).argmax(-1)

    def propose(self, context: list[int], k: int, limit=None) -> list[int]:
        import torch

        timed = self.times is not None
        pending = context[self.cur :]
        t0 = time.perf_counter() if timed else 0.0
        nxt = None
        if self.merge and len(pending) == 2:
            nxt = self._feed_two(pending)
            pending_fed = []
        else:
            pending_fed = pending
        for t in pending_fed:
            nxt = self._feed(t)
        if timed:
            int(nxt)  # waits for the device
        steps = []
        prev = time.perf_counter() if timed else 0.0
        t1 = prev
        out = [nxt]
        while len(out) < k:
            nxt = self._feed(out[-1])
            out.append(nxt)
            if timed:
                int(nxt)
                now = time.perf_counter()
                steps.append(now - prev)
                prev = now
        self.cur = len(context) + k - 1
        if timed:
            self.times.append((len(pending), t1 - t0, steps))
        # one wait for all k tokens when not timing each forward
        return torch.stack([o.view(()) for o in out]).tolist()

    def commit(self, n: int):
        """Keep only the first n context tokens (n <= cur)."""
        if n < self.cur:
            self.st.true_len[0] = n
            self.st._lens_t[0] = n
            self.cur = n


class GraphedVerifier:
    """The target model's verify forward through the CUDA-graphed decode
    step: one row in a SpecGraphState (server/spec_graph.py), whose step
    feeds the round's 1 + k tokens as virtual rows over the row's own block
    table, so verifying a draft is one replay. start() prefills the prompt
    and returns the state's greedy first token; verify() returns the argmax
    after each token fed; commit(n) keeps the first n tokens. Off CUDA the
    state takes its eager fused step, token for token the same."""

    def __init__(
        self,
        model,
        max_ctx: int = 4096,
        block_size: int = 16,
        max_k: int = 6,
        compile: bool = False,
    ):
        from .kernels.paged_attention_triton import (
            use_triton_attention,
            warm_decode_kernels,
        )
        from .spec_graph import SpecGraphState

        self.m = model
        self.max_ctx = max_ctx
        self.budget = 1024  # tokens to reserve past the prompt, set per request
        self.cur = 0
        self.feeds = 0  # verify steps asked for
        # the virtual rows need the KV write and attention as separate
        # launches (spec_graph's docstring): the fused rotary launch stays off
        self._prev_attn = use_triton_attention(model.model, fused_rope=False)
        warm_decode_kernels(model.model, block_size=block_size)
        self.st = SpecGraphState(
            model,
            num_blocks=max_ctx // block_size + 2,
            block_size=block_size,
            draft=max_k,
            max_batch=1,
            graph_compile=compile,
        )

    @property
    def graph_steps(self) -> int:
        return self.st.graph_steps

    def release(self):
        """The model's own attention back, for eager forwards in between."""
        from .kernels.paged_attention_triton import restore_attention

        restore_attention(self.m.model, self._prev_attn)

    def acquire(self):
        from .kernels.paged_attention_triton import use_triton_attention

        use_triton_attention(self.m.model, fused_rope=False)

    def start(self, ids: list[int]) -> int:
        from .request import Request, SamplingParams

        st = self.st
        if st.size:
            st.evict(list(range(st.size)))
        room = self.max_ctx - len(ids) - 2
        if room < 2:
            raise ValueError(f"prompt of {len(ids)} tokens leaves the verifier no room")
        r = Request(
            0,
            "",
            SamplingParams(
                max_tokens=min(self.budget, room), temperature=0.0, ignore_eos=True
            ),
            prompt_ids=list(ids),
        )
        r.status = "queued"
        st.add([r])
        self.cur = len(ids)
        return r.output_tokens[0]

    def verify(self, tokens: list[int]) -> list[int]:
        """tokens[0] at the row's length, the rest after it: the argmax after
        each (one wait for the device)."""
        n = len(tokens)
        pos = list(range(self.cur, self.cur + n))
        self.feeds += 1
        preds = self.st._verify(list(tokens), pos, [0] * n)
        self.cur += n
        self.st.true_len[0] = self.cur
        return preds

    def commit(self, n: int):
        """Keep the first n tokens (n <= cur); KV past it is rewritten when
        those positions are fed again."""
        self.cur = n
        self.st.true_len[0] = n
        if self.st._lens_t is not None:
            self.st._lens_t[0] = n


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
        lookup: int = 0,
        lookup_max: int = 10,
        adapt: bool = True,
        profile: bool = False,
        draft_graph=False,
        verify_graph=False,
        graph_compile: bool = False,
        merge_catchup: bool = False,
        **_ignored,
    ):
        super().__init__(model, on_finish, on_token, on_event)
        if (
            draft_model is None
            and drafter_factory is None
            and draft_graph
            in (
                False,
                True,
            )
        ):
            raise ValueError("spec_draft needs a draft model (serve.py --draft-model)")
        self.draft_model = draft_model
        # draft_graph=True: the draft model steps through the CUDA-graphed
        # decode path (GraphedDrafter), one drafter for the engine's life.
        # graph_compile=True records torch.compile'd layers in the graphed
        # drafter and verifier this engine builds; merge_catchup=True feeds
        # the drafter's two catch-up tokens in one step. Both off by default,
        # and neither touches a drafter or verifier passed in
        self.graphed = None
        if drafter_factory is None and draft_graph:
            # True builds one; a GraphedDrafter passed in is shared (a bench
            # making many engines pays for one capture)
            self.graphed = (
                draft_graph
                if isinstance(draft_graph, GraphedDrafter)
                else GraphedDrafter(
                    draft_model, compile=graph_compile, merge_catchup=merge_catchup
                )
            )
            one = (
                HybridDrafter(self.graphed, lookup, lookup_max)
                if lookup
                else self.graphed
            )

            def drafter_factory():
                return one

        if drafter_factory is None:
            if lookup:

                def drafter_factory():
                    return HybridDrafter(GreedyDrafter(draft_model), lookup, lookup_max)

            else:

                def drafter_factory():
                    return GreedyDrafter(draft_model)

        self.drafter_factory = drafter_factory
        # verify_graph=True: the target verifies each round through the
        # graphed decode step (GraphedVerifier); a GraphedVerifier passed in
        # is shared (a bench making many engines pays for one capture)
        self.verifier = None
        if verify_graph:
            self.verifier = (
                verify_graph
                if isinstance(verify_graph, GraphedVerifier)
                else GraphedVerifier(model, max_k=max_k, compile=graph_compile)
            )
            self.verifier.release()  # acquired per request, released after
        self.max_k = max_k
        self.start_k = min(start_k, max_k)
        # adapt=False keeps every draft at start_k (a fixed-length policy,
        # for bench/spec_draft_profile_summary.py); profile=True records one
        # entry per round in self.rounds and times the drafter's forwards
        self.adapt = adapt
        self.profile = profile
        self.rounds: list[dict] = []
        self.start_s = 0.0  # profile: the drafter's own prefill of each prompt
        # instrumentation
        self.forwards = 0
        self.committed = 0
        self.proposed = 0
        self.accepted = 0
        self.fallback = 0
        self.lookup_rounds = 0
        self.lookup_proposed = 0
        self.lookup_accepted = 0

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

        speculate = sp.greedy and req.constraint is None
        # the graphed states hold max_ctx tokens a row: a request that could
        # run past it takes the eager decode instead of failing mid-request
        caps = [g.max_ctx for g in (self.verifier, self.graphed) if g is not None]
        if speculate and caps and len(ids) + max_new + self.max_k + 2 > min(caps):
            speculate = False
        ver = self.verifier if speculate else None
        if ver is not None:
            ver.acquire()
            try:
                return self._speculate(req, ids, ver)
            finally:
                ver.release()
        logits, cache, cur = m.prefill(ids)
        self.forwards += 1
        tok = _sample_one(logits, req)
        m.sync()
        req.first_token_time = time.perf_counter()
        self._emit("first_token", req)
        self._push(req, tok)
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

        state = {"cache": cache}

        def step(tokens):
            logits, state["cache"], _ = m.decode_many(tokens, state["cache"], cur0[0])
            return logits.argmax(-1).tolist()  # waits for the device

        def keep(n):
            cur0[0] = n
            m.crop_cache(state["cache"], n)

        cur0 = [cur]
        return self._rounds(req, ids, tok, cur, step, keep)

    def _speculate(self, req: Request, ids: list[int], ver: GraphedVerifier):
        """The greedy path with the target's verify through the graph: the
        verifier's prefill gives the first token, each round is one step."""
        ver.budget = req.sampling.max_tokens + self.max_k + 2
        self.forwards += 1
        tok = ver.start(ids)
        req.first_token_time = time.perf_counter()
        self._emit("first_token", req)
        self._push(req, tok)
        return self._rounds(req, ids, tok, len(ids), ver.verify, ver.commit)

    def _rounds(self, req: Request, ids, tok: int, cur: int, step, keep):
        """Draft, verify, commit until done. step(tokens) is the target's
        argmax after each token fed at cur; keep(n) drops what is past n."""
        sp = req.sampling
        max_new = sp.max_tokens
        eos = self.model.eos_id
        drafter = self.drafter_factory()
        prof = self.profile
        first_round = len(self.rounds)
        if prof:
            inner = getattr(drafter, "inner", drafter)
            if hasattr(inner, "times"):
                inner.times = []
        elif self.graphed is not None:
            self.graphed.times = None  # the one drafter outlives a request
        t_start = time.perf_counter() if prof else 0.0
        if self.graphed is not None:
            # blocks are reserved at admit: the request, its longest draft
            self.graphed.budget = max_new + self.max_k + 2
        drafter.start(ids)
        if prof:
            getattr(self.draft_model, "sync", lambda: None)()
            self.start_s += time.perf_counter() - t_start
        context = ids + [tok]  # context[cur] = tok: committed, not in the target cache
        k = self.start_k
        while req.num_output < max_new:
            if not sp.ignore_eos and tok == eos:
                break
            if self._dead(req):
                break
            remaining = max_new - req.num_output - 1  # -1: the target's own token
            t0 = time.perf_counter() if prof else 0.0
            draft = (
                drafter.propose(context, min(k, remaining), limit=remaining)
                if remaining > 0
                else []
            )
            src = getattr(drafter, "last_source", "model")
            t1 = time.perf_counter() if prof else 0.0
            preds = step([context[cur]] + draft)
            self.forwards += 1
            self.proposed += len(draft)
            t2 = time.perf_counter() if prof else 0.0
            acc = 0
            while acc < len(draft) and draft[acc] == preds[acc]:
                acc += 1
            self.accepted += acc
            if src == "lookup":
                self.lookup_rounds += 1
                self.lookup_proposed += len(draft)
                self.lookup_accepted += acc
            committed = draft[:acc] + [preds[acc]]
            cur += 1 + acc
            keep(cur)
            # the drafter holds context + draft[:-1]; draft[:acc] is committed
            drafter.commit(len(context) + min(acc, max(0, len(draft) - 1)))
            if draft and src == "model" and self.adapt:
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
            if prof:
                self.rounds.append(
                    {
                        "req": req.id,
                        "drafted": len(draft),
                        "accepted": acc,
                        "src": src,
                        "draft_s": t1 - t0,
                        "verify_s": t2 - t1,
                        "round_s": time.perf_counter() - t0,
                    }
                )
        if prof:
            inner = getattr(drafter, "inner", drafter)
            # the drafter ran once per round that drafted from the model
            ran = [
                r
                for r in self.rounds[first_round:]
                if r["drafted"] and r["src"] == "model"
            ]
            times = getattr(inner, "times", None) or []
            if len(ran) == len(times):
                for r, tm in zip(ran, times):
                    r["catchup_tokens"], r["catchup_s"], r["step_s"] = tm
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
            "lookup_rounds": self.lookup_rounds,
            "lookup_proposed": self.lookup_proposed,
            "lookup_accepted": self.lookup_accepted,
            "draft_graph_steps": self.graphed.graph_steps if self.graphed else 0,
            "draft_feeds": self.graphed.feeds if self.graphed else 0,
            "draft_merged": self.graphed.merged if self.graphed else 0,
            "verify_graph_steps": self.verifier.graph_steps if self.verifier else 0,
            "verify_feeds": self.verifier.feeds if self.verifier else 0,
        }


class HybridDrafter:
    """Prompt lookup first; the draft model only on a miss."""

    def __init__(self, inner, ngram: int = 3, lookup_max: int = 10):
        self.inner = inner
        self.ngram = ngram
        self.lookup_max = lookup_max
        self.last_source = "model"

    def start(self, ids: list[int]):
        self.inner.start(ids)

    def propose(self, context: list[int], k: int, limit=None) -> list[int]:
        cap = self.lookup_max if limit is None else min(self.lookup_max, limit)
        hit = prompt_lookup(context, self.ngram, cap)
        if hit:
            self.last_source = "lookup"
            return hit
        self.last_source = "model"
        return self.inner.propose(context, k)

    def commit(self, n: int):
        self.inner.commit(n)


ENGINES["spec_draft"] = DraftSpecEngine
