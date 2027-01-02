"""Serving engines. Naive baseline plus StaticBatchEngine and
ContinuousBatchEngine behind the same interface.

Each engine runs a worker thread pulling from a thread-safe queue, so the load
generator (submitting on a real wall clock) is decoupled from how the engine
schedules. Only the worker loop changes between naive / static / continuous.
"""

from __future__ import annotations

import os
import queue
import threading
import time

from .batched import BatchState
from .model import ModelRunner, sample
from .request import Request

_SENTINEL = object()

# Both rules are on by default since the L4 run that measured them together
# (docs/l4_packed.md#result); set the variable to 0 to turn one off.
# NANOSERVE_PREFILL_FIRST: a pass that admitted requests goes straight back
# to admission, without a decode step, when more requests arrived during its
# prefill and no row in the batch has decoded yet (PagedContinuousEngine).
PREFILL_FIRST = os.environ.get("NANOSERVE_PREFILL_FIRST", "1") == "1"
# NANOSERVE_SKIP_IDLE_STEP: with overlapped decode, do not issue step N+1
# when every row in the batch reaches its length limit at step N
# (docs/l4_pf_serve.md#where-the-step-went)
SKIP_IDLE_STEP = os.environ.get("NANOSERVE_SKIP_IDLE_STEP", "1") == "1"


class Engine:
    name = "base"

    def __init__(
        self, model: ModelRunner, on_finish=None, on_token=None, on_event=None
    ):
        self.model = model
        self.on_finish = on_finish or (lambda r: None)
        # on_token(req, token) streams each generated token; None = no streaming
        # (and no per-token overhead on the benchmark path). on_event(name, req)
        # is the structured-logging hook; None = silent.
        self.on_token = on_token
        self.on_event = on_event
        self._q: "queue.Queue" = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        # request id -> final status for requests to drop mid-flight:
        # "cancelled" (client gone), or "done" (the service saw a stop
        # sequence and ends the request cooperatively)
        self._cancelled: dict[int, str] = {}
        # ids submitted and not finished: a cancel for any other id is dropped
        self._live: set[int] = set()
        self._has_deadlines = False

    def submit(self, req: Request):
        req.arrival_time = time.perf_counter()
        req.status = "queued"
        if req.deadline is not None:
            self._has_deadlines = True
        self._emit("queued", req)
        with self._lock:
            self._live.add(req.id)
        self._q.put(req)

    @property
    def on_finish(self):
        """What the worker calls once per request, when it is done with it:
        `_forget_and_report`, which ends with the callback assigned here."""
        return self._forget_and_report

    @on_finish.setter
    def on_finish(self, callback):
        self._callback = callback

    def _forget_and_report(self, req: Request):
        """Forget the id, with any cancel that came too late to reap: a client
        that hangs up as its last token is written would otherwise leave an
        entry no pass removes, and a decode step is retired early, without
        its overlap, while there is one."""
        with self._lock:
            self._live.discard(req.id)
            self._cancelled.pop(req.id, None)
        self._callback(req)

    def cancel(self, req_id: int, status: str = "cancelled"):
        """Ask the engine to drop a request mid-flight (e.g. the client hung
        up). Idempotent; the worker reaps it on its next iteration and returns
        its KV blocks to the free list. status="done" ends a request that
        finished for a reason the engine does not know about (a stop
        sequence matched by the service). No effect on a request that has
        finished."""
        with self._lock:
            if req_id in self._live:
                self._cancelled.setdefault(req_id, status)

    def start(self):
        def _guarded():
            try:
                self._run()
            except Exception:
                # a worker that dies silently strands every queued request
                # behind a timeout with no clue; make the crash loud
                import traceback

                print(f"[engine {self.name}] worker crashed:", flush=True)
                traceback.print_exc()

        self._thread = threading.Thread(target=_guarded, daemon=True)
        self._thread.start()

    def stop(self):
        self._q.put(_SENTINEL)
        if self._thread:
            self._thread.join()

    def _run(self):
        raise NotImplementedError

    # --- request-lifecycle helpers (used by the continuous/paged workers) ---
    def _emit(self, event: str, req: Request):
        if self.on_event:
            self.on_event(event, req)

    def _skip_before_admit(self, req: Request, now: float) -> bool:
        """A queued request that was cancelled or expired before it ever ran:
        finalize it in place (release its waiter) and don't admit it."""
        with self._lock:
            hit = self._cancelled.pop(req.id, None)
        if hit:
            req.status = hit
        elif req.deadline is not None and now >= req.deadline:
            req.status = "timeout"
        else:
            return False
        req.finish_time = now
        self._emit(req.status, req)
        self.on_finish(req)
        return True

    def _collect_dead(self, state, now: float) -> list[int]:
        """Active rows to evict mid-batch because they were cancelled or ran
        past their deadline. Sets status/finish_time; the caller on_finish()es
        and evict()s them, which frees their KV blocks. Fast-paths to nothing
        when no request is cancelled and none carry a deadline, so the plain
        benchmark path pays no cost."""
        with self._lock:
            if not self._cancelled and not self._has_deadlines:
                return []
            cancelled = dict(self._cancelled)
        dead = []
        for i in range(state.size):
            if not state.active[i]:
                continue
            r = state.reqs[i]
            if r.id in cancelled:
                r.status = cancelled[r.id]
            elif r.deadline is not None and now >= r.deadline:
                r.status = "timeout"
            else:
                continue
            r.finish_time = now
            dead.append(i)
        if dead:
            with self._lock:
                for i in dead:
                    self._cancelled.pop(state.reqs[i].id, None)
        return dead


def _sample_one(logits, req: Request) -> int:
    """sample() for one request, through its decoding constraint if any."""
    c = req.constraint
    if c is not None:
        c.apply(logits[0])
    tok = sample(logits, req.sampling)
    if c is not None:
        c.advance(tok)
    return tok


class NaiveEngine(Engine):
    """One request start-to-finish, then the next. No overlap. The baseline
    every later number is measured against."""

    name = "naive"

    def _run(self):
        while True:
            item = self._q.get()
            if item is _SENTINEL:
                return
            self._process(item)

    def _process(self, req: Request):
        req.schedule_time = time.perf_counter()
        ids = req.input_ids(self.model)
        req.prompt_len = len(ids)

        logits, kv, cur = self.model.prefill(ids)
        tok = _sample_one(logits, req)
        self.model.sync()
        req.first_token_time = time.perf_counter()
        req.output_tokens.append(tok)

        while req.num_output < req.sampling.max_tokens:
            if not req.sampling.ignore_eos and tok == self.model.eos_id:
                break
            logits, kv, cur = self.model.decode(tok, kv, cur)
            tok = _sample_one(logits, req)
            req.output_tokens.append(tok)

        self.model.sync()
        req.finish_time = time.perf_counter()
        self.on_finish(req)


class StaticBatchEngine(Engine):
    """Collect up to `batch_size` requests (waiting at most `max_wait`), run
    them together, and don't start the next batch until *every* sequence in
    the current one finishes. Short sequences sit burning GPU while the longest
    one finishes: the classic static-batching waste."""

    name = "static"

    def __init__(
        self, model, on_finish=None, batch_size: int = 8, max_wait: float = 0.05
    ):
        super().__init__(model, on_finish)
        self.batch_size = batch_size
        self.max_wait = max_wait
        self.state = BatchState(model)

    def _run(self):
        stop_after = False
        while True:
            first = self._q.get()
            if first is _SENTINEL:
                return
            first.schedule_time = time.perf_counter()
            batch = [first]
            deadline = time.perf_counter() + self.max_wait
            while len(batch) < self.batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    item = self._q.get(timeout=remaining)
                except queue.Empty:
                    break
                if item is _SENTINEL:
                    stop_after = True
                    break
                item.schedule_time = time.perf_counter()
                batch.append(item)

            self.state.add(batch)
            while self.state.any_active:
                for i in self.state.step():
                    self.on_finish(self.state.reqs[i])
            self.state.evict(list(range(self.state.size)))
            if stop_after:
                return


class ContinuousBatchEngine(Engine):
    """Iteration-level scheduling. Every decode step: evict whatever finished
    and admit whatever is waiting, up to `max_batch` concurrent sequences. A
    slot freed by a short request is filled immediately instead of idling,
    which is what continuous batching buys."""

    name = "continuous"

    def __init__(
        self, model, on_finish=None, on_token=None, on_event=None, max_batch: int = 16
    ):
        super().__init__(model, on_finish, on_token, on_event)
        self.max_batch = max_batch
        self.state = BatchState(model)

    def _run(self):
        stop = False
        while True:
            room = self.max_batch - self.state.size
            newcomers = []

            # nothing running and nothing queued -> block for the next arrival
            if self.state.size == 0 and self._q.empty():
                item = self._q.get()
                if item is _SENTINEL:
                    return
                newcomers.append(item)
                room -= 1

            while room > 0:  # drain whatever else is waiting, without blocking
                try:
                    item = self._q.get_nowait()
                except queue.Empty:
                    break
                if item is _SENTINEL:
                    stop = True
                    break
                newcomers.append(item)
                room -= 1

            # skip anything cancelled/expired while it sat in the queue
            now = time.perf_counter()
            newcomers = [r for r in newcomers if not self._skip_before_admit(r, now)]
            for r in newcomers:
                r.schedule_time = time.perf_counter()
                r.status = "running"
                self._emit("scheduled", r)
            if newcomers:
                self.state.add(newcomers)
                for r in newcomers:
                    self._emit("first_token", r)
                    if self.on_token:
                        self.on_token(r, r.output_tokens[-1])

            # evict cancelled / timed-out sequences mid-batch, freeing their KV
            # blocks *before* we notify the caller, so a watcher that wakes on
            # completion always sees the pool already reclaimed.
            dead = self._collect_dead(self.state, time.perf_counter())
            if dead:
                dead_reqs = [self.state.reqs[i] for i in dead]
                self.state.evict(dead)
                for r in dead_reqs:
                    self._emit(r.status, r)
                    self.on_finish(r)

            if self.state.size > 0:
                finished = sorted(self.state.step())
                if self.on_token:
                    for i in range(self.state.size):
                        r = self.state.reqs[i]
                        self.on_token(r, r.output_tokens[-1])
                done_reqs = [self.state.reqs[i] for i in finished]
                if finished:
                    self.state.evict(finished)
                for r in done_reqs:
                    r.status = "done"
                    self._emit("finish", r)
                    self.on_finish(r)

            if stop and self.state.size == 0 and self._q.empty():
                return


def graph_buckets_for(max_batch: int) -> list[int]:
    """CUDA-graph batch buckets: powers of two up to max_batch, plus
    max_batch itself. A batch replays the smallest bucket that holds it
    (padded rows hit a scratch block). The list used to stop at 16 whatever
    max_batch was, so at --max-batch 32 every batch above 16 ran the eager
    fused step: on a T4 that was TPOT 47.9 ms against vLLM's 25.0 at
    concurrency 32 (results/compare_t4_vllm_first.json)."""
    out, b = [], 1
    while b < max_batch:
        out.append(b)
        b *= 2
    out.append(max_batch)
    return out


class PagedContinuousEngine(Engine):
    """Continuous batching whose KV lives in a paged block pool. Same admit/
    evict scheduling as ContinuousBatchEngine, but admission is gated by the
    block budget: a request waits (backpressure) until the pool can hold its
    reserved span. Under memory pressure it admits more concurrent sequences
    than a contiguous cache would."""

    name = "paged"

    def __init__(
        self,
        model,
        on_finish=None,
        on_token=None,
        on_event=None,
        max_batch: int = 16,
        num_blocks: int = 4096,
        block_size: int = 16,
        fused: bool = False,
        alloc_backend: str = "py",
        graphs: bool = False,
        prefix_cache: bool = False,
        overlap: bool = False,
        graph_compile: bool = False,
        merge_proj: bool | None = None,
        gemv: str | dict | None = None,
        graph_prefill_default: bool = False,
    ):
        super().__init__(model, on_finish, on_token, on_event)
        from . import decode_gemm
        from .paged_exec import PagedBatchState

        self.max_batch = max_batch
        self.prefill_first = PREFILL_FIRST
        self.skip_idle_step = SKIP_IDLE_STEP
        # issue decode step N+1 before reading step N's tokens, so the host
        # work between steps (token callbacks, finish handling, the next
        # step's input prep) overlaps the GPU instead of idling it
        self.overlap = overlap
        if fused:
            # decode attention reads the paged pool directly (Triton kernel on
            # CUDA); switches the model's attention implementation over and
            # compiles every split variant now, not inside a request's ITL
            from .kernels import fused_rope_attention as fra
            from .kernels.paged_attention_triton import (
                use_triton_attention,
                warm_decode_kernels,
            )

            # rotary, the KV write and attention in one launch per layer:
            # as NANOSERVE_FUSED_ATTN says, and on when it is unset and the
            # model is on CUDA (docs/fused_default.md)
            self._prev_attn_impl = use_triton_attention(
                model.model,
                fused_rope=fra.FUSED_ATTN or fra.engine_default(model),
            )
            warm_decode_kernels(model.model, block_size=block_size)
        # merged q/k/v and gate/up, and the skinny-GEMM dispatch table
        # (server/decode_gemm.py). Merging is off unless asked for, by kwarg
        # or NANOSERVE_MERGE_PROJ; the table follows the kwarg, else
        # NANOSERVE_GEMV_TABLE, and with both unset a Tesla T4 runs the T4
        # table (docs/gemv_default.md). Applied before the state so CUDA
        # graphs capture the merged forward.
        self.decode_gemm = decode_gemm.apply(model, merge=merge_proj, gemv=gemv)
        self.state = PagedBatchState(
            model,
            num_blocks=num_blocks,
            block_size=block_size,
            fused=fused,
            alloc_backend=alloc_backend,
            graphs=graphs,
            graph_buckets=graph_buckets_for(max_batch),
            prefix_cache=prefix_cache,
            graph_compile=graph_compile,
            graph_prefill_default=graph_prefill_default,
        )
        from .loopprof import LoopProf

        self._loop_prof = LoopProf.from_env()

    def stop(self):
        super().stop()
        self.decode_gemm.undo()

    def _wants_admit(self, pending: list[Request]) -> bool:
        return bool(pending) and self.state.size < self.max_batch

    def _all_end_next(self) -> bool:
        """Whether every active row reaches its length limit with the step in
        flight. Its token is not yet appended, so a row ends there when it
        is one token short of max_tokens. Length is the latest a row can
        end (EOS and stops end it sooner), so when this holds the batch
        ends at that step and a step issued after it would make nothing."""
        st = self.state
        return all(
            not st.active[i] or r.num_output + 1 >= r.sampling.max_tokens
            for i, r in enumerate(st.reqs)
        )

    def _admit_again(self, newly: list[Request], stop: bool) -> bool:
        """Prefill first: after a pass that admitted requests, go back to
        admission instead of taking a decode step when more requests arrived
        during the prefill, the batch has room, and no row has decoded yet
        (each holds only its first token). A burst whose first request
        arrives alone is then admitted in two prefills with no decode step
        between them; the step cost the rest of the burst one step of time
        to first token (docs/l4_admit.md). A row that has started decoding
        never loses a step to this, and each skipped step admits at least
        one request, so the skips are bounded by the batch size."""
        return (
            bool(newly)
            and not stop
            and not self._q.empty()
            and self.state.size < self.max_batch
            and all(len(r.output_tokens) == 1 for r in self.state.reqs)
        )

    def _deliver(self, got: list[int], finished: list[int]) -> None:
        """Token callbacks for the rows that got a token, then evict and
        finish the rows that are done."""
        if self.on_token:
            for i in got:
                r = self.state.reqs[i]
                self.on_token(r, r.output_tokens[-1])
        finished = sorted(finished)
        done_reqs = [self.state.reqs[i] for i in finished]
        if finished:
            self.state.evict(finished)
        for r in done_reqs:
            r.status = "done"
            self._emit("finish", r)
            self.on_finish(r)

    def _run(self):
        stop = False
        pending: list[Request] = []
        inflight = None  # overlap: a decode step issued but not yet retired
        while True:
            if self.state.size == 0 and not pending and self._q.empty():
                item = self._q.get()
                if item is _SENTINEL:
                    if self._loop_prof is not None:
                        self._loop_prof.dump()
                    return
                pending.append(item)
            while not self._q.empty() and len(pending) < self.max_batch:
                item = self._q.get_nowait()
                if item is _SENTINEL:
                    stop = True
                    break
                pending.append(item)

            # drop anything cancelled/expired before it was ever admitted
            now = time.perf_counter()
            t_admit = now
            pending = [r for r in pending if not self._skip_before_admit(r, now)]

            # the batch can change only with no step in flight
            if inflight is not None and (
                stop
                or self._wants_admit(pending)
                or self._cancelled
                or self._has_deadlines
            ):
                self._deliver(*self.state.retire(inflight))
                inflight = None

            # admit whatever currently fits in the block budget, as ONE
            # batched prefill. Admitting one request per add() call ran a
            # separate B=1 prefill for each pending request, so at
            # concurrency 32 every client waited for all 32 prefills before
            # its first token (measured TTFT p50 2.1 s vs 0.1 s for
            # llama.cpp, 0.57 s vs 0.27 s at concurrency 8). The budget is
            # tallied against the whole-span reservation of each admitted
            # request, so the batch cannot overdraw the pool.
            still, newly = [], []
            alloc = self.state.alloc
            budget = alloc.num_free
            bank = getattr(self.model, "lora", None)
            for req in pending:
                if req.adapter and (bank is None or not bank.has(req.adapter)):
                    # unloaded between submit and admission (or never loaded)
                    req.status = "rejected"
                    req.finish_time = time.perf_counter()
                    self._emit("rejected", req)
                    self.on_finish(req)
                    continue
                room = self.state.size + len(newly) < self.max_batch
                need = alloc.blocks_for(
                    len(req.input_ids(self.model)) + req.sampling.max_tokens
                )
                fits = need <= budget
                empty = self.state.size == 0 and not newly and not still
                if not fits and empty:
                    # the batch is empty, so the pool is fully free, and the
                    # request still does not fit: its reservation exceeds the
                    # whole pool and it can never run. Reject it now. The old
                    # behavior force-admitted it "to guarantee progress",
                    # which raised OutOfBlocks inside the engine thread and
                    # wedged every request queued behind it.
                    req.status = "rejected"
                    req.finish_time = time.perf_counter()
                    self._emit("rejected", req)
                    self.on_finish(req)
                    continue
                if room and fits:
                    req.schedule_time = time.perf_counter()
                    req.status = "running"
                    self._emit("scheduled", req)
                    newly.append(req)
                    budget -= need
                else:
                    still.append(req)
            pending = still
            if newly:
                self.state.add(newly)
                t_added = time.perf_counter()
                for r in newly:
                    r.added_time = t_added
            for r in newly:
                self._emit("first_token", r)
                if self.on_token:
                    self.on_token(r, r.output_tokens[-1])

            if self.prefill_first and self._admit_again(newly, stop):
                continue

            # evict cancelled / timed-out sequences mid-batch, freeing their KV
            # blocks *before* we notify the caller (watcher sees pool reclaimed).
            t_evict = time.perf_counter()
            dead = self._collect_dead(self.state, t_evict)
            if dead:
                dead_reqs = [self.state.reqs[i] for i in dead]
                self.state.evict(dead)
                for r in dead_reqs:
                    self._emit(r.status, r)
                    self.on_finish(r)

            if self.state.size > 0:
                batch = self.state.size
                t_step = time.perf_counter()
                st = self.state
                drained = None
                if self.overlap and st.can_overlap():
                    f = inflight if inflight is not None else st.launch()
                    inflight = None
                    idle = self.skip_idle_step and self._all_end_next()
                    if not (
                        stop
                        or idle
                        or self._wants_admit(pending)
                        or not self._q.empty()
                    ):
                        inflight = st.launch(f)
                    got, finished = st.retire(f)
                    if finished and inflight is not None:
                        # the step in flight also ran the finished rows; drain
                        # it so they can be evicted (their samples are dropped)
                        drained = st.retire(inflight)
                        inflight = None
                else:
                    finished = st.step()
                    got = list(range(st.size))
                t_tok = time.perf_counter()
                if drained is None:
                    self._deliver(got, finished)
                else:
                    if self.on_token:
                        # step N's tokens first; rows that also got a token
                        # in the drained step have it one from the end
                        again = set(drained[0])
                        for i in got:
                            r = st.reqs[i]
                            self.on_token(r, r.output_tokens[-2 if i in again else -1])
                    self._deliver(drained[0], finished + drained[1])
                t_fin = time.perf_counter()
                if self._loop_prof is not None:
                    self._loop_prof.record(
                        batch,
                        admit=t_evict - t_admit,
                        evict=t_step - t_evict,
                        step=t_tok - t_step,
                        deliver=t_fin - t_tok,
                    )

            if stop and self.state.size == 0 and not pending and self._q.empty():
                if self._loop_prof is not None:
                    self._loop_prof.dump()
                return


class FusedPagedEngine(PagedContinuousEngine):
    """Paged engine with the no-gather decode path: Triton kernel over the
    pool on CUDA, gather fallback elsewhere. Separate name so benchmarks can
    compare it against the gather-based paged engine directly.

    Switching the attention implementation mutates the shared model, so stop()
    restores the previous implementation; otherwise every engine constructed
    after this one in the same process would silently run the kernel too."""

    name = "paged_fused"

    def __init__(
        self,
        model,
        on_finish=None,
        on_token=None,
        on_event=None,
        max_batch: int = 16,
        num_blocks: int = 4096,
        block_size: int = 16,
        alloc_backend: str = "py",
        graphs: bool = False,
        overlap: bool = True,
        graph_compile: bool = False,
        merge_proj: bool | None = None,
        gemv: str | dict | None = None,
        prefix_cache: bool = False,
        graph_prefill_default: bool = False,
    ):
        super().__init__(
            model,
            on_finish,
            on_token,
            on_event,
            max_batch=max_batch,
            num_blocks=num_blocks,
            block_size=block_size,
            fused=True,
            alloc_backend=alloc_backend,
            graphs=graphs,
            prefix_cache=prefix_cache,
            overlap=overlap,
            graph_compile=graph_compile,
            merge_proj=merge_proj,
            gemv=gemv,
            graph_prefill_default=graph_prefill_default,
        )
        self._attn_model = model.model

    def stop(self):
        super().stop()
        from .kernels.paged_attention_triton import restore_attention

        restore_attention(self._attn_model, self._prev_attn_impl)


class GraphPagedEngine(FusedPagedEngine):
    """The fused engine with the decode step captured in CUDA graphs, one
    per batch bucket. Falls back to the plain fused step off-bucket. CUDA
    only; on CPU it quietly behaves like paged_fused."""

    name = "paged_fused_graph"

    def __init__(
        self,
        model,
        on_finish=None,
        on_token=None,
        on_event=None,
        max_batch: int = 16,
        num_blocks: int = 4096,
        block_size: int = 16,
        overlap: bool = True,
        graph_compile: bool = False,
        merge_proj: bool | None = None,
        gemv: str | dict | None = None,
        prefix_cache: bool = False,
    ):
        super().__init__(
            model,
            on_finish,
            on_token,
            on_event,
            max_batch=max_batch,
            num_blocks=num_blocks,
            block_size=block_size,
            graphs=True,
            prefix_cache=prefix_cache,
            overlap=overlap,
            graph_compile=graph_compile,
            merge_proj=merge_proj,
            gemv=gemv,
            # the prefill captured in CUDA graphs unless
            # NANOSERVE_GRAPH_PREFILL=0 (docs/gprefill_default_2.md)
            graph_prefill_default=True,
        )


class CompiledGraphPagedEngine(GraphPagedEngine):
    """paged_fused_graph with the captured step built from inductor-compiled
    decoder layers (kernels/graph_step.compiled_layers): the small ops
    between the GEMMs fused into Triton kernels. Capture takes longer (one
    compile per batch bucket). CUDA only; elsewhere it is paged_fused."""

    name = "paged_fused_graph_compiled"

    def __init__(self, model, *args, **kwargs):
        kwargs.setdefault("graph_compile", True)
        super().__init__(model, *args, **kwargs)


class InterleavedPagedEngine(Engine):
    """Two fused paged half-batches interleaved for a pipeline-sharded model.

    With layers split across GPUs, one batch runs the stages sequentially and
    each GPU idles while the other works (measured 36% mean utilization on
    the 7B two-T4 split). This engine keeps two half-batches at independent
    decode steps and issues their forwards back to back: CUDA queues both
    without waiting, so B's first stage runs on gpu0 while A's second stage
    runs on gpu1. Sampling, the sync point, happens after both are in
    flight. Single-GPU it degrades to two smaller batches (usually slower);
    it exists for the sharded case."""

    name = "paged_fused_pp2"

    def __init__(
        self,
        model,
        on_finish=None,
        on_token=None,
        on_event=None,
        max_batch: int = 16,
        num_blocks: int = 4096,
        block_size: int = 16,
        threaded: bool = False,
        graphs: bool = False,
    ):
        super().__init__(model, on_finish, on_token, on_event)
        from .kernels.paged_attention_triton import (
            use_triton_attention,
            warm_decode_kernels,
        )
        from .paged_exec import PagedBatchState

        self.max_batch = max_batch
        self._attn_model = model.model
        self._prev_attn = use_triton_attention(model.model)
        warm_decode_kernels(model.model, block_size=block_size)
        # each half-batch gets the FULL max_batch, doubling in-flight work.
        # Decode is weight-bandwidth-bound: interleaving the same total work
        # fills the bubble but not the throughput (each GPU still streams the
        # same bytes per emitted token); two full batches at independent
        # steps let each GPU emit max_batch tokens per half-weight read.
        self._half = max_batch
        self.states = [
            PagedBatchState(
                model,
                num_blocks=num_blocks // 2,
                block_size=block_size,
                fused=True,
                graphs=graphs,
            )
            for _ in range(2)
        ]
        self.state = self.states[0]  # cancel-path/tests poke .state
        self._threaded = threaded
        if threaded:
            from concurrent.futures import ThreadPoolExecutor

            self._pool_exec = ThreadPoolExecutor(max_workers=2)

    def stop(self):
        super().stop()
        from .kernels.paged_attention_triton import restore_attention

        restore_attention(self._attn_model, self._prev_attn)

    def _size(self):
        return sum(st.size for st in self.states)

    def _run(self):
        stop = False
        pending: list[Request] = []
        while True:
            if self._size() == 0 and not pending and self._q.empty():
                item = self._q.get()
                if item is _SENTINEL:
                    return
                pending.append(item)
            while not self._q.empty() and len(pending) < self.max_batch:
                item = self._q.get_nowait()
                if item is _SENTINEL:
                    stop = True
                    break
                pending.append(item)

            now = time.perf_counter()
            pending = [r for r in pending if not self._skip_before_admit(r, now)]

            still, newly = [], []
            for req in pending:
                # emptier half first, so the two stay balanced
                st = min(self.states, key=lambda s: s.size)
                room = st.size < self._half
                fits = st.can_admit(req)
                if not fits and self._size() == 0 and not still:
                    req.status = "rejected"
                    req.finish_time = time.perf_counter()
                    self._emit("rejected", req)
                    self.on_finish(req)
                    continue
                force = self._size() == 0 and not still
                if room and (fits or force):
                    req.schedule_time = time.perf_counter()
                    req.status = "running"
                    self._emit("scheduled", req)
                    st.add([req])
                    newly.append(req)
                else:
                    still.append(req)
            pending = still
            for r in newly:
                self._emit("first_token", r)
                if self.on_token:
                    self.on_token(r, r.output_tokens[-1])

            for st in self.states:
                dead = self._collect_dead(st, time.perf_counter())
                if dead:
                    dead_reqs = [st.reqs[i] for i in dead]
                    st.evict(dead)
                    for r in dead_reqs:
                        self._emit(r.status, r)
                        self.on_finish(r)

            live = [st for st in self.states if st.size > 0]
            if live:
                # one thread per half: v21 measured that back-to-back async
                # issue overlaps nothing because the step is python-issue
                # bound (walking 28 hooked layers costs CPU comparable to
                # the GPU stage). With two threads, each half's python runs
                # during the other half's GPU time; the GIL drops inside
                # every kernel launch and cross-device copy.
                ctxs = None
                if len(live) > 1 and not self._threaded:
                    ctxs = [st.graph_fill() for st in live]
                    if any(c is None for c in ctxs):
                        ctxs = None
                if ctxs is not None:
                    # phased round: every host-side fill for every half
                    # happens before any replay, then stage0 replays for
                    # all halves, then handoff+stage1 per half. No staged
                    # host-blocking copy lands between one half's stage0
                    # and the next half's, so cross-device overlap is
                    # limited only by what the probe measured the host
                    # can do.
                    for g, Bp, _B in ctxs:
                        g.replay0(Bp)
                    logits = []
                    for g, Bp, _B in ctxs:
                        g.handoff(Bp)
                        logits.append(g.replay1(Bp, _B)[:, -1, :])
                elif len(live) > 1 and self._threaded:
                    futs = [self._pool_exec.submit(st.forward_async) for st in live]
                    logits = [f.result() for f in futs]
                else:
                    logits = [st.forward_async() for st in live]
                for st, lg in zip(live, logits):
                    finished = sorted(st.finish_async(lg))
                    if self.on_token:
                        for i in range(st.size):
                            self.on_token(st.reqs[i], st.reqs[i].output_tokens[-1])
                    done_reqs = [st.reqs[i] for i in finished]
                    if finished:
                        st.evict(finished)
                    for r in done_reqs:
                        r.status = "done"
                        self._emit("finish", r)
                        self.on_finish(r)

            if stop and self._size() == 0 and not pending and self._q.empty():
                return


class ThreadedInterleavedEngine(InterleavedPagedEngine):
    """The interleaved engine with per-half issue threads (see _run)."""

    name = "paged_fused_pp2t"

    def __init__(
        self,
        model,
        on_finish=None,
        on_token=None,
        on_event=None,
        max_batch: int = 16,
        num_blocks: int = 4096,
        block_size: int = 16,
    ):
        super().__init__(
            model,
            on_finish,
            on_token,
            on_event,
            max_batch=max_batch,
            num_blocks=num_blocks,
            block_size=block_size,
            threaded=True,
        )


class CppPagedEngine(FusedPagedEngine):
    """The fused paged engine with block bookkeeping in nanoserve_core (the
    C++ allocator). Serving through it is the integration proof for the C++
    pillar: the replay harness shows the decisions match by hash, this shows
    the served tokens match. Requires the extension (make cpp)."""

    name = "paged_fused_cpp"

    def __init__(
        self,
        model,
        on_finish=None,
        on_token=None,
        on_event=None,
        max_batch: int = 16,
        num_blocks: int = 4096,
        block_size: int = 16,
    ):
        super().__init__(
            model,
            on_finish,
            on_token,
            on_event,
            max_batch=max_batch,
            num_blocks=num_blocks,
            block_size=block_size,
            alloc_backend="cpp",
        )


class ContinuousFusedEngine(ContinuousBatchEngine):
    """Continuous engine with decode attention through the Triton kernel
    (contiguous cache; the kernel replaces repeat_kv + SDPA for q_len == 1).
    Restores the model's attention implementation on stop()."""

    name = "continuous_fused"

    def __init__(
        self, model, on_finish=None, on_token=None, on_event=None, max_batch: int = 16
    ):
        super().__init__(model, on_finish, on_token, on_event, max_batch=max_batch)
        from .kernels.paged_attention_triton import (
            use_triton_attention,
            warm_decode_kernels,
        )

        self._attn_model = model.model
        self._prev_attn = use_triton_attention(model.model)
        warm_decode_kernels(model.model)

    def stop(self):
        super().stop()
        from .kernels.paged_attention_triton import restore_attention

        restore_attention(self._attn_model, self._prev_attn)


class GraphInterleavedEngine(InterleavedPagedEngine):
    """The interleave, now that it can work. The first attempt failed
    because the sharded step was 52 ms of python issue; the stage graphs cut
    issue to under 3 ms (measured 2.6), so issuing two graphed half-batches
    back to back finally overlaps stage0 of one with stage1 of the other,
    and both GPUs stream their weight halves concurrently instead of taking
    turns. The serial step floor is ~66 ms of weight reads; this targets
    half of it."""

    name = "paged_fused_pp2g"

    def __init__(
        self,
        model,
        on_finish=None,
        on_token=None,
        on_event=None,
        max_batch: int = 16,
        num_blocks: int = 4096,
        block_size: int = 16,
    ):
        super().__init__(
            model,
            on_finish,
            on_token,
            on_event,
            max_batch=max_batch,
            num_blocks=num_blocks,
            block_size=block_size,
            graphs=True,
        )


ENGINES = {
    NaiveEngine.name: NaiveEngine,
    StaticBatchEngine.name: StaticBatchEngine,
    ContinuousBatchEngine.name: ContinuousBatchEngine,
    PagedContinuousEngine.name: PagedContinuousEngine,
    FusedPagedEngine.name: FusedPagedEngine,
    ContinuousFusedEngine.name: ContinuousFusedEngine,
    CppPagedEngine.name: CppPagedEngine,
    GraphPagedEngine.name: GraphPagedEngine,
    CompiledGraphPagedEngine.name: CompiledGraphPagedEngine,
    InterleavedPagedEngine.name: InterleavedPagedEngine,
    GraphInterleavedEngine.name: GraphInterleavedEngine,
    ThreadedInterleavedEngine.name: ThreadedInterleavedEngine,
}
# SpeculativeEngine registers itself into ENGINES on import (see server/__init__)
