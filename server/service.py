"""HTTP inference service around the continuous-batching engine.

    POST /generate  {"prompt": "...", "max_tokens": 64}            -> {"text", ...}
    POST /generate  {"prompt": "...", "stream": true}              -> SSE token stream
    GET  /metrics   Prometheus-style text
    GET  /healthz   200 ok  (503 while draining)
    GET  /info      model, engine, device, effective dtype, quant, tp world size

Request lifecycle over raw throughput:

- Backpressure / load shedding: a request is admitted only while the engine
  queue is under a limit; past it the server returns 503 instead of letting the
  queue grow without bound and wrecking every request's latency.
- Cancellation on disconnect: a streaming client that hangs up makes the next
  write fail; the handler cancels the request, and the engine evicts it from the
  running batch mid-step and returns its KV blocks to the free list.
- Streaming backpressure: each stream has a bounded token buffer; a client that
  reads slower than the model generates overflows it and gets shed, rather than
  back-pressuring the shared batch.
- Timeouts: an optional per-request deadline; the engine evicts on breach.
- Graceful shutdown: `drain()` stops admitting and lets in-flight work finish.
- Structured logging: every request's lifecycle (queued -> scheduled ->
  first_token -> finished/cancelled/timeout) is traceable by id.
"""

from __future__ import annotations

import json
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler

from .constrained import (
    SchemaError,
    TokenConstraint,
    TokenMasker,
    VocabIndex,
    schema_key,
)
from .engine import ENGINES
from .request import Request, SamplingParams
from .stops import StopWatch
from .telemetry import Telemetry, new_span_id, new_trace_id, parse_traceparent

# prompt-lookup policy spec_cont and spec_graph serve unless told otherwise
DEFAULT_SPEC_LOOKUP = "earliest2-6"
# below this a temperature decodes greedily: the logits divided by it overflow
# and the softmax gives NaN, which the draw raises on; at this scale the draw
# is almost always the argmax anyway
MIN_TEMPERATURE = 0.01
# the most tokens one UTF-8 byte of a prompt can become, for a tokenizer that
# normalizes to any Unicode form and whose tokens are at least a byte each:
# NFC and NFD (Qwen's is NFC) lengthen a character by up to 3 times, NFKC and
# NFKD by up to 11 (U+FDFA, 3 bytes to 33)
TOKENS_PER_BYTE = 11
# engines that take prefix_cache: the paged state with the python allocator,
# gather or fused, graphed or not
PREFIX_ENGINES = (
    "paged",
    "paged_fused",
    "paged_fused_graph",
    "paged_fused_graph_compiled",
)


class _Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.accepted = 0
        self.completed = 0
        self.shed = 0
        self.cancelled = 0
        self.timed_out = 0
        self.out_tokens = 0
        self.ttft = deque(maxlen=256)  # recent TTFT (seconds)
        self.start = time.perf_counter()


_END = object()  # queued after a stream's last piece: the reader stops at once


class _Stream:
    """A live SSE connection's buffer: bounded token queue + a done signal."""

    __slots__ = ("done", "q", "req", "sent_role", "status")
    # how often the reader re-checks `done` when the queue is empty; with the
    # end marker it only matters when the marker could not be queued
    POLL = 0.25

    def __init__(self, maxbuf: int):
        self.q: queue.Queue = queue.Queue(maxsize=maxbuf)
        self.done = threading.Event()
        self.status = "running"
        self.req: Request | None = None
        self.sent_role = False  # chat stream: first delta carries the role

    def finish(self, status: str) -> None:
        """Mark the stream done and wake its reader. Setting `done` alone left
        the reader blocked in q.get until its poll timeout, so every streamed
        response closed up to POLL (250 ms) after its last token: about 4.6 ms
        per spec_graph step at concurrency 1 (earliest2-6, 54 steps per
        request; bench/hostprof.py, results/hostprof_mac_before.json). The
        status and `done` are set before the marker is queued: the reader may
        stop at the marker and read the status at once."""
        self.status = status
        self.done.set()
        try:
            self.q.put_nowait(_END)
        except queue.Full:
            pass  # a full buffer: the reader drains it, then sees `done`


class _Track:
    """Per-request token bookkeeping in the service: the ids seen so far, the
    incremental decode, the stop matcher, and the stream (if any) to feed.
    Created for every request that streams or carries stop sequences; the
    plain benchmark path (neither) pays nothing."""

    __slots__ = (
        "cut",
        "ids",
        "prefix",
        "read",
        "sent",
        "stop_ids",
        "stopped",
        "stream",
        "text",
        "watch",
    )

    def __init__(self, stop=(), stop_token_ids=(), stream: _Stream | None = None):
        self.ids: list[int] = []
        self.sent = 0  # characters released (no stop strings)
        self.text = ""  # decoded text of ids, up to the last whole character
        self.prefix = 0  # ids[prefix:read] is the window already in text
        self.read = 0
        self.watch = StopWatch(stop) if stop else None
        self.stop_ids = set(stop_token_ids)
        self.stream = stream
        self.cut: int | None = None  # output tokens kept when a stop hit
        self.stopped = False


def detok_step(model, tr: _Track) -> str:
    """Text of tr.ids so far, decoding only the tail since the last whole
    character instead of every id on every token (that was O(n^2) per
    request, on the engine thread, for every streaming row). Same text as
    decode(ids).rstrip(U+FFFD) for a byte-level tokenizer: the window starts
    at a character boundary, and a trailing partial character waits for its
    last byte."""
    prev = model.decode_text(tr.ids[tr.prefix : tr.read])
    new = model.decode_text(tr.ids[tr.prefix :])
    if len(new) > len(prev) and not new.endswith("\ufffd"):
        tr.text += new[len(prev) :]
        tr.prefix, tr.read = tr.read, len(tr.ids)
    return tr.text


def _tokens_before(model, ids: list[int], nchars: int) -> int:
    """Smallest n such that the first n tokens decode to at least nchars
    characters: the tokens that carry the text before a stop string."""
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(model.decode_text(ids[:mid])) >= nchars:
            hi = mid
        else:
            lo = mid + 1
    return lo


def finish_reason(req: Request) -> str | None:
    """OpenAI finish_reason for a finished request: 'length' when it hit
    max_tokens, 'stop' when it stopped on EOS, None when it never finished
    normally (cancelled / timeout / rejected)."""
    if req.status != "done":
        return None
    if req.stop_hit:
        return "stop"
    return "length" if req.num_output >= req.sampling.max_tokens else "stop"


def _prefill_buckets(state):
    gp = getattr(state, "_graph_prefill", None)
    return [list(b) for b in gp.buckets] if gp is not None else None


def _decode_gemm(engine) -> dict | None:
    h = getattr(engine, "decode_gemm", None)
    return h.report() if h is not None and hasattr(h, "report") else None


def _fused_flag(m):
    """kernels/fused_rope_attention.served_flag for the runner's model; None
    when the runner holds no torch module (nothing could have swapped)."""
    model = getattr(m, "model", None)
    if not hasattr(model, "modules"):
        return None
    from .kernels import fused_rope_attention as fra

    return fra.served_flag(model)


class InferenceService:
    def __init__(
        self,
        model,
        engine="continuous",
        max_batch=16,
        max_queue=48,
        num_blocks=8192,
        block_size=16,
        request_timeout=None,
        stream_buffer=1024,
        log=False,
        prefix_cache=False,
        draft_model=None,
        draft_k=None,
        draft_lookup=0,
        spec_lookup=None,
        loras=None,
        max_loras=0,
        max_lora_rank=16,
        lora_admin=False,
        trace_file=None,
        lora_quant=None,
    ):
        self.m = model
        self.engine_name = engine
        self.max_queue = max_queue
        self.request_timeout = request_timeout  # seconds, or None
        self.stream_buffer = stream_buffer
        self.metrics = _Metrics()
        self.telemetry = Telemetry(trace_file)
        # one JSON line per streamed request with its time-to-first-token
        # clock reads (bench/ttft_spans.py); off unless the variable is set
        self.spans_path = os.environ.get("NANOSERVE_TTFT_SPANS") or None
        self._spans_lock = threading.Lock()
        self._events: dict[int, threading.Event] = {}
        self._streams: dict[int, _Stream] = {}
        self._tracks: dict[int, _Track] = {}
        self._maskers: dict[str, TokenMasker] = {}  # schema -> token masks
        self._vocab: VocabIndex | None = None
        self._lock = threading.Lock()
        self._ctr = 0
        self._inflight = 0  # admitted, not yet finished (see queue_depth)
        self.draining = False
        self._log = log

        # multi-LoRA: a slot bank wrapped around the model's projections before
        # the engine starts (server/lora.py); requests pick an adapter by the
        # OpenAI "model" field. Paged engines only (per-row slots live there);
        # paged_fused_graph captures the bank's slot tensor in its decode graphs.
        self.lora = None
        self.lora_admin = lora_admin
        if loras or max_loras:
            if engine not in ("paged", "paged_fused", "paged_fused_graph"):
                raise ValueError(
                    "LoRA adapters need --engine paged, paged_fused or paged_fused_graph"
                )
            if prefix_cache:
                raise ValueError("LoRA adapters and --prefix-cache are exclusive")
            from .lora import LoRABank

            # lora_quant "int8": the slot bank holds adapters as int8 with
            # per-rank scales (half the bytes a decode row reads; lossy)
            self.lora = LoRABank(
                model.model,
                max(max_loras, len(loras or {})),
                max_lora_rank,
                quant=lora_quant,
            )
            for name, path in (loras or {}).items():
                self.lora.load(name, path)
            self.lora.apply_pending()
        model.lora = self.lora

        cfg = {"max_batch": max_batch}
        if engine in (
            "paged",
            "paged_fused",
            "paged_fused_graph",
            "paged_fused_graph_compiled",
            "spec_cont",
            "spec_graph",
        ):
            cfg["num_blocks"] = num_blocks
        if engine in PREFIX_ENGINES:
            cfg["prefix_cache"] = prefix_cache
        elif prefix_cache:
            # it used to be dropped silently for every engine but paged
            raise ValueError(
                f"prefix_cache is not supported by engine {engine!r}; "
                f"use one of {', '.join(PREFIX_ENGINES)}"
            )
        if engine == "spec_draft":
            cfg["draft_model"] = draft_model
            cfg["max_k"] = draft_k if draft_k else 6
            cfg["lookup"] = draft_lookup
        if engine in ("spec_cont", "spec_graph"):
            # prompt lookup is spec_cont's (and spec_graph's) only drafter: draft_lookup is its
            # n-gram length and draft_k its longest draft (engine defaults
            # 3 and 8 when unset)
            if draft_lookup:
                cfg["ngram"] = draft_lookup
            if draft_k:
                cfg["draft"] = draft_k
            # the served default policy (server/spec_draft.py): the policy
            # replay on grounded-edit (results/draft_sim_cpu.json) and the T4
            # run (results/beat_policy_t4_*.json) put earliest2-6 first; an
            # explicit --draft-lookup N keeps the old recent-N lookup
            if spec_lookup or not draft_lookup:
                cfg["lookup"] = spec_lookup or DEFAULT_SPEC_LOOKUP
        self.engine = ENGINES[engine](
            model,
            on_finish=self._on_finish,
            on_token=self._on_token,
            on_event=self._on_event if log else None,
            **cfg,
        )
        self.engine.start()

    # --- capacity ------------------------------------------------------
    def queue_depth(self) -> int:
        """Requests admitted and not yet finished: queued in the engine, held
        in its pending list, or running. Counted by the service itself so the
        admission check and the slot it reserves are one atomic step (the
        engine's own queue size misses requests it has dequeued but not yet
        scheduled, and reading it races a concurrent burst)."""
        return self._inflight

    def _next_id(self) -> int:
        with self._lock:
            rid = self._ctr
            self._ctr += 1
        return rid

    def _admit(
        self,
        prompt,
        max_tokens,
        temperature=0.0,
        ignore_eos=False,
        top_p=1.0,
        stop=(),
        stop_token_ids=(),
        stream: _Stream | None = None,
        schema=None,
        adapter=None,
        trace=None,
    ):
        """Shared admission: shed if draining or overloaded, else build+submit a
        request. Returns the Request or None (shed)."""
        if self.draining:
            return self._shed()
        rid = self._next_id()
        req = Request(
            rid,
            str(prompt),
            SamplingParams(
                max_tokens=int(max_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                ignore_eos=bool(ignore_eos),
                stop=tuple(stop),
                stop_token_ids=tuple(stop_token_ids),
            ),
        )
        req.adapter = adapter
        if trace is not None:
            req.trace_id, req.span_id = trace
        if self.request_timeout is not None:
            req.deadline = time.perf_counter() + self.request_timeout
        if schema is not None:
            req.constraint = TokenConstraint(
                self.masker_for(schema), budget=int(max_tokens)
            )
        with self._lock:  # check and reserve the slot in one step
            if self._inflight >= self.max_queue:
                admitted = False
            else:
                self._inflight += 1
                admitted = True
                if stop or stop_token_ids or stream is not None:
                    self._tracks[rid] = _Track(stop, stop_token_ids, stream)
        if not admitted:
            return self._shed()
        with self.metrics.lock:
            self.metrics.accepted += 1
        self.telemetry.counter("queue_depth", self._inflight)
        return req

    def _shed(self):
        with self.metrics.lock:
            self.metrics.shed += 1
        return None

    # --- engine callbacks ---------------------------------------------
    def _on_token(self, req: Request, tok: int):
        tr = self._tracks.get(req.id)
        if tr is None or tr.stopped:
            return
        tr.ids.append(tok)
        if tok in tr.stop_ids:
            tr.cut = len(tr.ids) - 1  # the stop token itself is not output
            self._stop(req, tr)
            return
        # a character split across tokens decodes as a trailing U+FFFD until
        # its last byte arrives; never stream that placeholder (the client
        # would keep it while the final text has the real character)
        full = detok_step(self.m, tr)
        if tr.watch is not None:
            delta = tr.watch.feed(full)
            if tr.watch.hit is not None:
                tr.cut = _tokens_before(self.m, tr.ids, tr.watch.hit)
                if delta:
                    self._push(req, tr, delta)
                self._stop(req, tr)
                return
        else:
            delta, tr.sent = full[tr.sent :], len(full)
        if delta:
            self._push(req, tr, delta)

    def _push(self, req: Request, tr: _Track, delta: str):
        if tr.stream is None:
            return
        if req.push_time is None:
            req.push_time = time.perf_counter()
        try:
            tr.stream.q.put_nowait(delta)
        except queue.Full:
            # client can't keep up -> shed it rather than stall the batch
            self.engine.cancel(req.id)

    def _stop(self, req: Request, tr: _Track):
        """A stop sequence matched: end the request as done. The engine evicts
        the row on its next pass; any token it generates meanwhile is cut."""
        tr.stopped = True
        req.stop_hit = True
        self.engine.cancel(req.id, status="done")

    def _on_finish(self, req: Request):
        with self.metrics.lock:
            self.metrics.completed += 1
            self.metrics.out_tokens += req.num_output
            if req.status == "cancelled":
                self.metrics.cancelled += 1
            elif req.status == "timeout":
                self.metrics.timed_out += 1
            if req.first_token_time and req.arrival_time:
                self.metrics.ttft.append(req.ttft)
        with self._lock:
            tr = self._tracks.pop(req.id, None)
            self._inflight -= 1
        if tr is not None:
            if tr.cut is not None:
                del req.output_tokens[tr.cut :]
                full = self.m.decode_text(req.output_tokens)
                req.text = tr.watch.cut(full) if tr.watch is not None else full
            elif tr.watch is not None:
                tail = tr.watch.flush(self.m.decode_text(tr.ids))
                if tail:
                    self._push(req, tr, tail)
            else:
                tail = self.m.decode_text(tr.ids)[tr.sent :]
                if tail:  # held-back bytes of an incomplete character
                    self._push(req, tr, tail)
        self.telemetry.on_finish(req, finish_reason(req))
        self.telemetry.counter("queue_depth", self._inflight)
        st = self._streams.get(req.id)
        if st is not None:
            st.finish(req.status)
        with self._lock:
            ev = self._events.get(req.id)
        if ev:
            ev.set()

    def _on_event(self, name: str, req: Request):
        t = time.perf_counter() - self.metrics.start
        extra = ""
        if name in ("finish", "cancelled", "timeout"):
            ttft = f"{req.ttft * 1e3:.0f}ms" if req.first_token_time else "-"
            extra = f" tokens={req.num_output} ttft={ttft}"
        elif name == "scheduled":
            extra = f" qdepth={self.queue_depth()}"
        print(f"[t=+{t:7.3f}s] rid={req.id} {name}{extra}", flush=True)

    def masker_for(self, schema: dict) -> TokenMasker:
        """Token masks for a JSON schema, compiled once per distinct schema and
        shared across requests (the vocabulary text is decoded once per
        service). Raises SchemaError for schemas outside the supported subset."""
        key = schema_key(schema)
        with self._lock:
            m = self._maskers.get(key)
        if m is not None:
            return m
        if self._vocab is None:
            self._vocab = VocabIndex(self.m.tokenizer)
        m = TokenMasker(None, schema, self.m.eos_id, vocab=self._vocab)
        with self._lock:
            if len(self._maskers) >= 64:
                self._maskers.pop(next(iter(self._maskers)))
            self._maskers[key] = m
        return m

    def refusal(self, prompt, max_tokens: int) -> str | None:
        """Why the engine can never run this request, or None if it can. The
        handler asks before it sends any header, so the client gets a 400:
        past that point a prompt too long for the KV pool ends as an empty
        answer, and one the tokenizer cannot take raises on the engine's
        thread, which stops the server for everyone.

        Runs on the handler's thread, and tokenizes only when the byte length
        leaves room for doubt (TOKENS_PER_BYTE)."""
        text = str(prompt)
        try:
            n_bytes = len(text.encode("utf-8"))
        except UnicodeEncodeError:
            return "the prompt is not valid Unicode (it has an unpaired surrogate)"
        if not text and not self.m.encode(text):
            return "the prompt is empty"
        eng = self.engine
        states = getattr(eng, "states", None) or [getattr(eng, "state", None)]
        pools = [s for s in states if getattr(s, "alloc", None) is not None]
        if not pools:
            return None  # no fixed pool, so no length the engine rejects
        alloc = pools[0].alloc  # an engine's pools are the same size
        blocks = alloc.num_blocks - pools[0].reserved_blocks
        if alloc.blocks_for(TOKENS_PER_BYTE * n_bytes + 8 + max_tokens) <= blocks:
            return None
        n = len(self.m.encode(text))
        if alloc.blocks_for(n + max_tokens) <= blocks:
            return None
        return (
            f"the request is too long: the prompt is {n} tokens and max_tokens is"
            f" {max_tokens}, but this server holds at most"
            f" {blocks * alloc.block_size} tokens per request"
        )

    # --- non-streaming -------------------------------------------------
    def generate(
        self,
        prompt: str,
        max_tokens: int = 64,
        temperature: float = 0.0,
        ignore_eos: bool = False,
        top_p: float = 1.0,
        stop=(),
        stop_token_ids=(),
        schema=None,
        adapter=None,
        trace=None,
    ):
        req = self._admit(
            prompt,
            max_tokens,
            temperature,
            ignore_eos,
            top_p,
            stop,
            stop_token_ids,
            schema=schema,
            adapter=adapter,
            trace=trace,
        )
        if req is None:
            return None
        ev = threading.Event()
        with self._lock:
            self._events[req.id] = ev
        self.engine.submit(req)
        ev.wait(timeout=300)
        with self._lock:
            self._events.pop(req.id, None)
        return {
            "text": (
                req.text
                if req.text is not None
                else self.m.decode_text(req.output_tokens)
            ),
            "tokens": req.num_output,
            "prompt_tokens": req.prompt_len,
            "cached_tokens": req.cached_tokens,
            "status": req.status,
            "finish_reason": finish_reason(req),
            "ttft_ms": round(req.ttft * 1000, 1) if req.first_token_time else None,
        }

    # --- streaming -----------------------------------------------------
    def begin_stream(
        self,
        prompt: str,
        max_tokens: int = 64,
        temperature: float = 0.0,
        ignore_eos: bool = False,
        top_p: float = 1.0,
        stop=(),
        stop_token_ids=(),
        schema=None,
        adapter=None,
        trace=None,
    ):
        st = _Stream(self.stream_buffer)
        req = self._admit(
            prompt,
            max_tokens,
            temperature,
            ignore_eos,
            top_p,
            stop,
            stop_token_ids,
            st,
            schema=schema,
            adapter=adapter,
            trace=trace,
        )
        if req is None:
            return None, None
        st.req = req
        with self._lock:
            self._streams[req.id] = st
        self.engine.submit(req)
        return req.id, st

    SPAN_FIELDS = (
        "recv_time",
        "arrival_time",
        "schedule_time",
        "added_time",
        "first_token_time",
        "push_time",
        "write_time",
        "finish_time",
    )

    def write_span(self, req: Request, trace_id: str | None) -> None:
        """Append one streamed request's clock reads (time.perf_counter, the
        system's monotonic clock on Linux, so a client on the same host can
        set its own reads beside them) to NANOSERVE_TTFT_SPANS. No-op when
        the variable is unset."""
        if not self.spans_path:
            return
        row = {
            "trace_id": trace_id,
            "id": req.id,
            "prompt_len": req.prompt_len,
            "output_tokens": req.num_output,
            "status": req.status,
            **{k: getattr(req, k) for k in self.SPAN_FIELDS},
        }
        line = json.dumps(row) + "\n"
        try:
            with self._spans_lock, open(self.spans_path, "a") as f:
                f.write(line)
        except OSError as e:  # the response is already sent
            print(f"NANOSERVE_TTFT_SPANS: {e}", file=sys.stderr, flush=True)

    def chat_prompt(self, messages: list[dict]) -> str:
        """Render OpenAI-style messages through the model's chat template."""
        return self.m.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def stream_tokens(self, rid: int, st: _Stream):
        """Yield decoded token pieces until the request finishes. The caller
        writes them to the client and cancels `rid` if the write fails."""
        try:
            while True:
                try:
                    piece = st.q.get(timeout=st.POLL)
                except queue.Empty:
                    if st.done.is_set() and st.q.empty():
                        break
                    continue
                if piece is _END:
                    break
                yield piece
        finally:
            with self._lock:
                self._streams.pop(rid, None)

    def cancel(self, rid: int):
        self.engine.cancel(rid)

    # --- lifecycle -----------------------------------------------------
    def drain(self, timeout: float = 30.0) -> bool:
        """Stop admitting new work and wait for in-flight requests to finish.
        Returns True if the queue emptied within `timeout`."""
        self.draining = True
        deadline = time.perf_counter() + timeout
        while self.queue_depth() > 0 and time.perf_counter() < deadline:
            time.sleep(0.05)
        return self.queue_depth() == 0

    def stop(self):
        self.engine.stop()
        self.telemetry.close()

    def info(self) -> dict:
        """What is actually serving: benchmarks record this per cell, so a
        silent fallback (a dtype, a device) shows up in the result file."""
        m = self.m
        tp = getattr(m, "tp", None)
        try:
            weights = str(next(m.model.parameters()).dtype)
        except (AttributeError, StopIteration):
            weights = None
        return {
            "model": getattr(m, "model_name", None),
            "engine": self.engine_name,
            "device": str(getattr(m, "device", None)),
            "dtype": str(getattr(m, "dtype", None)),
            "weights_dtype": weights,
            "quant": getattr(m, "quant", None),
            "tp": getattr(tp, "world", 1) if tp is not None else 1,
            # spec_graph's verify attention kernel (NANOSERVE_VERIFY_ATTN);
            # None for engines without it
            "verify_attn": getattr(
                getattr(self.engine, "state", None), "verify_attn", None
            ),
            # captured prefill (NANOSERVE_GRAPH_PREFILL): the (batch, length)
            # buckets it built, None when it is off or not supported
            "graph_prefill": _prefill_buckets(getattr(self.engine, "state", None)),
            # NANOSERVE_PREFILL_FIRST: whether a burst is admitted without a
            # decode step between its prefills; None for engines without it
            "prefill_first": getattr(self.engine, "prefill_first", None),
            # NANOSERVE_PACKED_PREFILL and NANOSERVE_SKIP_IDLE_STEP
            "packed_prefill": getattr(
                getattr(self.engine, "state", None), "packed_prefill", None
            ),
            # NANOSERVE_PACKED_ATTN (server/packed_attention.py)
            "packed_attn": getattr(
                getattr(self.engine, "state", None), "packed_attn", None
            ),
            "skip_idle_step": getattr(self.engine, "skip_idle_step", None),
            # the fused rotary + KV write + attention launch the model is
            # serving with: "0" off, else the NANOSERVE_FUSED_ATTN kernel
            "fused_attn": _fused_flag(m),
            # merged projections and the skinny-GEMM table
            # (server/decode_gemm.py): what the engine applied, None for
            # engines without it
            "decode_gemm": _decode_gemm(self.engine),
        }

    def _spec_rows(self) -> list:
        eng = self.engine
        if not hasattr(eng, "stats") or not hasattr(eng, "proposed"):
            return []
        s = eng.stats()
        return [
            ("nanoserve_spec_forwards_total", s["forwards"]),
            ("nanoserve_spec_draft_tokens_total", s["proposed"]),
            ("nanoserve_spec_accepted_tokens_total", s["accepted"]),
            ("nanoserve_spec_fallback_requests_total", s["fallback_requests"]),
            ("nanoserve_spec_lookup_rounds_total", s.get("lookup_rounds", 0)),
            (
                "nanoserve_spec_lookup_accepted_tokens_total",
                s.get("lookup_accepted", 0),
            ),
            *(
                [("nanoserve_spec_committed_tokens_total", s["committed"])]
                if "committed" in s
                else []
            ),
        ]

    def _prefix_rows(self) -> list:
        alloc = getattr(getattr(self.engine, "state", None), "alloc", None)
        if not hasattr(alloc, "stats"):
            return []
        s = alloc.stats()
        return [
            ("nanoserve_prefix_cache_hits_total", s["hits"]),
            ("nanoserve_prefix_tokens_reused_total", s["tokens_reused"]),
            ("nanoserve_prompt_tokens_total", s["prompt_tokens"]),
            ("nanoserve_prefix_cache_evictions_total", s["evictions"]),
            ("nanoserve_prefix_cached_blocks", s["cached_blocks"]),
        ]

    def prometheus(self) -> str:
        with self.metrics.lock:
            elapsed = time.perf_counter() - self.metrics.start
            tput = self.metrics.out_tokens / elapsed if elapsed > 0 else 0.0
            ttfts = sorted(self.metrics.ttft)
            p99 = (
                ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.99))] * 1e3
                if ttfts
                else 0.0
            )
            m = self.metrics
            snap = (
                m.accepted,
                m.completed,
                m.shed,
                m.cancelled,
                m.timed_out,
                m.out_tokens,
            )
        acc, comp, shed, canc, tmo, out = snap
        rows = [
            ("nanoserve_requests_accepted_total", acc, "Requests admitted."),
            ("nanoserve_requests_completed_total", comp, "Requests finished."),
            ("nanoserve_requests_shed_total", shed, "Requests refused (overload)."),
            ("nanoserve_requests_cancelled_total", canc, "Requests cancelled."),
            ("nanoserve_requests_timed_out_total", tmo, "Requests past deadline."),
            ("nanoserve_queue_depth", self.queue_depth(), "Admitted, not finished."),
            ("nanoserve_draining", int(self.draining), "1 while shutting down."),
            *self._engine_rows(),
            *self._prefix_rows(),
            *self._spec_rows(),
            ("nanoserve_output_tokens_total", out, "Output tokens generated."),
            (
                "nanoserve_throughput_tokens_per_second",
                round(tput, 1),
                "Output tokens per second since start.",
            ),
            ("nanoserve_ttft_p99_ms", round(p99, 1), "TTFT p99, last 256 requests."),
        ]
        lines = []
        for row in rows:
            k, v = row[0], row[1]
            help_ = row[2] if len(row) > 2 else k.replace("_", " ")
            kind = "counter" if k.endswith("_total") else "gauge"
            lines += [f"# HELP {k} {help_}", f"# TYPE {k} {kind}", f"{k} {v}"]
        lines += self.telemetry.lines()
        return "\n".join(lines) + "\n"

    def _engine_rows(self) -> list:
        """Running batch, KV pool and adapter gauges, where the engine has them."""
        rows = []
        state = getattr(self.engine, "state", None)
        if state is not None and hasattr(state, "size"):
            rows.append(
                ("nanoserve_running_requests", state.size, "Rows in the batch.")
            )
        alloc = getattr(state, "alloc", None)
        if alloc is not None and hasattr(alloc, "num_free"):
            total = getattr(alloc, "num_blocks", None)
            rows.append(("nanoserve_kv_blocks_free", alloc.num_free, "Free KV blocks."))
            if total is not None:
                rows.append(("nanoserve_kv_blocks_total", total, "KV pool size."))
        stale = getattr(self.engine, "_cancelled", None)
        if stale is not None:
            rows.append(
                (
                    "nanoserve_cancels_pending",
                    len(stale),
                    "Cancels the engine has not acted on yet.",
                )
            )
        tables = [self._tracks, self._streams, self._events]
        tables.append(getattr(self.engine, "_live", ()))
        rows.append(
            (
                "nanoserve_request_entries",
                sum(len(t) for t in tables),
                "Entries in the tables kept per request; 0 when none is running.",
            )
        )
        if str(getattr(self.m, "device", "")).startswith("cuda"):
            import torch

            rows.append(
                (
                    "nanoserve_cuda_memory_allocated_bytes",
                    sum(
                        torch.cuda.memory_allocated(i)
                        for i in range(torch.cuda.device_count())
                    ),
                    "Bytes of live tensors torch has allocated on this process's GPUs.",
                )
            )
        if self.lora is not None:
            rows.append(
                ("nanoserve_adapters_loaded", len(self.lora.names()), "LoRA adapters.")
            )
        return rows


def make_handler(service: InferenceService, limits=None):
    """limits: a server.public_limits.PublicLimits for `serve.py --public`
    (body size, max_tokens cap, rate limits), or None for no limits."""

    bank = getattr(service, "lora", None)  # server.lora.LoRABank or None
    # adapter admin reads local paths: never on an internet-facing handler
    admin = (
        bool(getattr(service, "lora_admin", False))
        and bank is not None
        and limits is None
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):  # keep stdout to our own structured logs
            pass

        def _send(self, code, body, ctype="application/json", headers=None):
            b = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            if getattr(self, "_tp_out", None):
                self.send_header("traceparent", self._tp_out)
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj))

        def _error(self, code, msg, kind="invalid_request_error"):
            self._json(code, {"error": {"message": msg, "type": kind}})

        REJECTED = (
            "the engine rejected the request: it does not fit the KV pool, or its"
            " adapter was unloaded"
        )

        def _refused(self, prompt, max_tokens) -> bool:
            """Answer 400 if the engine can never run this request."""
            check = getattr(service, "refusal", None)  # stubs have none
            why = check(prompt, max_tokens) if check is not None else None
            if why:
                self._error(400, why)
            return bool(why)

        # --- GET ---------------------------------------------------------
        def do_GET(self):
            self._tp_out = None  # keep-alive: no trace header from a prior POST
            if self.path == "/healthz":
                if service.draining:
                    self._send(503, "draining\n", "text/plain")
                else:
                    self._send(200, "ok\n", "text/plain")
            elif self.path == "/metrics":
                self._send(200, service.prometheus(), "text/plain; version=0.0.4")
            elif self.path == "/info" and hasattr(service, "info"):
                self._json(200, service.info())
            elif self.path == "/v1/models":
                base = service.m.model_name
                card = {
                    "object": "model",
                    "created": int(service.metrics.start),
                    "owned_by": "nanoserve",
                }
                data = [{"id": base, **card}]
                if bank is not None:
                    data += [{"id": n, "parent": base, **card} for n in bank.names()]
                self._json(200, {"object": "list", "data": data})
            else:
                self._send(404, "not found\n", "text/plain")

        # --- POST --------------------------------------------------------
        def _over_limits(self, n: int) -> bool:
            """Public mode: refuse oversized bodies and rate-limited clients
            before reading the body or touching the model."""
            from .public_limits import client_id

            if n > limits.max_body_bytes:
                self.close_connection = True  # the unread body poisons keep-alive
                self._error(
                    413, f"request body is capped at {limits.max_body_bytes} bytes"
                )
                return True
            who = client_id(self.client_address[0], self.headers.get("X-Forwarded-For"))
            wait = limits.admit(who)
            if wait:
                self.close_connection = True
                self._send(
                    429,
                    json.dumps(
                        {
                            "error": {
                                "message": "rate limited; retry later",
                                "type": "rate_limit_error",
                            }
                        }
                    ),
                    headers={"Retry-After": limits.retry_after(wait)},
                )
                return True
            return False

        def do_POST(self):
            self._t_recv = time.perf_counter()
            try:
                n = int(self.headers.get("Content-Length", 0))
            except ValueError:
                n = -1
            if n < 0:
                self.close_connection = True
                return self._error(400, "bad Content-Length")
            if limits is not None and self._over_limits(n):
                return
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, UnicodeDecodeError):
                self._error(400, "bad json")
                return
            # W3C trace context: join the caller's trace, or start one
            parent = parse_traceparent(self.headers.get("traceparent"))
            trace_id = parent[0] if parent else new_trace_id()
            span_id = new_span_id()
            self._trace = (trace_id, span_id)
            self._tp_out = f"00-{trace_id}-{span_id}-01"
            if self.path == "/generate":
                self._generate(body)
            elif self.path == "/v1/completions":
                self._openai(body, chat=False)
            elif self.path == "/v1/chat/completions":
                self._openai(body, chat=True)
            elif self.path == "/v1/adapters" and admin:
                self._load_adapter(body)
            else:
                self._error(404, "not found")

        # --- adapter admin (serve.py --lora-admin; never with --public) ----
        def _load_adapter(self, body):
            name, path = body.get("name"), body.get("path")
            if not isinstance(name, str) or not name or not isinstance(path, str):
                return self._error(400, "need string fields name and path")
            if name == service.m.model_name:
                return self._error(400, "adapter name collides with the base model")
            try:
                bank.load(name, path)
            except (OSError, ValueError, RuntimeError, KeyError) as e:
                return self._error(400, f"cannot load adapter: {e}")
            self._json(200, {"loaded": name})

        def do_DELETE(self):
            prefix = "/v1/adapters/"
            if not (admin and self.path.startswith(prefix)):
                return self._error(404, "not found")
            name = self.path[len(prefix) :]
            try:
                bank.unload(name)
            except KeyError:
                return self._error(404, f"adapter {name!r} not loaded")
            self._json(200, {"unloaded": name})

        # --- native API: POST /generate ------------------------------------
        def _generate(self, body):
            prompt = body.get("prompt", "")
            max_tokens = int(body.get("max_tokens", 64))
            if limits is not None:
                err = limits.check_tokens(max_tokens, False)
                if err:
                    return self._error(400, err)
            stop = body.get("stop") or []
            if isinstance(stop, str):
                stop = [stop]
            if self._refused(prompt, max_tokens):
                return
            if body.get("stream"):
                self._stream_native(prompt, max_tokens)
            else:
                out = service.generate(prompt, max_tokens, stop=stop, trace=self._trace)
                if out is None:
                    self._send(503, '{"error":"overloaded; retry later"}')
                elif out.get("status") == "rejected":
                    self._error(400, self.REJECTED)
                else:
                    self._send(200, json.dumps(out))

        def _stream_native(self, prompt, max_tokens):
            rid, st = service.begin_stream(prompt, max_tokens, trace=self._trace)
            if rid is None:
                self._send(503, '{"error":"overloaded; retry later"}')
                return
            self._sse_headers()
            try:
                for piece in service.stream_tokens(rid, st):
                    self._sse({"token": piece})
                self._sse({"done": True, "status": st.status})
            except (BrokenPipeError, ConnectionResetError):
                # client hung up -> cancel; the engine reclaims its KV blocks
                service.cancel(rid)

        # --- OpenAI-compatible API ------------------------------------------
        # POST /v1/completions       {"prompt", "max_tokens", "temperature", "stream"}
        # POST /v1/chat/completions  {"messages": [...], ...}
        # Streaming follows the OpenAI SSE shape: one chunk per token piece, a
        # final chunk carrying finish_reason (and usage when
        # stream_options.include_usage is set), then "data: [DONE]".
        # Extra fields honoured: ignore_eos (benchmarks want fixed token counts).
        def _openai(self, body, chat: bool):
            try:
                if chat:
                    messages = body.get("messages")
                    if not isinstance(messages, list) or not messages:
                        return self._error(400, "messages must be a non-empty list")
                    prompt = service.chat_prompt(messages)
                else:
                    prompt = body.get("prompt", "")
                    if isinstance(prompt, list):
                        if len(prompt) != 1:
                            return self._error(400, "only one prompt per request")
                        prompt = prompt[0]
                    if not isinstance(prompt, str):
                        return self._error(400, "prompt must be a string")
                mt = body.get("max_tokens", body.get("max_completion_tokens"))
                max_tokens = int(mt if mt is not None else 64)
                temperature = float(body.get("temperature", 0.0) or 0.0)
                if not math.isfinite(temperature):
                    return self._error(400, "temperature must be a finite number")
                if temperature < MIN_TEMPERATURE:
                    temperature = 0.0
                ignore_eos = bool(body.get("ignore_eos", False))
                if max_tokens < 1:
                    return self._error(400, "max_tokens must be >= 1")
                if limits is not None:
                    err = limits.check_tokens(max_tokens, ignore_eos)
                    if err:
                        return self._error(400, err)
                tp = body.get("top_p")
                top_p = float(tp) if tp is not None else 1.0
                if not 0.0 < top_p <= 1.0:
                    return self._error(400, "top_p must be in (0, 1]")
                stop = body.get("stop") or []
                if isinstance(stop, str):
                    stop = [stop]
                if (
                    not isinstance(stop, list)
                    or len(stop) > 4
                    or not all(isinstance(x, str) and x for x in stop)
                ):
                    return self._error(
                        400, "stop must be a non-empty string or up to 4 of them"
                    )
                stop_ids = body.get("stop_token_ids") or []
                if not isinstance(stop_ids, list) or not all(
                    isinstance(x, int) and not isinstance(x, bool) for x in stop_ids
                ):
                    return self._error(400, "stop_token_ids must be a list of ints")
                for k in ("n", "best_of"):
                    if body.get(k) not in (None, 1):
                        return self._error(400, f"{k} > 1 is not supported")
                for k in (
                    "logprobs",
                    "top_logprobs",
                    "echo",
                    "presence_penalty",
                    "frequency_penalty",
                    "logit_bias",
                ):
                    if body.get(k):
                        return self._error(400, f"{k} is not supported")
            except (TypeError, ValueError) as e:
                return self._error(400, f"bad parameter: {e}")
            if self._refused(prompt, max_tokens):
                return
            rf = body.get("response_format") or None
            schema = None
            if rf is not None:
                if not isinstance(rf, dict):
                    return self._error(400, "response_format must be an object")
                kind = rf.get("type", "text")
                if kind == "json_schema":
                    js = rf.get("json_schema")
                    schema = js.get("schema") if isinstance(js, dict) else None
                    if not isinstance(schema, dict):
                        return self._error(
                            400, "response_format.json_schema.schema must be an object"
                        )
                    try:
                        service.masker_for(schema)
                    except SchemaError as e:
                        return self._error(400, f"unsupported json_schema: {e}")
                elif kind != "text":
                    return self._error(
                        400,
                        f"response_format type {kind!r} is not supported; use json_schema",
                    )
            model = body.get("model") or service.m.model_name
            adapter = None
            if bank is not None and model != service.m.model_name:
                if model not in bank.names():
                    return self._error(
                        404, f"model {model!r} not found", "model_not_found"
                    )
                adapter = model
            sampling = {
                "top_p": top_p,
                "stop": stop,
                "stop_token_ids": stop_ids,
                "schema": schema,
                "adapter": adapter,
                "trace": self._trace,
            }
            rid_str = f"{'chatcmpl' if chat else 'cmpl'}-{service._ctr}"
            created = int(time.time())
            obj = "chat.completion" if chat else "text_completion"

            if body.get("stream"):
                include_usage = bool(
                    (body.get("stream_options") or {}).get("include_usage")
                )
                return self._stream_openai(
                    prompt,
                    max_tokens,
                    temperature,
                    ignore_eos,
                    chat,
                    model,
                    rid_str,
                    created,
                    include_usage,
                    sampling,
                )

            out = service.generate(
                prompt, max_tokens, temperature, ignore_eos, **sampling
            )
            if out is None:
                return self._error(503, "overloaded; retry later", "server_error")
            if out.get("status") == "rejected":
                return self._error(400, self.REJECTED)
            if chat:
                choice = {
                    "index": 0,
                    "message": {"role": "assistant", "content": out["text"]},
                    "finish_reason": out["finish_reason"],
                }
            else:
                choice = {
                    "index": 0,
                    "text": out["text"],
                    "logprobs": None,
                    "finish_reason": out["finish_reason"],
                }
            self._json(
                200,
                {
                    "id": rid_str,
                    "object": obj,
                    "created": created,
                    "model": model,
                    "choices": [choice],
                    "usage": {
                        "prompt_tokens": out["prompt_tokens"],
                        "completion_tokens": out["tokens"],
                        "total_tokens": out["prompt_tokens"] + out["tokens"],
                        "prompt_tokens_details": {
                            "cached_tokens": out.get("cached_tokens", 0)
                        },
                    },
                },
            )

        def _stream_openai(
            self,
            prompt,
            max_tokens,
            temperature,
            ignore_eos,
            chat,
            model,
            rid_str,
            created,
            include_usage,
            sampling,
        ):
            rid, st = service.begin_stream(
                prompt, max_tokens, temperature, ignore_eos, **sampling
            )
            if rid is None:
                return self._error(503, "overloaded; retry later", "server_error")
            st.req.recv_time = getattr(self, "_t_recv", None)
            obj = "chat.completion.chunk" if chat else "text_completion"

            def chunk(piece=None, finish=None):
                if chat:
                    delta = {"content": piece} if piece is not None else {}
                    if piece is not None and not st.sent_role:
                        delta = {"role": "assistant", "content": piece}
                        st.sent_role = True
                    choice = {"index": 0, "delta": delta, "finish_reason": finish}
                else:
                    choice = {
                        "index": 0,
                        "text": piece or "",
                        "logprobs": None,
                        "finish_reason": finish,
                    }
                return {
                    "id": rid_str,
                    "object": obj,
                    "created": created,
                    "model": model,
                    "choices": [choice],
                }

            self._sse_headers()
            try:
                for piece in service.stream_tokens(rid, st):
                    data = chunk(piece)
                    if st.req.write_time is None:
                        # before the write: a client on this host can read the
                        # piece before this thread would read the clock after it
                        st.req.write_time = time.perf_counter()
                    self._sse(data)
                req = st.req
                if req.status == "rejected":
                    # the 200 is out already; an error event, not an empty answer
                    last = {
                        "error": {
                            "message": self.REJECTED,
                            "type": "invalid_request_error",
                        }
                    }
                else:
                    last = chunk(None, finish_reason(req) or "stop")
                if include_usage and "error" not in last:
                    last["usage"] = {
                        "prompt_tokens": req.prompt_len,
                        "completion_tokens": req.num_output,
                        "total_tokens": req.prompt_len + req.num_output,
                        "prompt_tokens_details": {"cached_tokens": req.cached_tokens},
                    }
                self._sse(last)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                spans = getattr(service, "write_span", None)  # stubs have none
                if spans is not None:
                    spans(st.req, getattr(self, "_trace", (None,))[0])
            except (BrokenPipeError, ConnectionResetError):
                service.cancel(rid)

        # --- SSE plumbing ---------------------------------------------------
        def _sse_headers(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if getattr(self, "_tp_out", None):
                self.send_header("traceparent", self._tp_out)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

        def _sse(self, obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

    return Handler
