"""Request + sampling types shared across every engine."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SamplingParams:
    max_tokens: int = 64
    temperature: float = 0.0  # 0.0 => greedy (deterministic, best for benchmarking)
    top_p: float = 1.0
    ignore_eos: bool = False  # keep generating until max_tokens (stable token counts)
    stop: tuple = ()  # stop strings; the service enforces them on decoded text
    stop_token_ids: tuple = ()  # stop token ids; likewise enforced by the service
    # record each sampled token's log-probability under the distribution it
    # was drawn from (Request.output_logprobs); the paged engine's batched
    # admit and decode step record it, other paths refuse (server/batched.py)
    logprobs: bool = False

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0.0


@dataclass
class Request:
    id: int
    prompt: str
    sampling: SamplingParams
    prompt_ids: list[int] | None = (
        None  # pre-tokenized (trace replay uses exact lengths)
    )

    def input_ids(self, model) -> list[int]:
        """Token ids for this request: pre-tokenized if supplied (trace
        replay), else the prompt text encoded once per tokenizer. The engine
        thread asks several times per admit (can_admit, add, the spec
        state's context), and each encode of a few hundred tokens costs
        milliseconds of time to first token on a slow host. Callers must not
        mutate the returned list."""
        if self.prompt_ids is not None:
            return self.prompt_ids
        key = id(getattr(model, "tokenizer", model))
        if self._encoded is None or self._encoded[0] != key:
            self._encoded = (key, model.encode(self.prompt))
        return self._encoded[1]

    # --- filled in as the request flows through the system ---
    arrival_time: float | None = None  # when the load generator released it
    schedule_time: float | None = None  # when an engine first touched it
    first_token_time: float | None = None  # TTFT anchor
    finish_time: float | None = None
    # where its time to first token went, read by the opt-in span log
    # (NANOSERVE_TTFT_SPANS, bench/ttft_spans.py); one clock read each
    recv_time: float | None = None  # the HTTP handler began reading it
    added_time: float | None = None  # the admission that prefilled it returned
    push_time: float | None = None  # its first text piece went to the stream
    write_time: float | None = None  # the handler began writing that piece
    prompt_len: int = 0
    cached_tokens: int = 0  # prompt tokens whose KV came from the prefix cache
    output_tokens: list[int] = field(default_factory=list)
    # one per output token when sampling.logprobs is set, else empty
    output_logprobs: list[float] = field(default_factory=list)
    # (tokenizer id, ids): input_ids()'s cache of the encoded prompt
    _encoded: tuple | None = field(default=None, repr=False, compare=False)

    # --- request lifecycle (server) ------------------------------------
    # status walks: queued -> running -> done | cancelled | timeout
    status: str = "new"
    deadline: float | None = None  # perf_counter time to evict by (timeout)
    stop_hit: bool = False  # ended on a stop string / stop token (finish_reason "stop")
    constraint: object | None = field(
        default=None, repr=False
    )  # constrained decoding state
    text: str | None = None  # final text when a stop cut it (else decode output_tokens)
    adapter: str | None = None  # LoRA adapter name (server/lora.py); None = base model
    trace_id: str | None = None  # W3C trace id (caller's traceparent, or ours)
    span_id: str | None = None  # this server's span for the request

    @property
    def finished_ok(self) -> bool:
        return self.status == "done"

    @property
    def num_output(self) -> int:
        return len(self.output_tokens)

    # latency breakdown (all seconds) -----------------------------------
    @property
    def ttft(self) -> float:
        return self.first_token_time - self.arrival_time

    @property
    def queue_delay(self) -> float:
        return self.schedule_time - self.arrival_time

    @property
    def e2e(self) -> float:
        return self.finish_time - self.arrival_time

    @property
    def decode_tps(self) -> float:
        """Steady-state tokens/sec for this request alone (excludes TTFT)."""
        gen = self.finish_time - self.first_token_time
        n = self.num_output - 1
        return n / gen if gen > 0 and n > 0 else 0.0

    @property
    def tpot(self) -> float:
        """Time per output token (seconds): inter-token latency the user feels
        once streaming starts. The p99 of this is a standard SLO."""
        gen = self.finish_time - self.first_token_time
        n = self.num_output - 1
        return gen / n if n > 0 else 0.0

    def meets_slo(self, ttft_s: float, tpot_s: float) -> bool:
        return (
            self.finish_time is not None and self.ttft <= ttft_s and self.tpot <= tpot_s
        )
