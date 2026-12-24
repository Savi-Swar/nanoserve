"""Rollout backends behind one interface: nanoserve's paged engine, and
Hugging Face generate (the default a researcher gets, and what TRL's
GRPOTrainer calls without vLLM; DECISIONS.md, D-E-1).

Both take token-id prompts and return, per prompt, G completions as token-id
lists, grouped contiguously (prompt 0's G first). A completion ends at EOS
(kept, so the policy learns to stop), at max_tokens, or just before a stop
text (a base model, done with one answer, starts the next "Question:"; the
stop text and anything after it are cut). The same cut applies to both
backends, so their outputs mean the same thing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from server.request import Request, SamplingParams

STOP_TEXTS = ("\nQuestion:", "\n\nQuestion")


@dataclass
class RolloutStats:
    seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0  # kept tokens (after the stop cut)
    generated_tokens: int = 0  # tokens the backend computed, cut ones included
    steps: int = 0  # decode iterations (nanoserve) or generate calls (HF)
    # per row, each kept token's log-probability under the distribution the
    # engine drew it from (params.logprobs on nanoserve), else None
    logprobs: list[list[float]] | None = None
    extra: dict = field(default_factory=dict)

    @property
    def tok_per_s(self) -> float:
        return self.completion_tokens / self.seconds if self.seconds else 0.0


def cut_at_stop(
    tokens: list[int], decode, eos: int | None, stops=STOP_TEXTS
) -> list[int]:
    """The completion up to its first stop text (exclusive) or EOS
    (inclusive). The cut is on token boundaries: the shortest token prefix
    whose text contains the stop, minus the tokens the stop starts in."""
    if eos is not None and eos in tokens:
        tokens = tokens[: tokens.index(eos) + 1]
    text = decode(tokens)
    at = min((text.find(s) for s in stops if s in text), default=-1)
    if at < 0:
        return tokens
    # the longest prefix whose text ends at or before the stop
    lo, hi = 0, len(tokens)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(decode(tokens[:mid])) <= at:
            lo = mid
        else:
            hi = mid - 1
    return tokens[:lo]


def _decoder(tok):
    return lambda ids: tok.decode(ids, skip_special_tokens=False)


class NanoserveRollout:
    """Completions from nanoserve's PagedBatchState over a ModelRunner.

    Admits as many sequences as the KV pool holds (each reserves prompt +
    max_tokens), steps the batch, and refills it as rows finish. Every
    `stop_every` steps it decodes the recent tokens of each active row and
    evicts rows that wrote a stop text, so a finished answer stops costing
    decode steps."""

    def __init__(
        self,
        runner,
        num_blocks: int = 4096,
        block_size: int = 16,
        fused: bool | None = None,
        stop_every: int = 8,
        stops=STOP_TEXTS,
        admit_max: int = 64,
    ):
        from server.paged_exec import PagedBatchState

        self.runner = runner
        if fused is None:
            fused = str(runner.device).startswith("cuda")
        if fused:
            from server.kernels.paged_attention_triton import use_triton_attention

            use_triton_attention(runner.model)
        self.state = PagedBatchState(
            runner, num_blocks=num_blocks, block_size=block_size, fused=fused
        )
        self.stop_every = stop_every
        self.admit_max = admit_max  # sequences per prefill call
        self.num_blocks, self.block_size = num_blocks, block_size
        self.stops = stops
        self.decode = _decoder(runner.tokenizer)
        self._next_id = 0

    def _stopped(self, r: Request) -> bool:
        tail = self.decode(r.output_tokens[-24:])
        return any(s in tail for s in self.stops)

    @torch.no_grad()
    def generate(self, prompts: list[list[int]], group: int, params: SamplingParams):
        st = self.state
        reqs = []
        for ids in prompts:
            for _ in range(group):
                reqs.append(Request(self._next_id, "", params, prompt_ids=list(ids)))
                self._next_id += 1
        stats = RolloutStats(prompt_tokens=sum(len(p) for p in prompts) * group)
        t0 = time.perf_counter()
        queue = list(reqs)
        # blocks each admitted row may grow to (prompt + max_tokens): the
        # allocator hands out blocks lazily as rows decode, so admitting
        # against its free count alone could run a later step out of blocks
        bs, total = self.block_size, self.num_blocks

        def need(r):
            return -(-(len(r.prompt_ids) + r.sampling.max_tokens) // bs)

        held = {}  # request id -> reserved blocks
        while queue or st.size:
            batch = []
            room = total - sum(held.values())
            while queue and need(queue[0]) <= room and len(batch) < self.admit_max:
                r = queue.pop(0)
                held[r.id] = need(r)
                room -= held[r.id]
                batch.append(r)
            if batch:
                st.add(batch)
                continue
            if not st.size:
                raise RuntimeError("a single sequence does not fit the KV pool")
            done = set(st.step())
            stats.steps += 1
            if self.stop_every and stats.steps % self.stop_every == 0:
                for i, r in enumerate(st.reqs):
                    if self._stopped(r):
                        done.add(i)
            if done:
                for i in done:
                    held.pop(st.reqs[i].id, None)
                st.evict(sorted(done))
        stats.seconds = time.perf_counter() - t0
        eos = self.runner.eos_id
        out = [cut_at_stop(r.output_tokens, self.decode, eos, self.stops) for r in reqs]
        stats.generated_tokens = sum(len(r.output_tokens) for r in reqs)
        stats.completion_tokens = sum(len(c) for c in out)
        if params.logprobs:
            stats.logprobs = [r.output_logprobs[: len(c)] for r, c in zip(reqs, out)]
        return out, stats


class HFRollout:
    """Completions from Hugging Face generate on the same weights: prompts
    left-padded into batches of `batch` sequences, sampling with the same
    temperature and top-p, stopping on EOS or the stop texts."""

    def __init__(self, model, tokenizer, batch: int = 64, stops=STOP_TEXTS):
        self.model = model
        self.tok = tokenizer
        self.batch = batch
        self.stops = stops
        self.decode = _decoder(tokenizer)

    @torch.no_grad()
    def generate(self, prompts: list[list[int]], group: int, params: SamplingParams):
        dev = next(self.model.parameters()).device
        pad = (
            self.tok.pad_token_id
            if self.tok.pad_token_id is not None
            else self.tok.eos_token_id
        )
        eos = self.tok.eos_token_id
        seqs = [list(p) for p in prompts for _ in range(group)]
        stats = RolloutStats(prompt_tokens=sum(len(s) for s in seqs))
        out = []
        t0 = time.perf_counter()
        for i in range(0, len(seqs), self.batch):
            chunk = seqs[i : i + self.batch]
            width = max(len(s) for s in chunk)
            ids = torch.full((len(chunk), width), pad, dtype=torch.long)
            am = torch.zeros_like(ids)
            for j, s in enumerate(chunk):
                ids[j, width - len(s) :] = torch.tensor(s)
                am[j, width - len(s) :] = 1
            kw = dict(
                max_new_tokens=params.max_tokens,
                do_sample=not params.greedy,
                pad_token_id=pad,
                eos_token_id=eos,
            )
            if not params.greedy:
                kw.update(temperature=params.temperature, top_p=params.top_p, top_k=0)
            if self.stops:
                kw.update(stop_strings=list(self.stops), tokenizer=self.tok)
            gen = self.model.generate(
                input_ids=ids.to(dev), attention_mask=am.to(dev), **kw
            )
            for row in gen[:, width:].tolist():
                if pad != eos and pad in row:
                    row = row[: row.index(pad)]
                out.append(row)
            stats.steps += 1
        stats.seconds = time.perf_counter() - t0
        stats.generated_tokens = sum(len(r) for r in out)
        out = [cut_at_stop(r, self.decode, eos, self.stops) for r in out]
        stats.completion_tokens = sum(len(c) for c in out)
        return out, stats
