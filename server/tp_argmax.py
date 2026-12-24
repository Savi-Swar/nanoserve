"""Greedy decoding on the vocabulary-split LM head without gathering logits.

Under tensor parallel the LM head is split by vocabulary rows
(tensor_parallel.VocabParallelHead): each rank computes 1/N of every row's
logits and an all-gather joins them, 4.9 MB a step for Qwen2.5-7B at batch
32 in fp16. A greedy step needs only each row's argmax. Here each rank takes
the argmax of its own slice, and the ranks all-gather one (value, global
index) pair per row: 64 numbers at batch 32. Every rank then picks, per
row, the largest value, with ties going to the lowest rank. A rank's own
argmax already returns its lowest index among equal values, and rank r
holds lower indices than rank r+1, so this is torch.argmax over the full
row: the lowest global index of the maximum. A NaN wins, as in
torch.argmax (the first NaN's index).

On by default at two ranks, where it was measured: on Kaggle's two T4s with
Qwen2.5-7B it saved 0.93 ms of GPU time a step (docs/tp_argmax_alt_t4.md,
"The outcome"). NANOSERVE_TP_LOCAL_ARGMAX=0 turns it off; =1 turns it on at
any number of ranks, which stay off by default since none was measured.
Tensor parallel 1 has no split head, so nothing changes there. When on,
PagedBatchState uses it for a decode step only when every row is greedy and
unconstrained; any other step (a sampled or constrained row in the batch),
and every prefill, gathers the full logits as before. The head then returns token ids, shape [..., 1] and
dtype long, in place of logits, and batched._sample_batch takes them as the
step's tokens.
"""

from __future__ import annotations

import contextlib
import os
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .tensor_parallel import VocabParallelHead, head_log_line

ENV = "NANOSERVE_TP_LOCAL_ARGMAX"
_ON = ("1", "true", "on", "yes")
_OFF = ("0", "false", "off", "no")
# the tensor-parallel sizes where the default is on: those measured
DEFAULT_WORLDS = (2,)


def local_argmax_on(world: int = 2) -> bool:
    """NANOSERVE_TP_LOCAL_ARGMAX for a tensor-parallel group of world ranks:
    unset or empty is the default, on at a measured size (DEFAULT_WORLDS)
    and off at any other; 1/true/on/yes on, 0/false/off/no off; anything
    else is an error, not a silent default."""
    v = os.environ.get(ENV, "").strip().lower()
    if v == "":
        return world in DEFAULT_WORLDS
    if v in _ON:
        return True
    if v in _OFF:
        return False
    raise ValueError(f"{ENV}={v!r}: use 1/true/on/yes or 0/false/off/no")


def local_max(y: torch.Tensor, rank: int, n: int, vocab: int):
    """y [rows, n]: this rank's logits for global indices rank*n ..
    rank*n + n - 1. Returns each row's maximum and its GLOBAL index, the
    lowest among equal maxima (or the first NaN). Columns past the vocabulary
    (the zero rows padding the last rank) never win."""
    valid = vocab - rank * n
    if valid < n:
        y = y.clone()
        y[:, max(valid, 0) :] = float("-inf")
    i = y.argmax(dim=-1)
    v = y.gather(-1, i.unsqueeze(-1)).squeeze(-1)
    return v, i + rank * n


def pick(vals: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """vals, idx [world, rows]: each rank's maximum and its global index, in
    rank order. Per row, the index of the largest value, the lowest rank
    among ties (lower ranks hold lower indices); a NaN beats any number and
    the first NaN wins, as torch.argmax over the joined row."""
    best = vals.amax(dim=0)
    win = torch.where(best.isnan(), vals.isnan(), vals == best)
    r = win.to(torch.uint8).argmax(dim=0)  # the first rank holding it
    return idx.gather(0, r.unsqueeze(0)).squeeze(0)


def gathered_argmax(y: torch.Tensor, group, world: int, rank: int, vocab: int):
    """The global argmax of every row of the split logits y [..., n], the
    same on every rank, from one all-gather of (value, index) pairs."""
    if vocab >= 1 << 24:
        raise ValueError("indices travel as float32: vocabulary must be < 2**24")
    flat = y.reshape(-1, y.shape[-1])
    v, i = local_max(flat, rank, flat.shape[-1], vocab)
    # float32 holds any fp16/bf16/fp32 logit exactly, and an index < 2**24
    pair = torch.stack([v.float(), i.float()], dim=-1).contiguous()  # [rows, 2]
    out = pair.new_empty(world * pair.shape[0], 2)
    if dist.get_backend(group) == "nccl":
        dist.all_gather_into_tensor(out, pair, group=group)
    else:
        dist.all_gather(list(out.chunk(world)), pair, group=group)
    out = out.view(world, pair.shape[0], 2)
    tok = pick(out[..., 0], out[..., 1].long())
    return tok.view(*y.shape[:-1])


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    gathered_argmax = torch.compiler.disable(gathered_argmax)


class LocalArgmaxHead(VocabParallelHead):
    """VocabParallelHead that, while `ids` is set, returns each row's token
    id ([..., 1], long) from gathered_argmax instead of the full logits.
    `ids` must be set the same way on every rank for every forward: the
    two modes run different collectives."""

    def __init__(self, head: VocabParallelHead, rank: int):
        torch.nn.Module.__init__(self)
        self.weight, self.bias = head.weight, head.bias
        self.group, self.world = head.group, head.world
        self.in_features, self.out_features = head.in_features, head.out_features
        self.rank = rank
        self.ids = False

    def forward(self, x):
        if not self.ids:
            return super().forward(x)
        y = F.linear(x, self.weight, self.bias)
        return gathered_argmax(
            y, self.group, self.world, self.rank, self.out_features
        ).unsqueeze(-1)


def enable(model, rank: int) -> bool:
    """Swap model.lm_head for a LocalArgmaxHead sharing its weights; True if
    the model has (or now has) one. A replicated head is left alone."""
    head = getattr(model, "lm_head", None)
    if isinstance(head, LocalArgmaxHead):
        return True
    if type(head) is not VocabParallelHead:
        return False
    if head.out_features >= 1 << 24:
        raise ValueError("indices travel as float32: vocabulary must be < 2**24")
    model.lm_head = LocalArgmaxHead(head, rank)
    print(head_log_line(model, rank, head.world), file=sys.stderr, flush=True)
    return True


@contextlib.contextmanager
def ids_mode(model, on: bool = True):
    """While inside, model's LocalArgmaxHead (if any) returns token ids."""
    head = getattr(model, "lm_head", None)
    if not isinstance(head, LocalArgmaxHead):
        yield
        return
    prev, head.ids = head.ids, on
    try:
        yield
    finally:
        head.ids = prev


def is_ids(t: torch.Tensor) -> bool:
    """A forward's output is token ids (the local argmax), not logits."""
    return t.dtype == torch.long
