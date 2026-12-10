"""Packed prefill with attention per prompt (NANOSERVE_PACKED_ATTN=per_prompt).

NANOSERVE_PACKED_PREFILL=1 runs a batch's prompts end to end in one row, so
the projections and the MLP run on the real tokens only. With the default
attention (`mask`), that row then attends under one block-diagonal mask, and
the kernel computes every masked query-key pair too. On the L4's shared-prefix
hit batch of 31 that is 376.8k pairs against the padded batch's 174.6k: the
masked attention took 72.1 ms against 21.8, and cancelled 91% of what the
packed GEMMs saved (docs/l4_packed.md#result).

`per_prompt` keeps the GEMMs packed and runs attention per prompt. Inside each
layer, the packed queries are scattered into one padded row per prompt. Each
row's keys are its own cached prefix, followed by its own suffix, gathered
from the packed keys. One SDPA call then runs on those rows, with each
key/value head's query heads folded into its query rows, so no key is copied
per query head. The outputs are gathered back into the packed row. Each prompt computes only against its own
prefix and itself. The cost is the padding of the attention batch, not of the
GEMMs.

The plan, meaning which packed column goes where, is built once per forward
and is set only for that forward (`per_prompt`). Every other forward,
including decode, goes through the attention implementation that was
installed before."""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass

import torch

ATTN_NAME = "nanoserve_packed"
MODES = ("mask", "per_prompt")


def packed_attn_mode() -> str:
    """NANOSERVE_PACKED_ATTN: how a packed prefill attends. `mask` (default)
    is the block-diagonal mask over the whole row; `per_prompt` is attention
    per prompt, described above."""
    mode = os.environ.get("NANOSERVE_PACKED_ATTN", "mask")
    if mode not in MODES:
        raise ValueError(f"NANOSERVE_PACKED_ATTN must be one of {MODES}, not {mode!r}")
    return mode


@dataclass
class Plan:
    """Where each packed column goes. B prompts, S = the longest suffix,
    K = the longest past + S keys per padded row."""

    q_row: torch.Tensor  # [T] the padded row of each packed query
    q_col: torch.Tensor  # [T] its position in that row
    kv_idx: torch.Tensor  # [B, K] the packed key column each padded key reads
    mask: torch.Tensor  # [B, 1, S, K] additive
    B: int
    S: int

    def mask_for(self, g: int) -> torch.Tensor:
        """The mask for g query heads per key/value head: [B, 1, g * S, K],
        query row j * S + s is position s. Built once per forward."""
        if g == 1:
            return self.mask
        cache = self.__dict__.setdefault("_by_g", {})
        if g not in cache:
            cache[g] = self.mask.repeat(1, 1, g, 1)
        return cache[g]


def build_plan(
    segs: list[int], past: list[int], past_of: list[int], dtype, dev
) -> Plan:
    """The same layout packed_mask describes: the distinct pasts end to end
    (past[k] keys each), then the T = sum(segs) suffix queries, with prompt j
    at columns P + sum(segs[:j]). Prompt j reads past past_of[j] (-1 or an
    empty past_of for none). Padded row j holds keys [its past | pad | its
    suffix | pad]. Query q sees all of its past and its suffix up to q."""
    B, S, T, P = len(segs), max(segs), sum(segs), sum(past)
    if not past_of:
        past_of = [-1] * B
    poff = [sum(past[:k]) for k in range(len(past))]
    own = [past[k] if k >= 0 else 0 for k in past_of]
    Lp = max(own)
    K = Lp + S
    soff = torch.tensor([sum(segs[:j]) for j in range(B)])
    seg_t = torch.tensor(segs)
    own_t = torch.tensor(own)
    pstart = torch.tensor([poff[k] if k >= 0 else 0 for k in past_of])

    q_row = torch.repeat_interleave(torch.arange(B), seg_t)
    q_col = torch.arange(T) - soff[q_row]

    kk = torch.arange(K)[None, :]  # [1, K]
    in_past = kk < own_t[:, None]  # [B, K]
    s = kk - Lp  # suffix position of key slot k
    in_suf = (s >= 0) & (s < seg_t[:, None])
    kv_idx = torch.where(
        in_past,
        pstart[:, None] + kk,
        torch.where(in_suf, P + soff[:, None] + s, torch.zeros_like(kk)),
    )
    q = torch.arange(S)[None, :, None]  # [1, S, 1]
    allow = in_past[:, None, :] | (in_suf[:, None, :] & (s[:, None, :] <= q))
    # padded queries (q >= seg) keep whatever they see; their outputs are
    # dropped. A row with nothing allowed would softmax over -inf, so the pad
    # queries are allowed every key.
    pad_q = q >= seg_t[:, None, None]
    allow = allow | pad_q
    neg = torch.finfo(dtype).min
    mask = torch.where(allow, 0.0, neg).to(dtype)[:, None]
    return Plan(
        q_row=q_row.to(dev),
        q_col=q_col.to(dev),
        kv_idx=kv_idx.to(dev),
        mask=mask.to(dev),
        B=B,
        S=S,
    )


_PLAN: Plan | None = None
_FALLBACK: str | None = None


def per_prompt_attention_forward(
    module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs
):
    """transformers attention-interface entry point. query is [1, H, T, D];
    key and value are [1, H_kv, P + T, D] after the cache update. Without a
    plan it is the implementation that was installed before."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    plan = _PLAN
    if plan is None or query.shape[0] != 1:
        fn = ALL_ATTENTION_FUNCTIONS.get_interface(_FALLBACK or "sdpa", None)
        return fn(
            module, query, key, value, attention_mask, dropout=dropout,
            scaling=scaling, **kwargs,
        )  # fmt: skip
    _, H, T, D = query.shape
    KV = key.shape[1]
    g, B, S = H // KV, plan.B, plan.S
    q = query[0].transpose(0, 1)  # [T, H, D]
    qp = q.new_zeros(B, S, H, D)
    qp[plan.q_row, plan.q_col] = q
    # grouped-query attention without repeat_kv: head h reads key/value head
    # h // g, so the g query heads of one key/value head become g * S query
    # rows against its keys. With a mask, transformers' SDPA path instead
    # copies every key and value g times (repeat_kv).
    qg = qp.view(B, S, KV, g, D).permute(0, 2, 3, 1, 4).reshape(B, KV, g * S, D)
    k = key[0].transpose(0, 1)[plan.kv_idx].transpose(1, 2)  # [B, KV, K, D]
    v = value[0].transpose(0, 1)[plan.kv_idx].transpose(1, 2)
    out = torch.nn.functional.scaled_dot_product_attention(
        qg,
        k,
        v,
        attn_mask=plan.mask_for(g),
        dropout_p=dropout if module.training else 0.0,
        scale=scaling,
    )  # [B, KV, g * S, D]
    out = out.view(B, KV, g, S, D).permute(0, 3, 1, 2, 4).reshape(B, S, H, D)
    return out[plan.q_row, plan.q_col][None], None  # [1, T, H, D]


def _register() -> None:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    try:
        ALL_ATTENTION_FUNCTIONS.register(ATTN_NAME, per_prompt_attention_forward)
    except Exception:
        ALL_ATTENTION_FUNCTIONS._global_mapping[ATTN_NAME] = (
            per_prompt_attention_forward
        )
    try:
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS

        sdpa_mask = ALL_MASK_ATTENTION_FUNCTIONS["sdpa"]
        try:
            ALL_MASK_ATTENTION_FUNCTIONS.register(ATTN_NAME, sdpa_mask)
        except Exception:
            ALL_MASK_ATTENTION_FUNCTIONS._global_mapping[ATTN_NAME] = sdpa_mask
    except ImportError:
        pass


@contextlib.contextmanager
def per_prompt(model, plan: Plan):
    """Run one forward of `model` with attention per prompt under `plan`,
    then put back the implementation it had."""
    global _PLAN, _FALLBACK
    _register()
    cfg = model.config
    prev = cfg._attn_implementation
    _PLAN, _FALLBACK = plan, prev
    cfg._attn_implementation = ATTN_NAME
    try:
        yield
    finally:
        cfg._attn_implementation = prev
        _PLAN, _FALLBACK = None, None
