"""GRPO: group-relative advantages and the clipped policy loss.

DeepSeekMath (arXiv 2402.03300, sec. 4.1) samples G completions per prompt
and uses each completion's reward relative to its group as the advantage of
every token in it, with no critic. Dr. GRPO (arXiv 2503.20783, sec. 3) drops
the two normalizations that bias it: the division by the group's reward
standard deviation, and the division of each completion's loss by its own
length. The defaults here follow Dr. GRPO (DECISIONS.md, D-A-2); the
original form is one flag away for the comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def group_advantages(
    rewards: torch.Tensor, group: int, std_norm: bool = False, eps: float = 1e-6
) -> torch.Tensor:
    """rewards: [P * G], grouped contiguously (prompt 0's G samples first).
    Returns the advantage per completion: reward minus its group's mean,
    divided by the group's standard deviation only when std_norm."""
    if rewards.dim() != 1 or rewards.numel() % group:
        raise ValueError(
            f"{rewards.numel()} rewards do not split into groups of {group}"
        )
    r = rewards.float().view(-1, group)
    adv = r - r.mean(dim=1, keepdim=True)
    if std_norm:
        adv = adv / (r.std(dim=1, keepdim=True) + eps)
    return adv.reshape(-1)


def token_logprobs(
    logits: torch.Tensor, targets: torch.Tensor, chunk: int = 1024
) -> torch.Tensor:
    """log p(target) per position. logits: [B, T, V] for positions predicting
    targets [B, T]. Rows of the flattened [B*T, V] go through log_softmax a
    chunk at a time in fp32, so the full fp32 logits never exist at once (a
    152k vocabulary makes them gigabytes)."""
    B, T, V = logits.shape
    flat = logits.reshape(B * T, V)
    tgt = targets.reshape(B * T)
    out = torch.empty(B * T, dtype=torch.float32, device=logits.device)
    for i in range(0, B * T, chunk):
        lp = F.log_softmax(flat[i : i + chunk].float(), dim=-1)
        out[i : i + chunk] = lp.gather(-1, tgt[i : i + chunk, None])[:, 0]
    return out.view(B, T)


def sequence_logprobs(model, input_ids, attention_mask) -> torch.Tensor:
    """Per-token log-probs of each row's completion under model.

    input_ids: [B, L], prompt then completion, right-padded. Returns [B, L - 1] where position t holds log p(token
    t+1 | tokens <= t); a caller masks it to completion tokens with
    completion_mask()."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    return token_logprobs(logits[:, :-1], input_ids[:, 1:])


def completion_logprobs(
    model, input_ids, attention_mask, mask, chunk: int = 256
) -> torch.Tensor:
    """sequence_logprobs at the positions mask selects ([B, L - 1], from
    completion_mask), zero elsewhere.

    The LM head runs on the selected positions only, chunk at a time, and
    each chunk is recomputed in the backward pass, so at most one chunk of
    vocabulary-sized tensors exists at once. sequence_logprobs keeps them for
    every position, the prompt's included, and a MATH prompt of 850 tokens
    put D-P-1's first training run past a T4's memory."""
    hidden = model.model(
        input_ids=input_ids, attention_mask=attention_mask
    ).last_hidden_state
    keep = mask.bool()
    rows, targets = hidden[:, :-1][keep], input_ids[:, 1:][keep]

    def score(h, t):
        lp = F.log_softmax(model.lm_head(h).float(), dim=-1)
        return lp.gather(-1, t[:, None])[:, 0]

    # with every completion empty, one empty chunk keeps the graph, so
    # backward gives zeros instead of raising
    parts = [
        checkpoint(
            score, rows[i : i + chunk], targets[i : i + chunk], use_reentrant=False
        )
        for i in range(0, max(1, len(rows)), chunk)
    ]
    out = torch.zeros(keep.shape, dtype=torch.float32, device=hidden.device)
    return out.masked_scatter(keep, torch.cat(parts))


def completion_mask(
    attention_mask: torch.Tensor, n_prompt: torch.Tensor
) -> torch.Tensor:
    """[B, L - 1] mask, aligned with sequence_logprobs: 1 where the predicted
    token is a completion token (past the prompt, before the padding)."""
    B, L = attention_mask.shape
    pos = torch.arange(1, L, device=attention_mask.device)[None, :]
    return ((pos >= n_prompt[:, None]) & attention_mask[:, 1:].bool()).float()


def kl_k3(logp: torch.Tensor, ref_logp: torch.Tensor) -> torch.Tensor:
    """DeepSeekMath's per-token KL estimator (eq. 4), always >= 0:
    exp(ref - logp) - (ref - logp) - 1."""
    d = ref_logp - logp
    return torch.exp(d) - d - 1


@dataclass
class LossStats:
    loss: float
    clip_frac: float  # fraction of completion tokens whose ratio was clipped
    ratio_mean: float
    kl: float  # mean per-token k3 KL to the reference (0 when there is none)
    tokens: int


def policy_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    mask: torch.Tensor,
    clip: float = 0.2,
    norm: float | None = None,
    ref_logp: torch.Tensor | None = None,
    beta: float = 0.0,
) -> tuple[torch.Tensor, LossStats]:
    """The clipped surrogate, to minimize.

    logp, old_logp, mask: [B, T]; adv: [B]. Each token's term is
    -min(r * A, clip(r, 1 - clip, 1 + clip) * A), with r = exp(logp -
    old_logp). norm=None averages each row over its own tokens and then the
    rows (the original GRPO); a number divides the masked sum by that
    constant (Dr. GRPO: max completion length times the rows in the whole
    step, the same for every micro-batch). beta > 0 adds beta times the k3
    KL to ref_logp per token."""
    ratio = torch.exp(logp - old_logp)
    a = adv[:, None]
    surr = torch.minimum(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a)
    per_tok = -surr
    kl = torch.zeros_like(logp)
    if beta:
        if ref_logp is None:
            raise ValueError("beta > 0 needs the reference log-probs")
        kl = kl_k3(logp, ref_logp)
        per_tok = per_tok + beta * kl
    m = mask
    if norm is None:
        loss = ((per_tok * m).sum(1) / m.sum(1).clamp(min=1)).mean()
    else:
        loss = (per_tok * m).sum() / norm
    with torch.no_grad():
        n = m.sum().clamp(min=1)
        clipped = ((ratio - 1).abs() > clip).float()
        stats = LossStats(
            loss=float(loss),
            clip_frac=float((clipped * m).sum() / n),
            ratio_mean=float((ratio * m).sum() / n),
            kl=float((kl * m).sum() / n),
            tokens=int(m.sum()),
        )
    return loss, stats
