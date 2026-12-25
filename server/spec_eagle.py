"""An EAGLE-style draft head for speculative decoding (Li et al., arXiv
2401.15077): one decoder layer that predicts the target's next feature.

The target's feature f_t is its last hidden state after reading token x_t,
the vector its LM head turns into the logits of x_{t+1}. The head reads
[f_t ; emb(x_{t+1})] at every position, runs one decoder layer of the
target's own shape over them, and predicts f_{t+1}. The target's frozen LM
head turns that into a guess for x_{t+2}. Drafting k tokens is then k steps
of one layer in place of k steps of a whole draft model.

This module is the head, its training loss and the offline replay that
measures how many drafted tokens a target would accept. It is not wired into
the serving engines: docs/spec_eagle_check_t4.md decides whether it should
be.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class EagleHead(nn.Module):
    """fuse([f_t ; e_{t+1}]) -> one Qwen2 decoder layer -> predicted f_{t+1}.

    `config` is the target's: the layer has the target's width, heads and
    MLP. The body is a one-layer Qwen2Model fed embeddings, so it brings its
    own rotary positions, causal mask, KV cache and final norm; its token
    embedding table is dropped (the head never reads token ids)."""

    def __init__(self, config):
        super().__init__()
        from transformers import Qwen2Config, Qwen2Model

        d = config.hidden_size
        kw = {**config.to_dict(), "num_hidden_layers": 1}
        kw.pop("layer_types", None)  # one per layer; rebuilt for one layer
        cfg = Qwen2Config(**kw)
        self.fuse = nn.Linear(2 * d, d)
        self.body = Qwen2Model(cfg)
        self.body.embed_tokens = None
        self.hidden_size = d

    def forward(self, feats, embeds):
        """feats, embeds [B, T, d] -> predicted next features [B, T, d]."""
        x = self.fuse(torch.cat([feats, embeds], dim=-1))
        return self.body(inputs_embeds=x).last_hidden_state

    def init_from(self, hf, last_layer: bool = False):
        """Start the final norm at the target's (the features' own scale);
        with last_layer, also the decoder layer at the target's last one."""
        self.body.norm.load_state_dict(hf.model.norm.state_dict())
        if last_layer:
            self.body.layers[0].load_state_dict(hf.model.layers[-1].state_dict())
        return self


def head_inputs(feats, tokens, embed):
    """Align one teacher-forced sequence batch for the head.

    feats [B, T, d]: the target's features, f_t after reading tokens[:, t].
    The head at position t reads f_t and the embedding of the token after
    it, and is trained to give f_{t+1}; the token its guess is scored on is
    the target's own argmax after f_{t+1}. Returns (feats_in, embeds_in,
    feats_out), each [B, T-1, ...]."""
    return feats[:, :-1], embed(tokens[:, 1:]), feats[:, 1:]


def eagle_loss(
    pred,
    want,
    lm_head,
    mask,
    labels=None,
    ce_weight: float = 0.1,
    chunk: int = 2048,
):
    """EAGLE's loss: SmoothL1 on the features plus ce_weight times the cross
    entropy of the frozen LM head's logits on the predicted features against
    the target's own argmax on the true ones (`labels` [B, T] when the
    caller has them, else computed here). mask [B, T] marks real positions.
    The LM head runs in chunks: its logits are vocab-wide."""
    m = mask.reshape(-1)
    p = pred.reshape(-1, pred.shape[-1])[m]
    w = want.reshape(-1, want.shape[-1])[m]
    lab = None if labels is None else labels.reshape(-1)[m]
    reg = F.smooth_l1_loss(p.float(), w.float())
    ce = p.new_zeros((), dtype=torch.float32)
    hit = 0
    for lo in range(0, p.shape[0], chunk):
        if lab is None:
            with torch.no_grad():
                label = lm_head(w[lo : lo + chunk]).argmax(-1)
        else:
            label = lab[lo : lo + chunk]
        logits = lm_head(p[lo : lo + chunk]).float()
        ce = ce + F.cross_entropy(logits, label, reduction="sum")
        hit += int((logits.argmax(-1) == label).sum())
    n = max(p.shape[0], 1)
    ce = ce / n
    return reg + ce_weight * ce, {
        "reg": float(reg.detach()),
        "ce": float(ce.detach()),
        "top1": hit / n,
        "positions": int(p.shape[0]),
    }


@torch.no_grad()
def leading_matches(head, lm_head, embed, feats, tokens, tf, p: int, kmax: int) -> int:
    """How many of up to kmax drafted tokens a verify would accept in a round
    that starts with tokens[: p + 1] committed.

    The last committed token is the target's own, so its feature is not
    known yet: the head has the true pairs (f_t, x_{t+1}) for t < p. Its
    first guess, for x_{p+1}, comes from tf[p - 1], the teacher-forced
    prediction of f_p. Each later guess feeds the head its own predicted
    feature with the token it just drafted (equal to the target's, or the
    round has ended), one position further."""
    T = tokens.shape[0]
    f_pred = tf[p - 1 : p]  # predicted f_p, [1, d]
    extra_f, extra_x = [], []
    got = 0
    for j in range(kmax):
        pos = p + 1 + j
        if pos >= T:
            break
        guess = lm_head(f_pred[-1:]).argmax(-1)
        if int(guess) != int(tokens[pos]):
            break
        got += 1
        if j == kmax - 1 or pos + 1 >= T:
            break
        extra_f.append(f_pred[-1:])
        extra_x.append(guess)
        fs = torch.cat([feats[:p], *extra_f])[None]
        xs = torch.cat([tokens[1 : p + 1], *extra_x])[None]
        f_pred = head(fs, embed(xs))[0, -1:]
    return got


@torch.no_grad()
def replay(head, lm_head, embed, feats, tokens, start: int, ks) -> dict:
    """Replay speculative rounds for one sequence against what the target
    wrote, and count what a verify would accept.

    tokens [T] is the prompt plus the target's greedy continuation, feats
    [T, d] its features, start the first generated index. A round at p
    drafts k tokens for positions p + 1 .. p + k; the target accepts the
    leading drafts equal to its own tokens and adds its next one, so the
    round commits accepted + 1 tokens, as server/spec_draft.py's rounds do.

    Returns {k: {"rounds", "tokens", "accept_at": [[hits, tries], ...] by
    draft position}}; tokens / rounds is what a round yields."""
    T = tokens.shape[0]
    kmax = max(ks)
    tf = head(feats[None, : T - 1], embed(tokens[None, 1:]))[0]
    memo: dict[int, int] = {}
    out = {}
    for k in ks:
        acc_at = [[0, 0] for _ in range(k)]
        rounds = total = 0
        p = start
        while p < T - 1:
            if p not in memo:
                memo[p] = leading_matches(
                    head, lm_head, embed, feats, tokens, tf, p, kmax
                )
            got = min(memo[p], k)
            for j in range(k):
                if p + 1 + j >= T or j > got:
                    break
                acc_at[j][1] += 1
                acc_at[j][0] += int(j < got)
            rounds += 1
            total += min(got + 1, T - 1 - p)
            p += got + 1
        out[k] = {"rounds": rounds, "tokens": total, "accept_at": acc_at}
    return out


def one_layer(runner):
    """Cut a ModelRunner's model to its first decoder layer, in place: the
    head's shape (one layer, the final norm, the LM head) without its fuse
    projection, for timing a head step through the engine's graphed decode
    path. Returns the runner."""
    hf = runner.model
    hf.model.layers = nn.ModuleList(list(hf.model.layers)[:1])
    hf.config.num_hidden_layers = 1
    if getattr(hf.config, "layer_types", None):
        hf.config.layer_types = list(hf.config.layer_types)[:1]
    return runner
