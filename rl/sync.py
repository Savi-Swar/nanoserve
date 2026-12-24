"""Trainer weights into the running engine, in place (DECISIONS.md, D-E-2).

After each optimizer step the policy's parameters are copied into the
tensors nanoserve's model already holds: same storage, new values. Nothing
is reallocated, so the engine keeps running: its CUDA graphs captured
pointers to these tensors and replay the new weights; there is no restart
and no checkpoint round trip.

Merged projections (server/decode_gemm.py) are the one layout difference.
q/k/v become one qkv_proj and gate/up one gate_up_proj, and the original
Linear modules survive only as views into the merged weight, stashed in the
parent's _ns_unmerged. The resolver follows a trainer name like
model.layers.3.self_attn.q_proj.weight through that stash, so the copy lands
in the right rows of the merged weight.

Not supported, and refused: weight-quantized engines (the int8/int4 codes
are not the policy's weights), LoRA engines, tensor parallel (each rank
holds a shard), and an engine whose prefix cache could serve KV computed
under the old weights.
"""

from __future__ import annotations

import torch
from torch import nn


def _resolve(engine: nn.Module, name: str) -> torch.Tensor:
    """The engine tensor a trainer parameter name refers to."""
    *path, leaf = name.split(".")
    mod = engine
    for part in path:
        nxt = getattr(mod, part, None)
        if nxt is None:
            stash = mod.__dict__.get("_ns_unmerged", {})
            if part not in stash:
                raise KeyError(f"{name}: no '{part}' under {type(mod).__name__}")
            nxt = stash[part]
        mod = nxt
    t = getattr(mod, leaf, None)
    if not isinstance(t, torch.Tensor):
        raise KeyError(f"{name}: '{leaf}' is not a tensor on {type(mod).__name__}")
    return t


def plan(
    policy: nn.Module, engine: nn.Module
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(source, destination) per trainer parameter, shapes checked once. A
    tied parameter appears once in named_parameters and updates both uses."""
    pairs = []
    for name, p in policy.named_parameters():
        dst = _resolve(engine, name)
        if dst.shape != p.shape:
            raise ValueError(
                f"{name}: trainer {tuple(p.shape)} vs engine {tuple(dst.shape)}"
            )
        pairs.append((p, dst))
    return pairs


def check_engine(runner, state=None) -> None:
    if getattr(runner, "quant", None):
        raise ValueError("weight sync into a weight-quantized engine is not supported")
    if getattr(runner, "lora", None) is not None:
        raise ValueError("weight sync into a LoRA engine is not supported")
    tp = getattr(runner, "tp", None)
    if tp is not None and getattr(tp, "world", 1) > 1:
        raise ValueError("weight sync into a tensor-parallel engine is not supported")
    if state is not None and getattr(state, "prefix_cache", False):
        raise ValueError("the prefix cache would serve KV from the old weights")


class WeightSync:
    """Copies a trainer model's parameters into an engine's model in place.

    Build once (it resolves every name and checks shapes), then call
    sync() after each optimizer step. Returns the bytes written."""

    def __init__(self, policy: nn.Module, runner, state=None):
        check_engine(runner, state)
        self.pairs = plan(policy, runner.model)
        self.runner = runner
        self.syncs = 0

    @torch.no_grad()
    def sync(self) -> int:
        n = 0
        for src, dst in self.pairs:
            dst.copy_(src.detach(), non_blocking=True)
            n += dst.numel() * dst.element_size()
        if str(self.runner.device).startswith("cuda"):
            torch.cuda.synchronize(self.runner.device)
        self.syncs += 1
        return n
