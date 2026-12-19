"""Fewer, better decode GEMMs: merged projections and the skinny-GEMM table.

Merging. A Qwen2/Llama decoder layer issues seven projections per step:
q, k, v, o, gate, up, down. q/k/v read the same input, and so do gate/up,
so each group can be one GEMM over the concatenated weight ([q; k; v] is
[2048, 1536] on Qwen2.5-1.5B, [gate; up] is [17920, 1536]), whose output is
split back into views. That is 4 GEMMs per layer instead of 7 (vLLM's
QKVParallelLinear / MergedColumnParallelLinear do the same). The weight
bytes read per step do not change; what changes is the number of kernels
and the shape each one gets (one wide GEMM fills the GPU where k_proj's
256 columns could not).

merge_projections() concatenates the weights once, at engine construction,
and re-points the original Linear modules' weights at views of the merged
tensor, so the model holds one copy. The attention and MLP modules switch
class to a subclass whose forward calls the merged linear (the same code as
transformers' forward otherwise); unmerge_projections() switches them back.
Only exact nn.Linear groups merge: LoRA-wrapped, quantized or row-parallel
projections are left alone. Tensor parallel merges each rank's column
shards (the worker ranks merge when rank 0 says so in its "init" op).

Merging and LoRA: LoRALinear wraps q/k/v (and optionally gate/up) and adds
a per-row delta to each one's output. A merged forward would bypass the
wrappers, so merging is skipped when the runner carries a LoRA bank, and
LoRABank() unmerges a model it is given (server/lora.py).

The skinny GEMM (server/kernels/skinny_gemm.py): with a dispatch table
loaded, the decode-shaped projections (merged qkv / gate_up, o, down, and
the lm_head) call skinny_gemm.linear, which runs the Triton kernel for the
(M, N, K) shapes where it measured faster and F.linear for the rest.

Merging is off unless asked for (engine kwarg merge_proj, or
NANOSERVE_MERGE_PROJ=1). The table follows the engine kwarg gemv, else
NANOSERVE_GEMV_TABLE=<table json>; NANOSERVE_GEMV_TABLE=0 (or off, false,
no, empty) turns it off. Unset, a Tesla T4 (sm75) runs the committed T4
table, the one measured and token-gated there (docs/gemv_default.md), and
every other device runs none. The default also stays off for tensor
parallel, a pipeline-sharded model and LoRA adapters, and when no table
shape is a shape of this model.

One engine per model at a time when merging: a captured CUDA graph holds
raw pointers to the weights it was captured against, and merging or
unmerging replaces those tensors.
"""

from __future__ import annotations

import os

import torch
from torch import nn

from .kernels import skinny_gemm

ATTN_GROUP = ("q_proj", "k_proj", "v_proj")
MLP_GROUP = ("gate_proj", "up_proj")


def env_merge() -> bool:
    return os.environ.get("NANOSERVE_MERGE_PROJ", "0") not in ("", "0", "false")


class MergedLinear(nn.Module):
    """One GEMM over concatenated weights; forward returns the per-part
    output views, in the order the parts were given."""

    def __init__(self, parts: list[nn.Linear]):
        super().__init__()
        w = torch.cat([p.weight.detach() for p in parts], dim=0)
        has_b = [p.bias is not None for p in parts]
        b = None
        if any(has_b):
            b = torch.cat(
                [
                    p.bias.detach()
                    if p.bias is not None
                    else torch.zeros(p.out_features, dtype=w.dtype, device=w.device)
                    for p in parts
                ]
            )
        self.weight = nn.Parameter(w, requires_grad=False)
        self.bias = nn.Parameter(b, requires_grad=False) if b is not None else None
        self.sizes = [p.out_features for p in parts]
        self.in_features = w.shape[1]
        self.out_features = w.shape[0]

    def forward(self, x):
        return skinny_gemm.linear(x, self.weight, self.bias).split(self.sizes, dim=-1)


class GemvLinear(nn.Linear):
    """nn.Linear whose forward goes through the skinny-GEMM dispatch. Set as
    a module's __class__ (no copy); restored by switching back."""

    def forward(self, x):
        return skinny_gemm.linear(x, self.weight, self.bias)


def _merged_attn_forward(
    self,
    hidden_states,
    position_embeddings=None,
    attention_mask=None,
    cache=None,
    **kwargs,
):
    # transformers' Qwen2Attention.forward with q/k/v as one GEMM. Older
    # transformers pass the cache as past_key_values.
    pkv = kwargs.pop("past_key_values", None)
    if cache is None:
        cache = pkv
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    q, k, v = self.qkv_proj(hidden_states)
    query_states = q.view(hidden_shape).transpose(1, 2)
    key_states = k.view(hidden_shape).transpose(1, 2)
    value_states = v.view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = self._ns_rope(query_states, key_states, cos, sin)
    if cache is not None:
        key_states, value_states = cache.update(
            key_states, value_states, self.layer_idx, kwargs=kwargs
        )
    attention_interface = self._ns_attn_fns.get_interface(
        self.config._attn_implementation, self._ns_eager
    )
    extra = {}
    if hasattr(self, "sliding_window"):
        extra["sliding_window"] = self.sliding_window
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        **extra,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _merged_mlp_forward(self, x):
    gate, up = self.gate_up_proj(x)
    return self.down_proj(self.act_fn(gate) * up)


_CLASS_CACHE: dict[tuple[type, str], type] = {}


def _merged_class(cls: type, kind: str) -> type:
    key = (cls, kind)
    if key not in _CLASS_CACHE:
        import sys

        ns = {
            "forward": _merged_attn_forward if kind == "attn" else _merged_mlp_forward
        }
        if kind == "attn":
            mod = sys.modules[cls.__module__]
            ns["_ns_rope"] = staticmethod(mod.apply_rotary_pos_emb)
            ns["_ns_eager"] = staticmethod(mod.eager_attention_forward)
            ns["_ns_attn_fns"] = mod.ALL_ATTENTION_FUNCTIONS
        new = type(f"Merged{cls.__name__}", (cls,), ns)
        new._ns_base = cls
        _CLASS_CACHE[key] = new
    return _CLASS_CACHE[key]


def _mergeable(parent: nn.Module, names: tuple[str, ...]) -> bool:
    if "forward" in parent.__dict__:  # a hook or wrapper owns forward
        return False
    lins = [getattr(parent, n, None) for n in names]
    if not all(type(lin) is nn.Linear for lin in lins):
        return False
    w0 = lins[0].weight
    return all(
        lin.in_features == lins[0].in_features
        and lin.weight.dtype == w0.dtype
        and lin.weight.device == w0.device
        for lin in lins
    )


def _merge_group(parent: nn.Module, names: tuple[str, ...], merged_name: str, kind):
    parts = [getattr(parent, n) for n in names]
    merged = MergedLinear(parts)
    # the originals become views of the merged weight (one copy in memory)
    # and are stashed outside the module tree for unmerge
    off = 0
    for p in parts:
        n = p.out_features
        p.weight = nn.Parameter(merged.weight.data[off : off + n], requires_grad=False)
        if p.bias is not None:
            p.bias = nn.Parameter(merged.bias.data[off : off + n], requires_grad=False)
        off += n
    for n in names:
        delattr(parent, n)
    setattr(parent, merged_name, merged)
    object.__setattr__(parent, "_ns_unmerged", dict(zip(names, parts)))
    parent.__class__ = _merged_class(type(parent), kind)


def _layers(model: nn.Module):
    inner = getattr(model, "model", model)
    return list(getattr(inner, "layers", []))


def merge_projections(model: nn.Module) -> int:
    """In place: q/k/v -> qkv_proj and gate/up -> gate_up_proj in every
    decoder layer where they are plain nn.Linear. Returns the number of
    groups merged (0 when nothing applied)."""
    n = 0
    for layer in _layers(model):
        attn, mlp = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
        if attn is not None and _mergeable(attn, ATTN_GROUP):
            _merge_group(attn, ATTN_GROUP, "qkv_proj", "attn")
            n += 1
        if mlp is not None and _mergeable(mlp, MLP_GROUP) and hasattr(mlp, "act_fn"):
            _merge_group(mlp, MLP_GROUP, "gate_up_proj", "mlp")
            n += 1
    return n


def unmerge_projections(model: nn.Module) -> int:
    n = 0
    for layer in _layers(model):
        for parent, merged_name in (
            (getattr(layer, "self_attn", None), "qkv_proj"),
            (getattr(layer, "mlp", None), "gate_up_proj"),
        ):
            if parent is None or "_ns_unmerged" not in parent.__dict__:
                continue
            parent.__class__ = parent._ns_base
            delattr(parent, merged_name)
            for name, lin in parent.__dict__.pop("_ns_unmerged").items():
                setattr(parent, name, lin)
            n += 1
    return n


def is_merged(model: nn.Module) -> bool:
    return any(
        "_ns_unmerged" in getattr(layer, sub).__dict__
        for layer in _layers(model)
        for sub in ("self_attn", "mlp")
        if hasattr(layer, sub)
    )


def _gemv_targets(model: nn.Module) -> list[nn.Module]:
    """The plain nn.Linear projections a decode step runs (anything merged is
    a MergedLinear and dispatches by itself)."""
    out = []
    for layer in _layers(model):
        for sub in ("self_attn", "mlp"):
            parent = getattr(layer, sub, None)
            if parent is None:
                continue
            for name in (*ATTN_GROUP, "o_proj", *MLP_GROUP, "down_proj"):
                lin = getattr(parent, name, None)
                if type(lin) is nn.Linear and "forward" not in lin.__dict__:
                    out.append(lin)
    head = getattr(model, "lm_head", None)
    if type(head) is nn.Linear and "forward" not in head.__dict__:
        out.append(head)
    return out


class DecodeGemm:
    """What apply() changed on one model, and how to undo it."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.merged = 0
        self.gemv_modules: list[nn.Module] = []
        self.table_entries = 0
        # the table came from the device default (NANOSERVE_GEMV_TABLE unset)
        self.table_default = False
        self.notes: list[str] = []

    def undo(self) -> None:
        for lin in self.gemv_modules:
            if type(lin) is GemvLinear:
                lin.__class__ = nn.Linear
        self.gemv_modules = []
        if self.table_entries:
            skinny_gemm.set_table(None)
            self.table_entries = 0
        if self.merged:
            unmerge_projections(self.model)
            self.merged = 0

    def report(self) -> dict:
        return {
            "merged_groups": self.merged,
            "gemv_modules": len(self.gemv_modules),
            "gemv_table_entries": self.table_entries,
            "gemv_table_default": self.table_default,
            "notes": list(self.notes),
        }


def _fused_attention(model) -> bool:
    from .kernels import fused_rope_attention as fra

    return fra.installed(model)


def apply(runner, merge: bool | None = None, gemv: str | dict | None = None):
    """Turn merging and/or the skinny-GEMM table on for runner.model.

    merge: None reads NANOSERVE_MERGE_PROJ. gemv: a table path, an already
    loaded {(M, N, K): cfg} dict, or None to read NANOSERVE_GEMV_TABLE.
    Returns a DecodeGemm whose undo() restores the model."""
    model = runner.model
    h = DecodeGemm(model)
    if merge is None:
        merge = env_merge()
    default = False
    if gemv is None:
        gemv = skinny_gemm.table_path_from_env()
        if gemv is None and skinny_gemm.env_unset():
            gemv = _default_table(runner, h)
            default = gemv is not None
    if merge:
        if getattr(runner, "lora", None) is not None:
            h.notes.append("merge off: LoRA adapters wrap the projections")
        elif getattr(runner, "pipeline", False):
            h.notes.append("merge off: pipeline-sharded model (accelerate hooks)")
        else:
            h.merged = merge_projections(model)
            if not h.merged:
                h.notes.append("merge: no plain nn.Linear q/k/v or gate/up groups")
            elif _fused_attention(model):
                # _mergeable leaves a module whose forward something else
                # owns; the fused launch's forward is one (the paged fused
                # engines install it before this runs, by default on CUDA)
                h.notes.append(
                    "merge: gate/up only; the fused attention launch owns the "
                    "attention forward (NANOSERVE_FUSED_ATTN=0 merges q/k/v too)"
                )
    if gemv:
        dev = getattr(runner, "device", "cpu")
        if not str(dev).startswith("cuda") or not skinny_gemm.HAS_TRITON:
            h.notes.append("gemv off: needs CUDA and triton")
        else:
            name = torch.cuda.get_device_name(torch.device(dev))
            entries = (
                gemv if isinstance(gemv, dict) else skinny_gemm.load_table(gemv, name)
            )
            if default and not _model_entries(model, entries):
                # the whole table as loaded otherwise, as the gate ran it
                entries = {}
                h.notes.append("gemv default off: no table shape in this model")
            if entries:
                h.table_default = default
                skinny_gemm.set_table(entries)
                h.table_entries = len(entries)
                for lin in _gemv_targets(model):
                    lin.__class__ = GemvLinear
                    h.gemv_modules.append(lin)
                warm(model)
    for n in h.notes:
        print(f"[decode_gemm] {n}", flush=True)
    return h


def _default_table(runner, h: DecodeGemm) -> str | None:
    """The device's committed table when NANOSERVE_GEMV_TABLE is unset
    (skinny_gemm.DEFAULT_TABLES), or None. Off for every runner no gate ran
    the table on: tensor parallel (the worker ranks would not swap), a
    pipeline-sharded model, LoRA adapters."""
    dev = str(getattr(runner, "device", "cpu"))
    if not dev.startswith("cuda") or not skinny_gemm.HAS_TRITON:
        return None
    for attr, why in (("tp", "tensor parallel"), ("lora", "LoRA adapters")):
        if getattr(runner, attr, None) is not None:
            h.notes.append(f"gemv default off: {why}")
            return None
    if getattr(runner, "pipeline", False):
        h.notes.append("gemv default off: pipeline-sharded model")
        return None
    d = torch.device(dev)
    return skinny_gemm.default_table(
        torch.cuda.get_device_name(d), torch.cuda.get_device_capability(d)
    )


def _model_entries(model: nn.Module, entries: dict) -> dict:
    """The entries whose (N, K) is the weight shape of a projection this
    model runs (a table measured on another model matches nothing)."""
    shapes = set()
    for m in model.modules():
        if isinstance(m, (MergedLinear, nn.Linear)):
            shapes.add(tuple(m.weight.shape))
    return {k: v for k, v in entries.items() if (k[1], k[2]) in shapes}


@torch.no_grad()
def warm(model: nn.Module) -> None:
    """JIT every table entry this model can hit, so no compile lands inside
    a request or a graph capture."""
    shapes = set()
    for m in model.modules():
        if isinstance(m, (MergedLinear, nn.Linear)):
            w = m.weight
            shapes.add((w.shape[0], w.shape[1], w, getattr(m, "bias", None)))
    seen = set()
    for (M, N, K), _ in skinny_gemm.table().items():
        for n, k, w, b in shapes:
            if (n, k) == (N, K) and (M, N, K, b is None) not in seen:
                seen.add((M, N, K, b is None))
                x = torch.zeros(M, K, dtype=w.dtype, device=w.device)
                skinny_gemm.linear(x, w, b)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
