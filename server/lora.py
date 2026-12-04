"""Multi-LoRA serving: many adapters over one base model, mixed in one batch.

Every target projection (q/k/v/o by default) is wrapped once at startup by
LoRALinear. The adapters live in per-projection slot banks:

    A[slot]  [S + 1, R, in]     zero-padded to the bank's max rank R
    B[slot]  [S + 1, out, R]
    scale[slot]                 lora_alpha / r

Slot 0 is all zeros and means "no adapter", so a batch can mix base-model
rows with any number of adapters. Each forward reads one int per row (the
row's slot) and adds  scale * (x A[slot]^T) B[slot]^T  to the base output:
two batched matmuls over per-row gathered weights, the BGMV shape from
Punica / S-LoRA written in plain torch. A batch where every row is slot 0
skips the adapter math entirely.

The per-row gather (A[slot]^T and scale * B[slot]^T, made contiguous) is
cached on each projection and rebuilt only when the bank's epoch moves:
set_rows with a different slot list, or any load/unload. In decode a row
keeps its slot until a request joins or leaves, so a steady batch pays two
ops per projection per step (bmm, then baddbmm into the base output)
instead of seven. The cache costs batch x (in + out) x R values per
projection.

Hot swap: load() and unload() only queue work; the engine thread applies it
at the start of its next forward (apply_pending), so the slot tensors never
change under a running forward. A slot is reused only after every request
that was admitted with the old adapter has finished (refcount), so an
in-flight request never sees its weights replaced.

Adapters are read in PEFT's format: adapter_config.json (r, lora_alpha,
target_modules) and adapter_model.safetensors with keys like
base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight.
"""

from __future__ import annotations

import json
import os
import re
import threading

import torch
from torch import nn

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
_KEY = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.weight$")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, bank: LoRABank, key: tuple[int, str]):
        super().__init__()
        self.base = base
        self.bank = bank
        self.key = key
        S, R = bank.max_adapters + 1, bank.max_rank
        dev, dt = base.weight.device, base.weight.dtype
        self.A = torch.zeros(S, R, base.in_features, device=dev, dtype=dt)
        self.B = torch.zeros(S, base.out_features, R, device=dev, dtype=dt)
        self._epoch = -1
        self._aT: torch.Tensor | None = None  # [B, in, R]
        self._bT: torch.Tensor | None = None  # [B, R, out], scale folded in

    @property
    def weight(self):  # code that inspects q_proj.weight still works
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        idx = self.bank.rows
        if idx is None:
            return y
        if self._epoch != self.bank.epoch:
            # per-row adapter weights gathered by slot, once per epoch
            s = self.bank.scale_t.index_select(0, idx).to(self.B.dtype)[:, None, None]
            self._aT = self.A.index_select(0, idx).transpose(1, 2).contiguous()
            self._bT = (self.B.index_select(0, idx) * s).transpose(1, 2).contiguous()
            self._epoch = self.bank.epoch
        # x [B, T, in] -> [B, T, R] -> += [B, T, out]
        return torch.baddbmm(y, torch.bmm(x, self._aT), self._bT)


class LoRABank:
    def __init__(
        self,
        model: nn.Module,
        max_adapters: int = 64,
        max_rank: int = 16,
        targets: tuple[str, ...] = DEFAULT_TARGETS,
    ):
        self.max_adapters = max_adapters
        self.max_rank = max_rank
        self.targets = tuple(targets)
        self.layers: dict[tuple[int, str], LoRALinear] = {}
        self._parents: dict[tuple[int, str], nn.Module] = {}
        # merged q/k/v or gate/up (server/decode_gemm.py) would run one GEMM
        # past the per-projection wrappers: split them back first
        from .decode_gemm import is_merged, unmerge_projections

        if is_merged(model):
            unmerge_projections(model)
        layers = model.model.layers
        for li, layer in enumerate(layers):
            for parent in (layer.self_attn, getattr(layer, "mlp", None)):
                if parent is None:
                    continue
                for name in self.targets:
                    lin = getattr(parent, name, None)
                    if isinstance(lin, nn.Linear):
                        wrapped = LoRALinear(lin, self, (li, name))
                        setattr(parent, name, wrapped)
                        self.layers[(li, name)] = wrapped
                        self._parents[(li, name)] = parent
        if not self.layers:
            raise ValueError(f"no target projections {self.targets} found")
        first = next(iter(self.layers.values()))
        self.device = first.A.device
        self.scale = [0.0] * (max_adapters + 1)
        self.scale_t = torch.zeros(max_adapters + 1, device=self.device)
        self.slots: dict[str, int] = {}  # adapter name -> slot
        self.refs = [0] * (max_adapters + 1)
        self.draining: set[str] = set()
        self.rows: torch.Tensor | None = None
        self._row_slots: list[int] | None = None
        # bumped whenever rows or slot contents change; LoRALinear caches its
        # gathered weights per epoch
        self.epoch = 0
        self._lock = threading.Lock()
        self._pending: list[tuple] = []
        self.loads = 0

    def detach(self) -> None:
        """Put the plain projections back (the no-LoRA baseline); the slot
        banks are kept, so attach() restores every loaded adapter."""
        for key, lin in self.layers.items():
            setattr(self._parents[key], key[1], lin.base)
        self.rows = None
        self._row_slots = None
        self.epoch += 1

    def attach(self) -> None:
        for key, lin in self.layers.items():
            setattr(self._parents[key], key[1], lin)

    # --- control plane (any thread) -----------------------------------
    def load(self, name: str, source) -> None:
        """Queue adapter `name` from a PEFT directory or a parsed dict
        {"r", "alpha", "weights": {(layer, proj): (A [r,in], B [out,r])}}."""
        parsed = read_peft(source) if isinstance(source, (str, os.PathLike)) else source
        if parsed["r"] > self.max_rank:
            raise ValueError(f"rank {parsed['r']} above the bank's {self.max_rank}")
        unknown = [k for k in parsed["weights"] if k not in self.layers]
        if unknown:
            raise ValueError(
                f"adapter targets modules the bank does not wrap: {unknown[:3]}"
            )
        with self._lock:
            if name in self.slots and name not in self.draining:
                raise ValueError(f"adapter {name!r} already loaded")
            taken = set(self.slots.values()) | {
                p[2] for p in self._pending if p[0] == "load"
            }
            free = [
                s
                for s in range(1, self.max_adapters + 1)
                if s not in taken and self.refs[s] == 0
            ]
            if not free:
                raise RuntimeError(f"all {self.max_adapters} adapter slots in use")
            self._pending.append(("load", name, free[0], parsed))

    def unload(self, name: str) -> None:
        with self._lock:
            if name not in self.slots:
                raise KeyError(name)
            self._pending.append(("unload", name))

    def names(self) -> list[str]:
        with self._lock:
            pend = [p[1] for p in self._pending if p[0] == "load"]
            gone = {p[1] for p in self._pending if p[0] == "unload"}
            return sorted((set(self.slots) - self.draining - gone) | set(pend))

    # --- data plane (engine thread) -----------------------------------
    def apply_pending(self) -> None:
        if not self._pending:
            return
        with self._lock:
            work, self._pending = self._pending, []
        for item in work:
            if item[0] == "load":
                _, name, slot, parsed = item
                self._write(slot, parsed)
                self.scale[slot] = parsed["alpha"] / parsed["r"]
                self.draining.discard(name)
                self.slots[name] = slot
                self.loads += 1
            else:
                name = item[1]
                slot = self.slots.get(name)
                if slot is None:
                    continue
                self.draining.add(name)
                if self.refs[slot] == 0:
                    self._free(name)
        self.scale_t = torch.tensor(self.scale, device=self.device)
        self.epoch += 1

    def _write(self, slot: int, parsed: dict) -> None:
        r = parsed["r"]
        for key, lin in self.layers.items():
            lin.A[slot].zero_()
            lin.B[slot].zero_()
            ab = parsed["weights"].get(key)
            if ab is not None:
                A, B = ab
                lin.A[slot, :r].copy_(A.to(lin.A.dtype))
                lin.B[slot, :, :r].copy_(B.to(lin.B.dtype))

    def _free(self, name: str) -> None:
        slot = self.slots.pop(name)
        self.draining.discard(name)
        for lin in self.layers.values():
            lin.A[slot].zero_()
            lin.B[slot].zero_()
        self.scale[slot] = 0.0

    def has(self, name: str) -> bool:
        """Engine thread: is `name` loaded and accepting new requests?"""
        self.apply_pending()
        return name in self.slots and name not in self.draining

    def acquire(self, name: str | None) -> int:
        """Slot for a newly admitted request (0 = base model)."""
        if not name:
            return 0
        self.apply_pending()
        if name not in self.slots or name in self.draining:
            raise KeyError(f"adapter {name!r} not loaded")
        slot = self.slots[name]
        self.refs[slot] += 1
        return slot

    def release(self, slot: int) -> None:
        if slot == 0:
            return
        self.refs[slot] -= 1
        if self.refs[slot] == 0:
            for name, s in list(self.slots.items()):
                if s == slot and name in self.draining:
                    self._free(name)
                    self.scale_t = torch.tensor(self.scale, device=self.device)
                    self.epoch += 1

    def set_rows(self, slots: list[int]) -> None:
        """Slots of the rows in the next forward, in batch order."""
        self.apply_pending()
        slots = list(slots)
        if slots == self._row_slots:
            return  # same rows as the last forward: keep the cached gathers
        self._row_slots = slots
        self.epoch += 1
        if not any(slots):
            self.rows = None
        else:
            self.rows = torch.tensor(slots, device=self.device, dtype=torch.long)


def read_peft(path) -> dict:
    """PEFT adapter directory -> {"r", "alpha", "weights"}."""
    from safetensors.torch import load_file

    with open(os.path.join(path, "adapter_config.json")) as f:
        cfg = json.load(f)
    st = os.path.join(path, "adapter_model.safetensors")
    raw = load_file(st)
    pairs: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    for k, v in raw.items():
        m = _KEY.search(k)
        if m:
            pairs.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = v
    weights = {k: (d["A"], d["B"]) for k, d in pairs.items() if "A" in d and "B" in d}
    if not weights:
        raise ValueError(f"no lora_A/lora_B pairs in {st}")
    r = int(cfg["r"])
    return {"r": r, "alpha": float(cfg.get("lora_alpha", r)), "weights": weights}


def write_peft(path, parsed: dict, targets=DEFAULT_TARGETS) -> None:
    """Inverse of read_peft (tests and the synthetic-adapter study)."""
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    out = {}
    for (li, proj), (A, B) in parsed["weights"].items():
        group = "mlp" if proj in ("gate_proj", "up_proj", "down_proj") else "self_attn"
        pre = f"base_model.model.model.layers.{li}.{group}.{proj}"
        out[f"{pre}.lora_A.weight"] = A.contiguous()
        out[f"{pre}.lora_B.weight"] = B.contiguous()
    save_file(out, os.path.join(path, "adapter_model.safetensors"))
    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        json.dump(
            {
                "r": parsed["r"],
                "lora_alpha": parsed["alpha"],
                "target_modules": sorted({p for _, p in parsed["weights"]}),
                "peft_type": "LORA",
            },
            f,
        )


def random_adapter(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    seed: int = 0,
    targets=DEFAULT_TARGETS,
    std: float = 0.05,
) -> dict:
    """A synthetic adapter shaped for `model` (B nonzero, unlike a freshly
    initialized PEFT adapter, so it actually changes outputs)."""
    g = torch.Generator().manual_seed(seed)
    weights = {}
    for li, layer in enumerate(model.model.layers):
        for parent in (layer.self_attn, getattr(layer, "mlp", None)):
            if parent is None:
                continue
            for name in targets:
                lin = getattr(parent, name, None)
                base = lin.base if isinstance(lin, LoRALinear) else lin
                if isinstance(base, nn.Linear):
                    A = torch.randn(r, base.in_features, generator=g) * std
                    B = torch.randn(base.out_features, r, generator=g) * std
                    weights[(li, name)] = (A, B)
    return {"r": r, "alpha": alpha, "weights": weights}


def merged_state(model: nn.Module, parsed: dict) -> dict[str, torch.Tensor]:
    """The base weights with one adapter merged in (W + scale * B @ A): the
    reference a LoRA row must reproduce."""
    scale = parsed["alpha"] / parsed["r"]
    sd = {}
    for (li, proj), (A, B) in parsed["weights"].items():
        layer = model.model.layers[li]
        parent = (
            layer.mlp
            if proj in ("gate_proj", "up_proj", "down_proj")
            else layer.self_attn
        )
        lin = getattr(parent, proj)
        base = lin.base if isinstance(lin, LoRALinear) else lin
        W = base.weight.detach().float() + scale * (B.float() @ A.float())
        sd[(li, proj)] = W.to(base.weight.dtype)
    return sd
