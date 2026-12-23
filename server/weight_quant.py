"""Weight-only int8 / int4 quantization of the decoder's linear layers.

Every `nn.Linear` inside the transformer blocks (attention q/k/v/o and the
MLP gate/up/down projections) is replaced by a module that stores integer
weights and calls torch's fused weight-only matmul, so the full-precision
weight is never rebuilt in memory:

- int8: symmetric, one scale per output channel (`aten._weight_int8pack_mm`,
  CPU and MPS).
- int4: asymmetric, one scale and offset per group of `group_size` input
  channels (default 128), values stored as uint4 and packed by `aten._convert_weight_to_int4pack[_for_cpu]` for `aten._weight_int4pack_mm
  [_for_cpu]` (CPU and MPS).

Activations, the KV cache, the embeddings and the LM head stay in the model
dtype. The LM head is large (151936 x hidden for Qwen2.5) but tied to the
embedding in the small models; it is left alone so the tie holds. Decoding is
memory-bound at small batch, so the expected effect is on weight bytes read
per token: about 2x fewer for int8 and 3.5x for int4 on the quantized layers
(scales add a little). Whether that becomes tokens/s depends on how good the
fused kernels are on this device, which is what bench/weight_quant_study.py
measures. Quantization is not exact: quality is reported as perplexity and
greedy agreement against the unquantized model, never as token exactness.
"""

from __future__ import annotations

import torch
from torch import nn

QUANT_MODES = ("int8", "int4", "int8_aten")


def _device_kind(device) -> str:
    return torch.device(device).type


def int8_quantize(w: torch.Tensor):
    """Symmetric per-output-channel int8: (q int8 [n,k], scale float [n])."""
    w = w.detach().float()
    scale = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale


def int4_quantize(w: torch.Tensor, group_size: int, clip_search: bool = False):
    """Asymmetric group-wise int4, stored as uint4 in [0, 15]:
    (q int32 [n, k], scale float [n, k/g], zero float [n, k/g]) with
    dequant = (q - 8) * scale + zero, the layout the fused kernels take.

    Each group uses its own min..max range (all 16 levels, unlike a
    symmetric grid that wastes one). clip_search shrinks the range by the
    ratio that minimises the group's squared reconstruction error; it is off
    by default because on Qwen2.5-0.5B it lowered weight error but raised
    perplexity (the clipped outliers carry signal): 0.5B on CPU, one fixed
    passage, perplexity 20.05 unquantized, 29.49 symmetric, 24.55
    asymmetric, 42.14 asymmetric with clipping, all at group 128."""
    n, k = w.shape
    wg = w.detach().float().view(n, k // group_size, group_size)
    lo_full, hi_full = wg.amin(-1), wg.amax(-1)
    best_err = best = None
    for r in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75) if clip_search else (1.0,):
        lo, hi = lo_full * r, hi_full * r
        scale = ((hi - lo) / 15.0).clamp(min=1e-8)
        q = torch.round((wg - lo[..., None]) / scale[..., None]).clamp(0, 15)
        err = ((q * scale[..., None] + lo[..., None] - wg) ** 2).sum(-1)
        if best is None:
            best_err, best = err, (q, scale, lo)
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best = (
                torch.where(take[..., None], q, best[0]),
                torch.where(take, scale, best[1]),
                torch.where(take, lo, best[2]),
            )
    q, scale, lo = best
    zero = lo + 8 * scale  # (q - 8) * scale + zero == q * scale + lo
    return q.to(torch.int32).view(n, k), scale, zero


def int8_dequantize(q, scale):
    return q.float() * scale.float()[:, None]


def int4_dequantize(q, scale, zero, group_size: int):
    n, k = q.shape
    qg = q.float().view(n, k // group_size, group_size) - 8
    return (qg * scale[..., None] + zero[..., None]).view(n, k)


class Int8Linear(nn.Module):
    """kernel "gemv": server/kernels/int8_gemv.linear (Triton on CUDA for
    decode rows, dequantize + F.linear for prefill, torch's
    aten._weight_int8pack_mm elsewhere); "aten": torch's kernel on every
    device, the path every int8 figure before this kernel measured (quant mode
    "int8_aten")."""

    def __init__(self, linear: nn.Linear, dtype: torch.dtype, kernel: str = "gemv"):
        super().__init__()
        if kernel not in ("gemv", "aten"):
            raise ValueError(f"kernel must be gemv or aten, got {kernel!r}")
        self.kernel = kernel
        q, scale = int8_quantize(linear.weight)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.register_buffer("weight_int8", q.to(linear.weight.device))
        self.register_buffer("scales", scale.to(linear.weight.device, dtype))
        self.bias = (
            None
            if linear.bias is None
            else nn.Parameter(linear.bias.detach().to(dtype), requires_grad=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kernel == "gemv":
            from .kernels import int8_gemv

            return int8_gemv.linear(x, self.weight_int8, self.scales, self.bias)
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if x2.dtype != self.scales.dtype:
            x2 = x2.to(self.scales.dtype)
        y = torch.ops.aten._weight_int8pack_mm(
            x2.contiguous(), self.weight_int8, self.scales
        )
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shape[:-1], self.out_features)


class Int4Linear(nn.Module):
    def __init__(self, linear: nn.Linear, dtype: torch.dtype, group_size: int = 128):
        super().__init__()
        n, k = linear.out_features, linear.in_features
        if k % group_size:
            raise ValueError(f"in_features {k} not a multiple of group {group_size}")
        dev = linear.weight.device
        q, scale, zero = int4_quantize(linear.weight, group_size)
        self.in_features, self.out_features, self.group_size = k, n, group_size
        self.cpu = _device_kind(dev) == "cpu"
        if self.cpu:
            packed = torch.ops.aten._convert_weight_to_int4pack_for_cpu(q.cpu(), 1)
        else:
            u8 = ((q[:, ::2] << 4) | q[:, 1::2]).to(torch.uint8)
            packed = torch.ops.aten._convert_weight_to_int4pack(u8.to(dev), 8)
        # [k/g, n, 2]: (scale, zero) with dequant = (q - 8) * scale + zero
        sz = torch.stack([scale.T, zero.T], dim=-1).contiguous()
        self.register_buffer("weight_int4", packed.to(dev))
        self.register_buffer("scales_and_zeros", sz.to(dev, dtype))
        self.bias = (
            None
            if linear.bias is None
            else nn.Parameter(linear.bias.detach().to(dtype), requires_grad=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if x2.dtype != self.scales_and_zeros.dtype:
            x2 = x2.to(self.scales_and_zeros.dtype)
        op = (
            torch.ops.aten._weight_int4pack_mm_for_cpu
            if self.cpu
            else torch.ops.aten._weight_int4pack_mm
        )
        y = op(
            x2.contiguous(), self.weight_int4, self.group_size, self.scales_and_zeros
        )
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*shape[:-1], self.out_features)


def _blocks(model: nn.Module) -> nn.Module:
    """The transformer blocks: everything except embeddings and the LM head."""
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise ValueError("model has no .model.layers; cannot find decoder blocks")
    return layers


def quantize_model(
    model: nn.Module, mode: str, group_size: int = 128, dtype: torch.dtype | None = None
) -> dict:
    """Replace the decoder blocks' nn.Linear layers in place. Returns a report:
    layers quantized and skipped, and bytes before and after."""
    if mode not in QUANT_MODES:
        raise ValueError(f"quant must be one of {QUANT_MODES}, got {mode!r}")
    blocks = _blocks(model)
    dtype = dtype or next(model.parameters()).dtype
    before = after = 0
    done, skipped = 0, []
    for name, mod in list(blocks.named_modules()):
        for child_name, child in list(mod.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            nbytes = child.weight.numel() * child.weight.element_size()
            try:
                if mode in ("int8", "int8_aten"):
                    new = Int8Linear(
                        child, dtype, "aten" if mode == "int8_aten" else "gemv"
                    )
                    nb = (
                        new.weight_int8.numel()
                        + new.scales.numel() * new.scales.element_size()
                    )
                else:
                    g = group_size
                    while child.in_features % g and g > 32:
                        g //= 2
                    new = Int4Linear(child, dtype, g)
                    nb = (
                        child.weight.numel() // 2
                        + new.scales_and_zeros.numel()
                        * new.scales_and_zeros.element_size()
                    )
            except (ValueError, RuntimeError) as e:
                skipped.append(f"{name}.{child_name}: {e}")
                continue
            setattr(mod, child_name, new)
            before += nbytes
            after += nb
            done += 1
            del child
    if str(next(iter(blocks.parameters()), torch.empty(0)).device).startswith("mps"):
        torch.mps.empty_cache()
    return {
        "mode": mode,
        "layers": done,
        "skipped": skipped,
        "linear_bytes_before": before,
        "linear_bytes_after": after,
        "group_size": group_size if mode == "int4" else None,
    }


def model_bytes(model: nn.Module) -> int:
    """Bytes held by parameters and buffers (tied tensors counted once)."""
    seen, total = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        total += t.numel() * t.element_size()
    return total
