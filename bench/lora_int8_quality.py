"""What int8 adapter weights cost in output: each adapter's next-token
logits from the fp16 bank against the same adapter from the int8 bank
(LoRABank(quant="int8")), teacher-forced over one fixed text.

The adapters are the study's (bench/lora_study.py: rank --rank on q/k/v/o,
alpha 2 x rank, seed k, std 0.02). For every adapter, one row per adapter
in chunks of --chunk, the model reads the same --tokens tokens three ways:
the plain model, the fp16 bank and the int8 bank. Per adapter and pooled:

    top1_int8      share of positions where int8's argmax equals fp16's
    top1_adapter   share where fp16's argmax equals the plain model's: how
                   much the adapter itself moves the output, the scale
                   top1_int8 is read against
    kl_int8        mean KL(fp16 || int8) over positions, in nats
    kl_adapter     mean KL(fp16 || plain)
    max_logit_diff the largest |fp16 - int8| logit

The forward is the prefill path (the bank's gather, int8 dequantized to the
model's dtype), not the decode kernel; the kernel's arithmetic against the
same dequantized weights is tests/test_lora_int8.py's.

    python -m bench.lora_int8_quality --device cuda --label t4
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

import torch


def text_ids(runner, n: int) -> list[int]:
    """The first n tokens of the study's prompts, joined: held-out text no
    adapter was fitted to (the adapters are random)."""
    from bench.spec_draft_study import PROMPTS

    flat = " ".join(p for g in PROMPTS.values() for p in g)
    ids = list(runner.encode(flat))
    while len(ids) < n:
        ids += ids
    return ids[:n]


def compare(ref: torch.Tensor, got: torch.Tensor) -> dict:
    """ref, got: [rows, T, V] logits. Per row: top-1 agreement, mean KL(ref
    || got) and the largest |ref - got|."""
    ref, got = ref.float(), got.float()
    lr, lg = ref.log_softmax(-1), got.log_softmax(-1)
    kl = (lr.exp() * (lr - lg)).sum(-1).mean(-1)  # [rows]
    top1 = (ref.argmax(-1) == got.argmax(-1)).float().mean(-1)
    diff = (ref - got).abs().amax(dim=(1, 2))
    return {"top1": top1.tolist(), "kl": kl.tolist(), "max_diff": diff.tolist()}


def run(runner, a) -> dict:
    from server.lora import LoRABank, random_adapter

    model = runner.model
    pool = [
        random_adapter(model, r=a.rank, alpha=2.0 * a.rank, seed=k, std=a.std)
        for k in range(a.adapters)
    ]
    banks = {}
    for q in (None, "int8"):
        b = LoRABank(
            model, max_adapters=a.adapters, max_rank=a.rank, kernel=False, quant=q
        )
        for k in range(a.adapters):
            b.load(f"a{k}", pool[k])
        b.apply_pending()
        b.detach()
        banks[q] = b
    ids = torch.tensor(text_ids(runner, a.tokens), device=runner.device)
    rows = []
    with torch.no_grad():
        for lo in range(0, a.adapters, a.chunk):
            names = [f"a{k}" for k in range(lo, min(lo + a.chunk, a.adapters))]
            x = ids.expand(len(names), -1)
            plain = model(input_ids=x, use_cache=False).logits
            out = {}
            for q, b in banks.items():
                b.attach()
                runner.lora = b
                b.set_rows([b.slots[n] for n in names])
                out[q] = model(input_ids=x, use_cache=False).logits
                b.set_rows([0] * len(names))
                b.detach()
                runner.lora = None
            i8 = compare(out[None], out["int8"])
            ad = compare(out[None], plain)
            for j, n in enumerate(names):
                rows.append(
                    {
                        "adapter": n,
                        "top1_int8": i8["top1"][j],
                        "top1_adapter": ad["top1"][j],
                        "kl_int8": i8["kl"][j],
                        "kl_adapter": ad["kl"][j],
                        "max_logit_diff": i8["max_diff"][j],
                    }
                )
            del plain, out
    pooled = {
        k: statistics.fmean(r[k] for r in rows)
        for k in ("top1_int8", "top1_adapter", "kl_int8", "kl_adapter")
    }
    pooled["max_logit_diff"] = max(r["max_logit_diff"] for r in rows)
    pooled["min_top1_int8"] = min(r["top1_int8"] for r in rows)
    pooled["slot_bytes"] = {
        "fp": banks[None].slot_bytes(),
        "int8": banks["int8"].slot_bytes(),
    }
    return {"pooled": pooled, "adapters": rows}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default=None)
    p.add_argument("--adapters", type=int, default=50)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--std", type=float, default=0.02, help="the study's adapters")
    p.add_argument("--chunk", type=int, default=5)
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    from bench.spec_draft_study import environment
    from server.model import ModelRunner

    runner = ModelRunner(a.model, device=a.device)
    res = run(runner, a)
    env = environment(a)
    env.update(
        model=a.model,
        device=str(runner.device),
        dtype=str(runner.dtype),
        torch=torch.__version__,
    )
    out = {"env": env, "args": vars(a), **res}
    name = "lora_int8_quality" + (f"_{a.label}" if a.label else "")
    path = a.out or os.path.join(
        os.path.dirname(__file__), "..", "results", f"{name}.json"
    )
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    pooled = res["pooled"]
    print(
        f"{a.adapters} adapters, {a.tokens} tokens: top-1 int8 vs fp16 "
        f"{pooled['top1_int8']:.4f} (min {pooled['min_top1_int8']:.4f}), "
        f"fp16 adapter vs plain {pooled['top1_adapter']:.4f}; KL int8 "
        f"{pooled['kl_int8']:.2e}, adapter {pooled['kl_adapter']:.2e}"
    )
    print(f"wrote {os.path.normpath(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
