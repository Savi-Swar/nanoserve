"""Microbenchmark: attention for a speculative verify step, on CUDA.

The shapes are spec_graph's verify step on Qwen2.5-1.5B (12 query heads, 2
KV heads, head dim 128, block size 16): B sequences, each verified as a
segment of `rows` virtual rows (last token plus a draft of rows - 1) that
attend over ctx + 1 .. ctx + rows tokens of the paged pool. Per cell it
times, with CUDA events, one layer's attention call by:

- per_row: the paged decode kernel with one split, as the captured graph
  runs it today (one program per virtual row and head);
- verify: kernels/verify_attention_triton.py (one program per segment and
  head, K/V read once per segment);
- sdpa: torch scaled_dot_product_attention over K/V already gathered into
  contiguous [B, H, L, D] tensors with a per-row length mask. The gather is
  not timed, so this is a lower bound for an SDPA verify path; T4 (sm75)
  has no FlashAttention-2 kernel, so SDPA picks its memory-efficient or
  math backend (recorded).

Each method's output is checked against per_row (max abs difference).

    python -m bench.verify_attn_bench --out results/verify_attn_bench_t4.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H, HKV, D, BS = 12, 2, 128, 16
LAYERS = 28  # Qwen2.5-1.5B


def build(B: int, rows: int, ctx: int, dev, seed: int = 0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    per_seq = (ctx + rows) // BS + 2
    n_blocks = B * per_seq + 1
    kp = torch.randn(n_blocks * BS, HKV, D, generator=g).half().to(dev)
    vp = torch.randn(n_blocks * BS, HKV, D, generator=g).half().to(dev)
    perm = torch.randperm(n_blocks - 1, generator=g) + 1
    tables, lens, cnt = [], [], []
    for b in range(B):
        row = perm[b * per_seq : (b + 1) * per_seq].tolist()
        for q in range(rows):
            tables.append(row)
            lens.append(ctx + q + 1)
            cnt.append(rows if q == 0 else 0)
    R = B * rows
    q = torch.randn(R, H, D, generator=g).half().to(dev)
    t = torch.tensor(tables, device=dev)
    return q, kp, vp, t, torch.tensor(lens, device=dev), torch.tensor(cnt, device=dev)


def dense(q, kp, vp, tables, lens, B, rows):
    """Contiguous K/V per sequence ([B, H, L, D], KV heads repeated) and a
    boolean mask [B, 1, rows, L] for SDPA; built outside the timed region."""
    L = int(lens.max())
    pos = torch.arange(L, device=q.device)
    ks, vs, masks = [], [], []
    for b in range(B):
        tb = tables[b * rows]
        slot = tb[pos // BS] * BS + pos % BS
        ks.append(kp[slot].permute(1, 0, 2).repeat_interleave(H // HKV, 0))
        vs.append(vp[slot].permute(1, 0, 2).repeat_interleave(H // HKV, 0))
        rl = lens[b * rows : (b + 1) * rows]
        masks.append(pos[None, :] < rl[:, None])
    qd = q.view(B, rows, H, D).permute(0, 2, 1, 3).contiguous()
    return qd, torch.stack(ks), torch.stack(vs), torch.stack(masks)[:, None]


def time_us(fn, warm: int, iters: int, reps: int) -> dict:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            fn()
        b.record()
        torch.cuda.synchronize()
        out.append(1e3 * a.elapsed_time(b) / iters)
    return {"median_us": statistics.median(out), "min_us": min(out), "max_us": max(out)}


def run(a) -> dict:
    from server.kernels import paged_attention_triton as pat
    from server.kernels import verify_attention_triton as vat

    dev = torch.device("cuda")
    pat.FORCE_NUM_SPLITS = 1  # as captured in the graph
    config = vat.pick_config(H, HKV, D, BS, dev, torch.float16)
    print(f"verify kernel config (BLOCK_L, warps, stages): {config}", flush=True)
    cells = []
    for B in a.batches:
        for rows in a.rows:
            for ctx in a.ctx:
                q, kp, vp, tb, lens, cnt = build(B, rows, ctx, dev)
                ref = pat.paged_decode_attention(q, kp, vp, tb, lens, BS)
                ver = vat.paged_verify_attention(q, kp, vp, tb, lens, cnt, BS)
                qd, kd, vd, mask = dense(q, kp, vp, tb, lens, B, rows)
                sd = F.scaled_dot_product_attention(qd, kd, vd, attn_mask=mask)
                sd_rows = sd.permute(0, 2, 1, 3).reshape(B * rows, H, D)
                t = {
                    "per_row": time_us(
                        lambda: pat.paged_decode_attention(q, kp, vp, tb, lens, BS),
                        a.warm,
                        a.iters,
                        a.reps,
                    ),
                    "verify": time_us(
                        lambda: vat.paged_verify_attention(
                            q, kp, vp, tb, lens, cnt, BS
                        ),
                        a.warm,
                        a.iters,
                        a.reps,
                    ),
                    "sdpa": time_us(
                        lambda: F.scaled_dot_product_attention(
                            qd, kd, vd, attn_mask=mask
                        ),
                        a.warm,
                        a.iters,
                        a.reps,
                    ),
                }
                cell = {
                    "B": B,
                    "rows": rows,
                    "ctx": ctx,
                    "us": t,
                    "max_abs_diff_vs_per_row": {
                        "verify": float((ver.float() - ref.float()).abs().max()),
                        "sdpa": float((sd_rows.float() - ref.float()).abs().max()),
                    },
                    "speedup_verify_vs_per_row": t["per_row"]["median_us"]
                    / t["verify"]["median_us"],
                    "per_step_ms_at_28_layers": {
                        k: LAYERS * v["median_us"] / 1e3 for k, v in t.items()
                    },
                }
                cell["verify_config"] = list(config)
                cells.append(cell)
                print(
                    f"B={B} rows={rows} ctx={ctx}: per_row "
                    f"{t['per_row']['median_us']:.1f} us, verify "
                    f"{t['verify']['median_us']:.1f}, sdpa "
                    f"{t['sdpa']['median_us']:.1f}; diff "
                    f"{cell['max_abs_diff_vs_per_row']}",
                    flush=True,
                )
                write(a, cells)
    return {"cells": cells}


def write(a, cells) -> None:
    env = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "sdpa_backends": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
        },
    }
    try:
        import triton

        env["triton"] = triton.__version__
    except ImportError:
        pass
    try:
        from bench.provenance import git_state

        env.update(git_state(ROOT))
    except Exception:  # noqa: BLE001 - provenance is best effort
        pass
    with open(a.out, "w") as f:
        json.dump(
            {
                "args": vars(a),
                "shape": [H, HKV, D, BS],
                "environment": env,
                "cells": cells,
            },
            f,
            indent=1,
        )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    p.add_argument("--rows", type=int, nargs="+", default=[5, 9])
    p.add_argument("--ctx", type=int, nargs="+", default=[384, 640])
    p.add_argument("--warm", type=int, default=20)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument(
        "--out", default=os.path.join(ROOT, "results", "verify_attn_bench.json")
    )
    a = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    run(a)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
