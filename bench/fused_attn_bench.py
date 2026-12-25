"""The fused rotary + KV write + paged decode attention kernel
(server/kernels/fused_rope_attention.py) against the unfused path.

Four modes, all CUDA (the case builder is shared with the CPU tests):

correct   the fused Triton launch vs the unfused Triton path (torch rotary,
          index_copy_ into the pool, paged_decode_attention) at the same
          split count: output and both pools compared bit for bit; and vs
          the pure-torch reference (fp32 tiled mirror) with a tolerance.
          Cases cover GQA (groups 1 to 7), lengths ending mid-block and on
          a block edge, length 1, scattered block ids, head_dim 64 and 128,
          split counts 1 and 4; plus CUDA-graph capture and replay after the
          lengths and tables change.
micro     per-step time of the attention block (28 layers, separate pools so
          L2 does not flatter the reads), each variant captured in one CUDA
          graph and replayed: unfused (rotary + KV write + lens+1 + attention),
          fused, and attention alone; split counts 1 and the listed ones.
          Variants interleave within every repeat (rotated order) so clock
          drift hits all of them; mean, min and max over repeats.
serve     the paged_fused_graph and paged_fused_graph_compiled engines with
          the flag off and on, the same greedy requests through the engine's
          worker loop: per-request token exactness off vs on, and end-to-end
          tok/s (includes prefill) over repeated runs.

gate      the paged fused engines as they start with NANOSERVE_FUSED_ATTN
          unset (the launch on, their default on CUDA) against the same
          engines with it off, at max batch 1, 8 and 32: twice the batch in
          greedy requests of staggered lengths, all queued before the worker
          starts, so the second half joins as rows leave. Passes when every
          request's tokens match, the default engine reports flag 1 and the
          off engine 0, and the kernel launched. No timing is recorded.

    python -m bench.fused_attn_bench correct
    python -m bench.fused_attn_bench micro --ctx 128 --batches 8 32 --label short
    python -m bench.fused_attn_bench micro --ctx 512 2048 8192 --batches 1 8 \\
        --splits 1 2 4 8 16 --label longctx
    python -m bench.fused_attn_bench serve --batch 32
    python -m bench.fused_attn_bench gate --max-tokens 64
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import statistics
import threading
import time

import torch

# Qwen2.5-1.5B attention shape (H, H_kv, D) and depth
H, HKV, D, LAYERS = 12, 2, 128, 28
BS = 16


# ---------------------------------------------------------------------------
# cases (shared with tests/test_fused_rope_attention.py)
# ---------------------------------------------------------------------------
def rope_cos_sin(pos: torch.Tensor, d: int, dtype, base: float = 1e6):
    """cos/sin [B, d] the way transformers builds them (fp32, then cast)."""
    inv = 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    f = pos.float().cpu()[:, None] * inv[None, :]
    emb = torch.cat((f, f), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def make_case(
    B, h, hkv, d, lens_before, device="cpu", dtype=torch.float32, seed=0, bs=BS,
    shared=0,
):  # fmt: skip
    """Random q/k/v, cos/sin at each row's position, pools with every row's
    history filled, block ids scattered (a random permutation), table rows
    padded with junk ids past the used blocks. lens_before excludes this
    step's token; slots is where it lands.

    shared > 0: every row's first shared // bs blocks are the same physical
    blocks (a prefix cache hit on a common preamble); the rest are the row's
    own. Each row must already hold the shared tokens, so the new token never
    lands in a shared block."""
    ns = shared // bs
    assert all(L >= ns * bs for L in lens_before), "rows shorter than the prefix"
    g = torch.Generator().manual_seed(seed)
    need = [(L + 1 + bs - 1) // bs - ns for L in lens_before]
    nb = ns + sum(need) + 3
    perm = torch.randperm(nb, generator=g)
    w = ns + max(need) + 1
    tables = torch.randint(0, nb, (B, w), generator=g)
    i = ns
    for b, n in enumerate(need):
        tables[b, :ns] = perm[:ns]
        tables[b, ns : ns + n] = perm[i : i + n]
        i += n
    lens = torch.tensor(lens_before, dtype=torch.long)
    slots = tables.gather(1, (lens // bs)[:, None])[:, 0] * bs + lens % bs

    def rnd(*s):
        return torch.randn(*s, generator=g).to(dtype)

    cos, sin = rope_cos_sin(lens, d, dtype)
    c = {
        "q": rnd(B, h, d),
        "k": rnd(B, hkv, d),
        "v": rnd(B, hkv, d),
        "cos": cos,
        "sin": sin,
        "k_pool": rnd(nb * bs, hkv, d),
        "v_pool": rnd(nb * bs, hkv, d),
        "tables": tables,
        "lens": lens,
        "slots": slots,
    }
    return {k: v.to(device) for k, v in c.items()}


CASES = [
    # (B, H, H_kv, D, lens before the step)
    (4, 14, 2, 64, [0, 15, 16, 37]),  # Qwen2.5-0.5B shape, group 7, len 1, edges
    (3, 12, 2, 128, [5, 300, 1000]),  # Qwen2.5-1.5B shape, group 6
    (2, 8, 8, 128, [17, 2047]),  # MHA, ends on a block edge after the token
    (5, 16, 4, 64, [1, 31, 32, 33, 700]),  # group 4
    (1, 12, 2, 128, [4095]),  # long, one row
    (3, 28, 4, 128, [0, 333, 640]),  # Qwen2.5-7B shape, group 7, head dim 128
]


def _clone(c):
    return {k: v.clone() for k, v in c.items()}


# ---------------------------------------------------------------------------
# correct
# ---------------------------------------------------------------------------
def unfused_triton(c, num_splits):
    from server.kernels import fused_rope_attention as fra
    from server.kernels import paged_attention_triton as pat

    qr = fra.unfused_rope_kv(
        c["q"], c["k"], c["v"], c["cos"], c["sin"], c["k_pool"], c["v_pool"], c["slots"]
    )
    return pat.paged_decode_attention(
        qr, c["k_pool"], c["v_pool"], c["tables"], c["lens"] + 1, BS,
        num_splits=num_splits,
    )  # fmt: skip


def fused(
    c, num_splits, grouped=False, num_warps=4, block_l=None, tc=False, bcast=False
):
    from server.kernels import fused_rope_attention as fra

    return fra.fused_rope_kv_paged_attention(
        c["q"], c["k"], c["v"], c["cos"], c["sin"], c["k_pool"], c["v_pool"],
        c["tables"], c["lens"], c["slots"], BS, num_splits=num_splits,
        grouped=grouped, num_warps=num_warps, block_l=block_l, tc=tc,
        **({"bcast": True} if bcast else {}),
    )  # fmt: skip


# a sweep variant: <family>_L<K/V tile>_w<warps>; ph the per-head kernel,
# gq the grouped kernel with fp32 dots, tc the grouped kernel on tensor cores
VARIANT_RE = re.compile(r"^(ph|gq|tc)_L(\d+)_w(\d+)$")


def parse_variant(kind: str) -> dict:
    m = VARIANT_RE.match(kind)
    assert m, f"unknown variant {kind!r} (want ph|gq|tc _L<n>_w<n>)"
    fam, block_l, warps = m.group(1), int(m.group(2)), int(m.group(3))
    assert block_l % BS == 0 and block_l & (block_l - 1) == 0, kind
    return {
        "grouped": fam != "ph",
        "tc": fam == "tc",
        "block_l": block_l,
        "num_warps": warps,
    }


# the grouped kernel with broadcast multiplies in place of dots:
# gb_L<K/V tile>_w<warps>. One launch, no cascade
GROUPB_RE = re.compile(r"^gb_L(\d+)_w(\d+)$")


def parse_groupb(kind: str) -> dict:
    m = GROUPB_RE.match(kind)
    assert m, f"unknown variant {kind!r} (want gb_L<n>_w<n>)"
    block_l, warps = int(m.group(1)), int(m.group(2))
    assert block_l % BS == 0 and block_l & (block_l - 1) == 0, kind
    assert warps in (1, 2, 4, 8, 16), kind
    return {"grouped": True, "bcast": True, "block_l": block_l, "num_warps": warps}


# a cascade variant (server/kernels/cascade_attention.py):
# <cs|cl|cb>_M<queries a tile>_L<prefix K/V tile>_p<programs along the prefix>_w<warps>;
# the prefix pass's products are fp32 dots (cs), dots on the pool's fp16
# (cl) or broadcast multiplies with no dot (cb)
CASCADE_RE = re.compile(r"^(cs|cl|cb)_M(\d+)_L(\d+)_p(\d+)_w(\d+)$")
CASCADE_MODES = {"cs": "dot", "cl": "low", "cb": "bcast"}


def parse_cascade(kind: str) -> dict:
    m = CASCADE_RE.match(kind)
    assert m, f"unknown cascade variant {kind!r} (want cs|cl|cb _M<n>_L<n>_p<n>_w<n>)"
    mq, block_l, splits, warps = (int(x) for x in m.groups()[1:])
    assert mq >= (1 if m.group(1) == "cb" else 16) and mq & (mq - 1) == 0, kind
    assert block_l >= 16 and block_l & (block_l - 1) == 0, kind
    assert splits >= 1 and warps in (1, 2, 4, 8, 16), kind
    return {
        "mode": CASCADE_MODES[m.group(1)],
        "mq": mq,
        "prefix_l": block_l,
        "prefix_splits": splits,
        "prefix_warps": warps,
    }


def shared_tokens(c) -> torch.Tensor:
    """The leading tokens every row of the case holds in the same blocks,
    as a device tensor: whole blocks on which all the table rows agree,
    capped at the shortest row."""
    t = c["tables"]
    same = (t == t[:1]).all(dim=0).long().cumprod(0).sum()
    return torch.minimum(same, c["lens"].min() // BS).reshape(1) * BS


def cascade(c, **cfg):
    from server.kernels import cascade_attention as ca

    return ca.cascade_fused_attention(
        c["q"], c["k"], c["v"], c["cos"], c["sin"], c["k_pool"], c["v_pool"],
        c["tables"], c["lens"], c["slots"], c["shared_n"], BS, **cfg,
    )  # fmt: skip


def compile_candidate(kind: str, capability: int = 75, shape=(H, HKV, D)) -> dict:
    """A cascade or gb_ variant's kernels compiled for a CUDA target without
    a GPU: {kernel name: bytes of shared memory a program needs}. A launch
    on a card refuses a kernel that needs more than the card allows (65,536
    on a T4)."""
    from server.kernels import cascade_attention as ca

    if GROUPB_RE.match(kind):
        cfg = parse_groupb(kind)
        k = ca.compile_grouped_bcast_only(
            capability, shape, BS, cfg["block_l"], cfg["num_warps"]
        )
        return {"grouped": k.metadata.shared}
    cfg = parse_cascade(kind)
    prefix = ca.compile_prefix_only(
        capability, shape, BS, cfg["mq"], cfg["prefix_l"], cfg["prefix_splits"],
        cfg["prefix_warps"], cfg["mode"],
    )  # fmt: skip
    rows = ca.compile_rows_only(capability, shape, BS, cfg["prefix_splits"])
    return {"prefix": prefix.metadata.shared, "rows": rows.metadata.shared}


def dot_operand_dtypes(ttgir: str) -> list[tuple[str, str]]:
    """(a, b) element types of every tt.dot in a kernel's ttgir, from the
    type signature after the colon: tensor<AxBxT, ...> * tensor<...> -> ..."""
    out = []
    for line in ttgir.splitlines():
        if not re.search(r"= tt\.dot ", line):
            continue
        sig = line.split(" : ", 1)[1]
        types = re.findall(r"tensor<(?:\d+x)+([a-z][a-z0-9]*)", sig)
        out.append((types[0], types[1]))
    return out


def _compiled_dots() -> list[tuple[str, str]] | None:
    from server.kernels import fused_rope_attention as fra

    asm = getattr(fra.LAST_KERNEL, "asm", None)
    return dot_operand_dtypes(asm["ttgir"]) if asm and "ttgir" in asm else None


def _tol(cfg) -> float:
    """max |out - torch reference| allowed: the fp16 output's rounding, and
    for tensor-core dots also q and p rounded to fp16"""
    return 8e-3 if cfg.get("tc") else 4e-3


def reference(c):
    from server.kernels import fused_rope_attention as fra

    cc = {k: v.cpu() for k, v in c.items()}
    out = fra.reference_fused_rope_kv_attention(
        cc["q"], cc["k"], cc["v"], cc["cos"], cc["sin"], cc["k_pool"],
        cc["v_pool"], cc["tables"], cc["lens"], cc["slots"], BS,
    )  # fmt: skip
    return out, cc


def correct(a) -> dict:
    rows = []
    ok = True
    for i, (B, h, hkv, d, lens) in enumerate(CASES):
        base = make_case(B, h, hkv, d, lens, "cuda", torch.float16, seed=i)
        ref_out, ref_c = reference(_clone(base))
        for S, grouped in ((1, False), (4, False), (1, True), (4, True)):
            u, f = _clone(base), _clone(base)
            out_u = unfused_triton(u, S)
            out_f = fused(f, S, grouped)
            torch.cuda.synchronize()
            row = {
                "kernel": "gqa" if grouped else "per_head",
                "B": B,
                "H": h,
                "H_kv": hkv,
                "D": d,
                "lens_before": lens,
                "splits": S,
                "out_bitexact_vs_unfused": bool(torch.equal(out_u, out_f)),
                "k_pool_bitexact": bool(torch.equal(u["k_pool"], f["k_pool"])),
                "v_pool_bitexact": bool(torch.equal(u["v_pool"], f["v_pool"])),
                "max_abs_vs_unfused": (out_u.float() - out_f.float())
                .abs()
                .max()
                .item(),
                "max_abs_vs_torch_ref": (out_f.float().cpu() - ref_out.float())
                .abs()
                .max()
                .item(),
                "k_pool_vs_torch_ref_bitexact": bool(
                    torch.equal(f["k_pool"].cpu(), ref_c["k_pool"])
                ),
            }
            row["pass"] = (
                (grouped or row["out_bitexact_vs_unfused"])
                and row["k_pool_bitexact"]
                and row["v_pool_bitexact"]
                and row["max_abs_vs_torch_ref"] < 4e-3
            )
            ok &= row["pass"]
            rows.append(row)
            print(json.dumps(row), flush=True)
    for kind in getattr(a, "variants", None) or []:
        cfg = parse_variant(kind)
        for i, (B, h, hkv, d, lens) in enumerate(CASES):
            base = make_case(B, h, hkv, d, lens, "cuda", torch.float16, seed=i)
            ref_out, _ = reference(_clone(base))
            for S in (1, 4):
                u, f = _clone(base), _clone(base)
                out_u = unfused_triton(u, S)
                out_f = fused(f, S, **cfg)
                dots = _compiled_dots()  # the attention kernel, not the merge
                torch.cuda.synchronize()
                err = (out_f.float().cpu() - ref_out.float()).abs().max().item()
                row = {
                    "kernel": kind, "B": B, "H": h, "H_kv": hkv, "D": d,
                    "lens_before": lens, "splits": S,
                    "out_bitexact_vs_unfused": bool(torch.equal(out_u, out_f)),
                    "k_pool_bitexact": bool(torch.equal(u["k_pool"], f["k_pool"])),
                    "v_pool_bitexact": bool(torch.equal(u["v_pool"], f["v_pool"])),
                    "max_abs_vs_torch_ref": err,
                    "tolerance": _tol(cfg),
                    "dot_operand_dtypes": dots,
                }  # fmt: skip
                # a tensor-core variant must compile both its dots (q@k and
                # p@v) on fp16 operands; a silent fp32 fallback fails here
                tc_ok = not cfg["tc"] or dots == [("f16", "f16"), ("f16", "f16")]
                row["pass"] = (
                    row["k_pool_bitexact"]
                    and row["v_pool_bitexact"]
                    and err < _tol(cfg)
                    and tc_ok
                )
                ok &= row["pass"]
                rows.append(row)
                print(json.dumps(row), flush=True)
    g = [graph_replay_check(False), graph_replay_check(True)]
    g += [
        graph_replay_check(**parse_variant(k))
        for k in (getattr(a, "variants", None) or [])
        if k.startswith("tc_")
    ]
    print(json.dumps(g), flush=True)
    ok &= all(x["pass"] for x in g)
    return {"cases": rows, "graph": g, "all_pass": ok}


def graph_replay_check(grouped: bool = False, **cfg) -> dict:
    """Capture the fused launch in a CUDA graph at one set of lengths and
    tables, then copy in longer lengths, new tables and new q/k/v and
    replay: the replay must equal an eager launch on the new inputs."""
    a = make_case(4, 12, 2, 128, [3, 40, 100, 17], "cuda", torch.float16, seed=21)
    b = make_case(4, 12, 2, 128, [4, 63, 200, 18], "cuda", torch.float16, seed=22)
    nb = max(a["k_pool"].shape[0], b["k_pool"].shape[0])
    st = _clone(a)
    for key in ("k_pool", "v_pool"):  # same-size static pools
        st[key] = torch.zeros(nb, 2, 128, device="cuda", dtype=torch.float16)
        st[key][: a[key].shape[0]] = a[key]
    w = max(a["tables"].shape[1], b["tables"].shape[1])
    st["tables"] = torch.zeros(4, w, device="cuda", dtype=torch.long)
    st["tables"][:, : a["tables"].shape[1]] = a["tables"]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fused(st, 1, grouped, **cfg)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fused(st, 1, grouped, **cfg)
    # new inputs
    for key in ("q", "k", "v", "cos", "sin", "lens", "slots"):
        st[key].copy_(b[key])
    st["tables"].zero_()
    st["tables"][:, : b["tables"].shape[1]] = b["tables"]
    st["k_pool"].zero_()
    st["v_pool"].zero_()
    st["k_pool"][: b["k_pool"].shape[0]] = b["k_pool"]
    st["v_pool"][: b["v_pool"].shape[0]] = b["v_pool"]
    want = fused(_clone(st), 1, grouped, **cfg)
    g.replay()
    torch.cuda.synchronize()
    return {
        "pass": bool(torch.equal(out, want)),
        "check": "graph replay == eager",
        "kernel": "gqa" if grouped else "per_head",
        **cfg,
    }


# ---------------------------------------------------------------------------
# micro
# ---------------------------------------------------------------------------
def _layers(B, ctx, seed, shape=(H, HKV, D), shared=0, device="cuda"):
    """LAYERS independent pools/inputs at one (B, ctx), rows with lengths
    ctx-1 before the step (so attention covers ctx tokens); with shared > 0
    the rows' first shared tokens sit in the same blocks."""
    h, hkv, d = shape
    out = []
    for li in range(LAYERS):
        c = make_case(
            B, h, hkv, d, [ctx - 1] * B, device, torch.float16, seed + li,
            shared=shared,
        )  # fmt: skip
        c["lens1"] = c["lens"] + 1
        c["shared_n"] = shared_tokens(c)
        out.append(c)
    return out


def _variant(kind, S):
    from server.kernels import paged_attention_triton as pat

    def run(layers):
        for c in layers:
            if kind == "fused":
                fused(c, S)
            elif kind.startswith("fused_w"):  # the per-head kernel, other warps
                fused(c, S, num_warps=int(kind[len("fused_w") :]))
            elif kind == "fused_gqa":
                fused(c, S, grouped=True)
            elif VARIANT_RE.match(kind):
                fused(c, S, **parse_variant(kind))
            elif CASCADE_RE.match(kind):
                cascade(c, **parse_cascade(kind))
            elif GROUPB_RE.match(kind):
                fused(c, 1, **parse_groupb(kind))
            elif kind == "unfused":
                unfused_triton(c, S)  # includes the lens + 1 the cache does
            else:  # attention alone, lengths precomputed
                pat.paged_decode_attention(
                    c["q"], c["k_pool"], c["v_pool"], c["tables"], c["lens1"], BS,
                    num_splits=S,
                )  # fmt: skip

    return run


def candidate_check(c, kind, ref_out=None) -> dict:
    """One layer through a cascade or gb_ variant and through the per-head
    kernel, on copies: the largest difference in the output (and from the
    torch reference's, when given), and whether both wrote the same K/V.
    What the timing below is a timing of."""
    f, g = _clone(c), _clone(c)
    out_f = fused(f, 1)
    if CASCADE_RE.match(kind):
        out_c = cascade(g, **parse_cascade(kind))
    else:
        out_c = fused(g, 1, **parse_groupb(kind))
    if out_c.is_cuda:
        torch.cuda.synchronize()
    vs_ref = {}
    if ref_out is not None:
        vs_ref = {
            "max_abs_vs_torch_ref": (out_c.float().cpu() - ref_out.float())
            .abs()
            .max()
            .item(),
            "per_head_max_abs_vs_torch_ref": (out_f.float().cpu() - ref_out.float())
            .abs()
            .max()
            .item(),
        }
    return {
        **vs_ref,
        "shared": int(c["shared_n"][0]),
        "max_abs_vs_per_head": (out_f.float() - out_c.float()).abs().max().item(),
        "pools_bitexact": bool(
            torch.equal(f["k_pool"], g["k_pool"])
            and torch.equal(f["v_pool"], g["v_pool"])
        ),
    }


def _capture(fn, layers):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn(layers)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn(layers)
    return g


def _spread(v):
    return {"mean": statistics.fmean(v), "min": min(v), "max": max(v), "runs": v}


def micro_kinds(warps, variants=()) -> tuple[str, ...]:
    """The variants timed per split: the default per-head kernel runs at 4
    warps; each other warp count asked for adds a fused_w<n> variant, and
    each sweep variant (ph|gq|tc _L<n>_w<n>) is timed after them."""
    extra = tuple(f"fused_w{w}" for w in sorted(set(warps)) if w != 4)
    for v in variants:
        parse = (
            parse_cascade
            if CASCADE_RE.match(v)
            else parse_groupb
            if GROUPB_RE.match(v)
            else parse_variant
        )
        parse(v)
    sweep = tuple(dict.fromkeys(variants))
    return ("unfused", "fused", *extra, *sweep, "fused_gqa", "attn_only")


def micro_cells(a) -> list[tuple[int, int, int]]:
    """(shared, ctx, B) for every cell; a shared prefix needs rows at least
    that long (ctx - 1 tokens before the step), so shorter cells are left out."""
    return [
        (sh, ctx, B)
        for sh in a.shared
        for ctx in a.ctx
        for B in a.batches
        if (sh // BS) * BS <= ctx - 1
    ]


def unique_kv_bytes(B, ctx, shared, hkv, d) -> int:
    """K and V bytes a step must read at least once over LAYERS layers (fp16):
    the shared blocks once, every row's own tokens once."""
    s = (shared // BS) * BS
    return LAYERS * (s + B * (ctx - s)) * hkv * d * 2 * 2


def parse_shape(s: str) -> tuple[int, int, int]:
    """ "H,H_KV,D" -> (H, H_KV, D); "7b" and "1.5b" are the Qwen2.5 shapes."""
    named = {"1.5b": (12, 2, 128), "7b": (28, 4, 128)}
    if s.lower() in named:
        return named[s.lower()]
    h, hkv, d = (int(x) for x in s.split(","))
    assert h % hkv == 0, "query heads must be a multiple of KV heads"
    return h, hkv, d


def micro(a, on_row=None) -> dict:
    """on_row, when given, is called with the rows so far after each cell,
    so a run that dies in a later cell leaves the earlier ones on disk."""
    from server.kernels import paged_attention_triton as pat

    shape = parse_shape(a.shape)
    h, hkv, d = shape
    rows = []
    for shared, ctx, B in micro_cells(a):
        layers = _layers(B, ctx, seed=1000 + ctx + B, shape=shape, shared=shared)
        auto = pat._auto_splits(B, h, ctx, 256)
        splits = sorted(set(a.splits) | {1})
        names, graphs = [], []
        errors, checks, ref_out = {}, {}, None
        for S in splits:
            for kind in micro_kinds(a.warps, getattr(a, "variants", None) or ()):
                if not (CASCADE_RE.match(kind) or GROUPB_RE.match(kind)):
                    names.append(f"{kind}_s{S}")
                    graphs.append(_capture(_variant(kind, S), layers))
                    continue
                if S != 1:
                    continue  # timed at split 1 (the cascade pair splits its prefix)
                # a variant a card cannot compile is recorded, not fatal
                try:
                    if ref_out is None:
                        ref_out, _ = reference(_clone(layers[0]))
                    checks[f"{kind}_s1"] = candidate_check(layers[0], kind, ref_out)
                    g = _capture(_variant(kind, 1), layers)
                except Exception as ex:  # noqa: BLE001
                    errors[f"{kind}_s1"] = f"{type(ex).__name__}: {ex}"[:400]
                    print(f"{kind}: {errors[f'{kind}_s1']}", flush=True)
                    continue
                names.append(f"{kind}_s1")
                graphs.append(g)
        times = {n: [] for n in names}
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        for r in range(a.repeats):
            order = list(range(len(names)))
            order = order[r % len(order) :] + order[: r % len(order)]
            for j in order:
                graphs[j].replay()
                torch.cuda.synchronize()
                ev0.record()
                for _ in range(a.replays):
                    graphs[j].replay()
                ev1.record()
                ev1.synchronize()
                times[names[j]].append(ev0.elapsed_time(ev1) / a.replays)
        kv_bytes = LAYERS * B * ctx * hkv * d * 2 * 2
        row = {
            "ctx": ctx,
            "B": B,
            "shared": (shared // BS) * BS,
            "shape": list(shape),
            "unique_kv_bytes": unique_kv_bytes(B, ctx, shared, hkv, d),
            "auto_splits": auto,
            "ms_per_step": {},
        }
        if errors or checks:
            row["candidate_errors"], row["candidate_check"] = errors, checks
        for n in names:
            row["ms_per_step"][n] = _spread(times[n])
        for S in splits:
            t = row["ms_per_step"][f"attn_only_s{S}"]["mean"]
            row.setdefault("attn_only_gb_s", {})[f"s{S}"] = kv_bytes / t / 1e6
            u = row["ms_per_step"][f"unfused_s{S}"]
            f = row["ms_per_step"][f"fused_s{S}"]
            row.setdefault("fused_saves_ms", {})[f"s{S}"] = u["mean"] - f["mean"]
            row.setdefault("ranges_overlap", {})[f"s{S}"] = (
                f["min"] <= u["max"] and u["min"] <= f["max"]
            )
        best = min(names, key=lambda n: row["ms_per_step"][n]["mean"])
        row["best"] = best
        rows.append(row)
        if on_row is not None:
            on_row(rows)
        print(
            f"shared={shared} ctx={ctx} B={B} auto S={auto}: "
            + "; ".join(
                f"{n} {row['ms_per_step'][n]['mean']:.3f}"
                for n in names
                if n.endswith(("_s1", f"_s{auto}"))
            )
            + f"; best {best}",
            flush=True,
        )
        del graphs, layers
        torch.cuda.empty_cache()
    return {"rows": rows}


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------
def _serve_once(runner, eng_cls, prompts, max_tokens, runs):
    from server.request import Request, SamplingParams

    eng = eng_cls(runner, max_batch=len(prompts), num_blocks=4096)
    eng.start()
    outs, tps = None, []
    try:
        for r in range(runs + 1):  # first run warms
            done = threading.Semaphore(0)
            eng.on_finish = lambda req: done.release()
            reqs = [
                Request(
                    i,
                    "",
                    SamplingParams(
                        max_tokens=max_tokens, temperature=0.0, ignore_eos=True
                    ),
                    prompt_ids=list(p),
                )
                for i, p in enumerate(prompts)
            ]
            runner.sync()
            t0 = time.perf_counter()
            for q in reqs:
                eng.submit(q)
            for _ in reqs:
                if not done.acquire(timeout=600):
                    raise RuntimeError("engine stalled")
            wall = time.perf_counter() - t0
            toks = [list(q.output_tokens) for q in reqs]
            if r == 0:
                outs = toks
            else:
                tps.append(sum(map(len, toks)) / wall)
                if toks != outs:
                    print("warning: tokens differ between runs", flush=True)
    finally:
        eng.stop()
    return outs, tps


def serve(a) -> dict:
    from bench.graph_compile_check import _first_divergence, _prompts
    from server.engine import CompiledGraphPagedEngine, GraphPagedEngine
    from server.kernels import fused_rope_attention as fra
    from server.model import ModelRunner

    runner = ModelRunner(a.model, device="cuda", dtype=torch.float16)
    prompts = _prompts(runner.tokenizer, a.batch)
    res = {}
    for name, cls in (
        ("paged_fused_graph", GraphPagedEngine),
        ("paged_fused_graph_compiled", CompiledGraphPagedEngine),
    ):
        per = {}
        # the engines turn the launch on themselves when the variable is
        # unset; here each arm says what it runs
        fra.FUSED_UNSET = False
        for flag in ("off", "on", "gqa"):
            fra.FUSED_ATTN = flag != "off"
            fra.FUSED_GROUPED = flag == "gqa"
            calls0 = fra.FUSED_CALLS
            t0 = time.perf_counter()
            toks, tps = _serve_once(runner, cls, prompts, a.max_tokens, a.runs)
            per[flag] = {
                "tokens": toks,
                "tok_s": _spread(tps),
                "wall_s": time.perf_counter() - t0,
                "fused_launches_eager": fra.FUSED_CALLS - calls0,
            }
        off, on, gq = (per[k]["tokens"] for k in ("off", "on", "gqa"))
        res[name] = {
            "rows": len(off),
            "rows_token_exact": sum(x == y for x, y in zip(off, on)),
            "first_divergence": _first_divergence(off, on),
            "tok_s_off": per["off"]["tok_s"],
            "tok_s_on": per["on"]["tok_s"],
            "gqa_rows_token_exact": sum(x == y for x, y in zip(off, gq)),
            "gqa_first_divergence": _first_divergence(off, gq),
            "tok_s_gqa": per["gqa"]["tok_s"],
            "build_and_run_s": {k: per[k]["wall_s"] for k in per},
            "fused_launches_eager_on": per["on"]["fused_launches_eager"],
        }
        print(name, json.dumps({k: v for k, v in res[name].items()}), flush=True)
        res[name]["tokens_off"] = off
    fra.FUSED_ATTN = fra.FUSED_GROUPED = False
    return {"engines": res, "batch": a.batch, "max_tokens": a.max_tokens}


# ---------------------------------------------------------------------------
# gate
# ---------------------------------------------------------------------------
GATE_ENGINES = ("paged_fused", "paged_fused_graph", "paged_fused_graph_compiled")
GATE_BATCHES = (1, 8, 32)


def gate_lengths(n: int, max_tokens: int) -> list[int]:
    """Tokens per request: max_tokens down in steps of an eighth, by request
    index mod 4, so rows of one batch leave at four different steps."""
    step = max(1, max_tokens // 8)
    return [max_tokens - step * (i % 4) for i in range(n)]


def gate_once(runner, eng_cls, prompts, max_batch: int, max_tokens: int) -> dict:
    """One engine build and one pass over the requests, all queued before
    the worker starts: the tokens, the flag the model served with and how
    often a forward of the model ran the launch.

    The count starts before the engine is built. A graphed engine records
    its decode step into CUDA graphs in its constructor, and a replay runs
    the recorded launch without passing the counter, so a count taken from
    after the build reads zero there (the first run of this gate on a T4
    did). warm_fused_kernels' own launches are compiles and are counted
    apart."""
    from server.kernels import fused_rope_attention as fra
    from server.request import Request, SamplingParams

    per = (max(map(len, prompts)) + max_tokens) // 16 + 2
    kernel, warm, fallback = fra.FUSED_CALLS, fra.WARM_CALLS, fra.FALLBACK_CALLS
    eng = eng_cls(runner, max_batch=max_batch, num_blocks=per * max_batch + 32)
    flag = fra.served_flag(runner.model)
    built = fra.FUSED_CALLS - kernel - (fra.WARM_CALLS - warm)
    done = threading.Semaphore(0)
    eng.on_finish = lambda req: done.release()
    reqs = [
        Request(
            i,
            "",
            SamplingParams(max_tokens=n, temperature=0.0, ignore_eos=True),
            prompt_ids=list(p),
        )
        for i, (p, n) in enumerate(zip(prompts, gate_lengths(len(prompts), max_tokens)))
    ]
    for q in reqs:
        eng.submit(q)
    eng.start()
    try:
        for _ in reqs:
            if not done.acquire(timeout=600):
                raise RuntimeError("engine stalled")
    finally:
        eng.stop()
    warmed = fra.WARM_CALLS - warm
    return {
        "tokens": [list(q.output_tokens) for q in reqs],
        "flag": flag,
        "kernel_launches": fra.FUSED_CALLS - kernel - warmed,
        "kernel_launches_build": built,
        "warm_launches": warmed,
        "fallback_launches": fra.FALLBACK_CALLS - fallback,
    }


def gate_cell(runner, eng_cls, prompts, max_batch: int, max_tokens: int) -> dict:
    """The engine with the launch off, then as it starts with the variable
    unset. The module's own flags are put back afterwards."""
    from bench.graph_compile_check import _first_divergence
    from server.kernels import fused_rope_attention as fra

    saved = (fra.FUSED_ATTN, fra.FUSED_UNSET, fra.FUSED_GROUPED, fra.FUSED_TC)
    try:
        fra.FUSED_ATTN = fra.FUSED_GROUPED = fra.FUSED_TC = False
        fra.FUSED_UNSET = False
        off = gate_once(runner, eng_cls, prompts, max_batch, max_tokens)
        fra.FUSED_UNSET = True
        on = gate_once(runner, eng_cls, prompts, max_batch, max_tokens)
    finally:
        fra.FUSED_ATTN, fra.FUSED_UNSET, fra.FUSED_GROUPED, fra.FUSED_TC = saved
    lengths = gate_lengths(len(prompts), max_tokens)
    exact = sum(x == y for x, y in zip(off["tokens"], on["tokens"]))
    on_gpu = getattr(runner.device, "type", str(runner.device)) == "cuda"
    launched = on["kernel_launches"] if on_gpu else on["fallback_launches"]
    cell = {
        "max_batch": max_batch,
        "requests": len(prompts),
        "tokens_per_request": lengths,
        "rows_token_exact": exact,
        "first_divergence": _first_divergence(off["tokens"], on["tokens"]),
        "rows_full_length": sum(len(t) == n for t, n in zip(on["tokens"], lengths)),
        "flag_off": off["flag"],
        "flag_default": on["flag"],
        "kernel_launches_default": on["kernel_launches"],
        "kernel_launches_build_default": on["kernel_launches_build"],
        "warm_launches_default": on["warm_launches"],
        "fallback_launches_default": on["fallback_launches"],
        "launches_off": off["kernel_launches"]
        + off["warm_launches"]
        + off["fallback_launches"],
    }
    cell["pass"] = (
        exact == len(prompts)
        and cell["rows_full_length"] == len(prompts)
        and cell["flag_off"] == "0"
        and cell["flag_default"] == "1"
        and launched > 0
        and cell["launches_off"] == 0
    )
    return cell


def gate(a) -> dict:
    from bench.graph_compile_check import _prompts
    from server.engine import ENGINES
    from server.kernels import fused_rope_attention as fra
    from server.model import ModelRunner

    runner = ModelRunner(a.model, device="cuda", dtype=torch.float16)
    cells = []
    for name in GATE_ENGINES:
        for B in GATE_BATCHES:
            prompts = _prompts(runner.tokenizer, 2 * B)
            cell = {"engine": name} | gate_cell(
                runner, ENGINES[name], prompts, B, a.max_tokens
            )
            print(json.dumps(cell), flush=True)
            cells.append(cell)
    return {
        "variable_unset": fra.FUSED_UNSET,
        "engine_default": fra.engine_default(runner),
        "cells": cells,
        "all_pass": fra.FUSED_UNSET and all(c["pass"] for c in cells),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("mode", choices=["correct", "micro", "serve", "gate"])
    p.add_argument("--ctx", type=int, nargs="+", default=[128])
    p.add_argument("--batches", type=int, nargs="+", default=[8, 32])
    p.add_argument("--splits", type=int, nargs="+", default=[1])
    p.add_argument(
        "--shape",
        default="1.5b",
        help='micro: attention shape "H,H_KV,D", or 7b / 1.5b (Qwen2.5)',
    )
    p.add_argument(
        "--shared",
        type=int,
        nargs="+",
        default=[0],
        help="micro: leading tokens every row shares (same blocks), per cell",
    )
    p.add_argument(
        "--warps",
        type=int,
        nargs="+",
        default=[4],
        help="micro: num_warps of the per-head fused kernel (4 is the default one)",
    )
    p.add_argument(
        "--variants",
        nargs="+",
        default=[],
        help="correct and micro: sweep variants ph|gq|tc _L<tile>_w<warps>, "
        "e.g. tc_L64_w4 (the grouped kernel on tensor cores, 64-token tiles); "
        "micro also takes cascade variants cs|cl|cb _M<q>_L<tile>_p<splits>_w<warps> "
        "and gb_L<tile>_w<warps> (the grouped kernel without dots)",
    )
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--replays", type=int, default=20)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA only")
    from bench.provenance import git_state

    env = {}  # read at the first write, after the mode has started
    out = a.out or (
        f"results/fused_attn_{a.mode}{'_' + a.label if a.label else ''}.json"
    )
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    def write(body: dict) -> None:
        if not env:
            env.update(
                date=datetime.datetime.now().astimezone().isoformat(timespec="minutes"),
                gpu=torch.cuda.get_device_name(0),
                torch=torch.__version__,
                **git_state(),
            )
        with open(out, "w") as f:
            json.dump({"env": env, "args": vars(a), **body}, f, indent=2)

    if a.mode == "micro":
        # each finished cell goes to disk; the last write drops the mark
        body = micro(a, on_row=lambda rows: write({"partial": True, "rows": rows}))
    else:
        body = {"correct": correct, "serve": serve, "gate": gate}[a.mode](a)
    write(body)
    print("wrote", out)
    ok = body.get("all_pass", True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
