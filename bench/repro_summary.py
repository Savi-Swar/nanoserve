"""Summarise one scripts/repro_t4.py session from its output directory.

    python -m bench.repro_summary <OUT> [--out <OUT>/summary.json]
        [--fill report.md [--block repro-tables]]

Reads the bench.compare files the script wrote:

- headline_{vllm,nanoserve}_first.json: vLLM and nanoserve with its prefix
  cache on shared-prefix, c 8 and 32. Per order and concurrency: the ratio
  of mean tokens/s, whether the min-max ranges are apart, TTFT and TPOT p50
  per side and whether those are apart, each side's agreement with itself,
  and the GPU as sampled during the runs.
- headline_fused_{vllm,nanoserve}_first.json: the same with fused attention,
  when the optional headline_fused part ran.
- short_fused_{vllm,nanoserve}_first.json: the same on short prompts, when
  the optional short_fused part ran (scripts/one_gpu_7b.py runs it).
- headline_tc_* and short_tc_*: the same two with the tensor-core grouped
  kernel (NANOSERVE_FUSED_ATTN=3), when those parts ran.
- headline_pf_* and short_pf_*: vLLM, nanoserve_prefix and the same with
  NANOSERVE_PREFILL_FIRST=1 in one session, in two orders, when those parts
  ran. Per concurrency: each side per order and pooled over both orders, the
  rule on against off and each against vLLM, the rule as each server
  reported it, and each nanoserve side's waves as clusters of first tokens.
- ablate_<config>_{a,b}.json: nanoserve alone, one configuration per file,
  every configuration once in block a and once, in reverse order, in block b.
  Per configuration and concurrency: the runs of both blocks pooled, each
  block's mean, and against `full`: the ratio of pooled means, whether the
  pooled ranges are apart, and whether both blocks moved the same way.

and setup.result.json and cuda.result.json when present. A file that is
missing or has no runs for a cell is listed under `missing`.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics

ORDERS = ("vllm_first", "nanoserve_first")
BLOCKS = ("a", "b")
ABLATE_REF = "full"
NANOSERVE_PREFIX = "nanoserve/paged_fused_graph_compiled+prefix"
# per-run medians bench.compare records, summarised like tokens/s
LATENCY = ("ttft_p50_ms", "tpot_p50_ms")


def _load(path: str) -> dict | None:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def runs_of(d: dict | None, server: str, c: int) -> list[dict]:
    """The runs of `server`'s cell at concurrency c; none if absent."""
    for cell in (d or {}).get("cells", []):
        if cell["server"] == server and cell["concurrency"] == c:
            return cell.get("runs", [])
    return []


def nanoserve_runs(d: dict | None, c: int) -> list[dict]:
    """The one nanoserve cell at concurrency c (an ablation file has one
    nanoserve server, whatever its engine and prefix setting)."""
    if not d:
        return []
    cells = [
        x
        for x in d.get("cells", [])
        if x["concurrency"] == c and x["server"].startswith("nanoserve/")
    ]
    return cells[0].get("runs", []) if len(cells) == 1 else []


def tps(runs: list[dict]) -> list[float]:
    return [r["tokens_per_s"] for r in runs]


def stats(values: list[float]) -> dict:
    mean = statistics.fmean(values)
    return {
        "runs": len(values),
        "mean": mean,
        "min": min(values),
        "max": max(values),
        "spread_pct": 100 * (max(values) - min(values)) / mean,
    }


def apart(a: dict, b: dict) -> bool:
    """Min-max ranges that do not overlap, bench.compare's noise rule."""
    return a["min"] > b["max"] or b["min"] > a["max"]


def gpu_during(runs: list[dict]) -> dict | None:
    """The GPU over these runs, from each run's in-run samples."""
    ds = [r["gpu_during"] for r in runs if r.get("gpu_during")]
    if not ds:
        return None
    seen = sorted({n for d in ds for n in d["throttle_seen"]})
    return {
        "runs_sampled": len(ds),
        "sm_mhz_min": min(d["sm_mhz_min"] for d in ds),
        "sm_mhz_max": max(d["sm_mhz_max"] for d in ds),
        # the mean of the runs' means; each run's first sample is taken as
        # the run starts, before the load does
        "sm_mhz_mean": statistics.fmean(d["sm_mhz_mean"] for d in ds),
        # the same with each run's lowest sample left out (in 83 of the
        # first session's 84 runs that is the idle first sample)
        "sm_mhz_mean_loaded": statistics.fmean(
            (d["sm_mhz_mean"] * d["n"] - d["sm_mhz_min"]) / (d["n"] - 1)
            for d in ds
            if d["n"] > 1
        ),
        "power_w_mean": statistics.fmean(d["power_w_mean"] for d in ds),
        "temp_c_max": max(d["temp_c_max"] for d in ds),
        "throttle_seen": seen,
        "runs_slowed": sum(1 for d in ds if d.get("throttle_share")),
    }


def texts(runs: list[dict]) -> dict[int, set]:
    """prompt_id -> the set of output hashes over these runs."""
    m: dict[int, set] = {}
    for r in runs:
        for x in r.get("samples", []):
            m.setdefault(x["prompt_id"], set()).add(x.get("text_sha"))
    return m


def same_text(a: list[dict], b: list[dict]) -> dict:
    """Prompts whose output was one and the same text in every run of a and
    every run of b (greedy fp16 output varies with batch composition)."""
    ta, tb = texts(a), texts(b)
    both = set(ta) & set(tb)
    return {
        "prompts": len(both),
        "same": sum(1 for k in both if len(ta[k] | tb[k]) == 1),
        # a weaker test: some text of a's is also one of b's
        "overlap": sum(1 for k in both if ta[k] & tb[k]),
    }


def headline(out_dir: str, missing: list, stem: str = "headline") -> dict:
    res: dict = {}
    for o in ORDERS:
        d = _load(os.path.join(out_dir, f"{stem}_{o}.json"))
        for c in (8, 32):
            ns = runs_of(d, NANOSERVE_PREFIX, c)
            vl = runs_of(d, "vllm/cuda", c)
            if not ns or not vl:
                missing.append(f"{stem}_{o} c{c}")
                continue
            a, b = stats(tps(ns)), stats(tps(vl))
            side = {}
            for name, runs, st in (("nanoserve_prefix", ns, a), ("vllm", vl, b)):
                side[name] = (
                    st
                    | {
                        "gpu": gpu_during(runs),
                        # agreement with itself: the most the pair can reach
                        "self_text": same_text(runs, runs),
                    }
                    | {k: stats([r[k] for r in runs]) for k in LATENCY}
                )
            res.setdefault(str(c), {})[o] = side | {
                "ratio": a["mean"] / b["mean"],
                "apart": apart(a, b),
                "same_text": same_text(ns, vl),
                "latency_apart": {
                    k: apart(side["nanoserve_prefix"][k], side["vllm"][k])
                    for k in LATENCY
                },
            }
    return res


PF = NANOSERVE_PREFIX + "+prefill_first"
# (key in the summary, server in the run files)
PF_SIDES = (("vllm", "vllm/cuda"), ("off", NANOSERVE_PREFIX), ("on", PF))
PF_PAIRS = (("on", "off"), ("on", "vllm"), ("off", "vllm"))
# the packed-prefill session (docs/l4_packed.md): rule on, against rule on
# with NANOSERVE_PACKED_PREFILL and NANOSERVE_SKIP_IDLE_STEP
PS = PF + "+packed+skip_idle"
PS_SIDES = (("vllm", "vllm/cuda"), ("pf", PF), ("ps", PS))
PS_PAIRS = (("ps", "pf"), ("ps", "vllm"), ("pf", "vllm"))
PS_INFO = ("prefill_first", "packed_prefill", "skip_idle_step")
# the engine's defaults (prefill-first and the skip) against the same with
# packing and attention per prompt (docs/l4_pack_attn.md)
DEFAULT = PF + "+skip_idle"
PP = PF + "+packed_per_prompt+skip_idle"
PP_SIDES = (("vllm", "vllm/cuda"), ("d", DEFAULT), ("pp", PP))
PP_PAIRS = (("pp", "d"), ("pp", "vllm"), ("d", "vllm"))
PP_INFO = PS_INFO + ("packed_attn",)
# first tokens closer than this belong to one admission
CLUSTER_GAP_S = 0.008


def clusters(ts: list[float], gap: float = CLUSTER_GAP_S) -> list[list[float]]:
    """First-token times grouped where consecutive ones are under gap apart."""
    ts = sorted(ts)
    out = [[ts[0]]] if ts else []
    for x in ts[1:]:
        if x - out[-1][-1] < gap:
            out[-1].append(x)
        else:
            out.append([x])
    return out


def waves(runs: list[dict], c: int) -> list[dict]:
    """Each run's requests in send order, c per wave: the clusters of each
    wave's first tokens and, when there are two or more, the time from the
    first cluster's start to the second's."""
    out = []
    for r in runs:
        s = sorted(r.get("samples", []), key=lambda x: x["t_send"])
        for w in range(len(s) // c):
            cl = clusters([x["t_first"] for x in s[w * c : (w + 1) * c]])
            out.append(
                {
                    "sizes": [len(k) for k in cl],
                    "gap_ms": 1e3 * (cl[1][0] - cl[0][0]) if len(cl) > 1 else None,
                }
            )
    return out


def _side(runs: list[dict], c: int) -> dict:
    ws = waves(runs, c)
    gaps = [w["gap_ms"] for w in ws if w["gap_ms"] is not None]
    return (
        stats(tps(runs))
        | {k: stats([r[k] for r in runs]) for k in LATENCY}
        | {
            "gpu": gpu_during(runs),
            "waves": len(ws),
            "waves_by_clusters": {
                str(n): sum(1 for w in ws if len(w["sizes"]) == n)
                for n in sorted({len(w["sizes"]) for w in ws})
            },
            "first_cluster_sizes": sorted({w["sizes"][0] for w in ws}),
            "gap_ms_median": statistics.median(gaps) if gaps else None,
        }
    )


def _against(a: dict, b: dict) -> dict:
    """a against b: tokens/s ratio, latency differences, ranges apart."""
    return {
        "ratio": a["mean"] / b["mean"],
        "apart": apart(a, b),
        **{f"{k}_diff": a[k]["mean"] - b[k]["mean"] for k in LATENCY},
        "latency_apart": {k: apart(a[k], b[k]) for k in LATENCY},
    }


def prefill_first(
    out_dir: str,
    missing: list,
    stem: str,
    sides=PF_SIDES,
    pairs=PF_PAIRS,
    info_keys: tuple | None = None,
) -> dict:
    """A three-server session: per concurrency, per order and pooled. The
    rule-on session by default; with sides/pairs/info_keys, any three
    servers, each pair compared as f"{a}_vs_{b}", and the flags each
    server reported (info_keys; the rule alone by default)."""
    res: dict = {}
    for c in (8, 32):
        pooled: dict = {k: [] for k, _ in sides}
        cell: dict = {}
        for o in ORDERS:
            d = _load(os.path.join(out_dir, f"{stem}_{o}.json"))
            got = {k: runs_of(d, srv, c) for k, srv in sides}
            if not all(got.values()):
                missing.append(f"{stem}_{o} c{c}")
                continue
            infos = {
                cl["server"]: cl.get("server_info") or {}
                for cl in d["cells"]
                if cl["concurrency"] == c
            }
            per = {k: _side(v, c) for k, v in got.items()}
            if info_keys is None:
                flags = {
                    "prefill_first": {
                        k: infos.get(srv, {}).get("prefill_first") for k, srv in sides
                    }
                }
            else:
                flags = {
                    "flags": {
                        k: {f: infos.get(srv, {}).get(f) for f in info_keys}
                        for k, srv in sides
                    }
                }
            cell[o] = (
                per
                | flags
                | {f"{a}_vs_{b}": _against(per[a], per[b]) for a, b in pairs}
            )
            for k in pooled:
                pooled[k] += got[k]
        if len(cell) == len(ORDERS):
            per = {k: _side(v, c) for k, v in pooled.items()}
            cell["pooled"] = per | {
                f"{a}_vs_{b}": _against(per[a], per[b]) for a, b in pairs
            }
        if cell:
            res[str(c)] = cell
    return res


def ablate(out_dir: str, missing: list) -> dict:
    names = sorted(
        {
            os.path.basename(p)[len("ablate_") : -len("_a.json")]
            for p in glob.glob(os.path.join(out_dir, "ablate_*_[ab].json"))
        }
    )
    res: dict = {}
    for n in names:
        for c in (8, 32):
            per_block = {}
            for blk in BLOCKS:
                runs = nanoserve_runs(
                    _load(os.path.join(out_dir, f"ablate_{n}_{blk}.json")), c
                )
                if runs:
                    per_block[blk] = runs
                else:
                    missing.append(f"ablate_{n}_{blk} c{c}")
            if not per_block:
                continue
            pooled = [r for blk in per_block.values() for r in blk]
            res.setdefault(n, {})[str(c)] = stats(tps(pooled)) | {
                "_runs": pooled,
                # agreement with itself: the most any comparison with it can reach
                "self_text": same_text(pooled, pooled),
                "block_mean": {
                    b: statistics.fmean(tps(r)) for b, r in per_block.items()
                },
                "gpu": gpu_during(pooled),
            }
    ref = res.get(ABLATE_REF, {})
    for n, by_c in res.items():
        if n == ABLATE_REF:
            continue
        for c, x in by_c.items():
            if c not in ref:
                continue
            r = ref[c]
            signs = {
                (x["block_mean"][b] > r["block_mean"][b])
                for b in BLOCKS
                if b in x["block_mean"] and b in r["block_mean"]
            }
            x["vs_full"] = {
                "same_text": same_text(x["_runs"], r["_runs"]),
                "ratio": x["mean"] / r["mean"],
                "apart": apart(x, r),
                # every block moved the same way against full
                "same_sign_in_every_block": len(signs) == 1
                and len(x["block_mean"]) == len(r["block_mean"]) == len(BLOCKS),
            }
    for by_c in res.values():
        for x in by_c.values():
            del x["_runs"]
    return res


IDLE_MHZ = 585.0  # a T4's SM clock at idle


def gpu_census(out_dir: str) -> dict:
    """Over every sampled run in the directory: how many had the idle clock
    as their minimum, and how many had exactly one sample without a throttle
    reason other than idle (the watch's first sample is taken as the run
    starts)."""
    runs = []
    for p in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        if p.endswith((".result.json", "summary.json")):
            continue
        for cell in (_load(p) or {}).get("cells", []):
            runs += [r["gpu_during"] for r in cell["runs"] if r.get("gpu_during")]
    unslowed = [
        round(g["n"] * (1 - g["throttle_share"]))
        for g in runs
        if g["throttle_share"] is not None
    ]
    return {
        "runs": len(runs),
        "min_at_idle_clock": sum(1 for g in runs if g["sm_mhz_min"] == IDLE_MHZ),
        "one_sample_not_slowed": sum(1 for u in unslowed if u == 1),
        "slowed_by": sorted({n for g in runs for n in g["throttle_seen"]}),
    }


def build(out_dir: str) -> dict:
    missing: list = []
    # the optional headline_tc and short_tc parts (the tensor-core kernel),
    # only when they ran, so earlier runs' summaries stay as committed
    tc = {
        stem: headline(out_dir, [], stem)
        for stem in ("headline_tc", "short_tc")
        if glob.glob(os.path.join(out_dir, f"{stem}_*_first.json"))
    }
    # the optional headline_pf and short_pf parts (the prefill-first rule)
    pf = {
        stem: prefill_first(out_dir, missing, stem)
        for stem in ("headline_pf", "short_pf")
        if glob.glob(os.path.join(out_dir, f"{stem}_*_first.json"))
    }
    # the optional headline_ps and short_ps parts (packed prefill)
    ps = {
        stem: prefill_first(out_dir, missing, stem, PS_SIDES, PS_PAIRS, PS_INFO)
        for stem in ("headline_ps", "short_ps")
        if glob.glob(os.path.join(out_dir, f"{stem}_*_first.json"))
    }
    # the optional headline_pp and short_pp parts (attention per prompt)
    pp = {
        stem: prefill_first(out_dir, missing, stem, PP_SIDES, PP_PAIRS, PP_INFO)
        for stem in ("headline_pp", "short_pp")
        if glob.glob(os.path.join(out_dir, f"{stem}_*_first.json"))
    }
    return {
        "setup": _load(os.path.join(out_dir, "setup.result.json")),
        "cuda": _load(os.path.join(out_dir, "cuda.result.json")),
        "headline": headline(out_dir, missing),
        # the optional headline_fused part: the headline with fused attention
        "headline_fused": headline(out_dir, [], "headline_fused"),
        # the optional short_fused part: short prompts, same configuration
        "short_fused": headline(out_dir, [], "short_fused"),
        **tc,
        **pf,
        **ps,
        **pp,
        "ablate": ablate(out_dir, missing),
        "gpu_census": gpu_census(out_dir),
        "missing": missing,
    }


CHANGES = {
    "full": "compiled engine, prefix cache, captured prefill (the headline nanoserve)",
    "no_gprefill": "captured prefill off",
    "no_prefix": "prefix cache off",
    "no_compile": "torch.compile off (paged_fused_graph)",
    "fused_attn": "plus the fused rotary/KV-write/attention launch",
}
BLOCK = "repro-tables"
HEADLINES = (
    ("headline", ""),
    ("headline_fused", ", fused attention"),
    ("short_fused", ", short prompts, fused attention"),
    ("headline_tc", ", tensor-core attention"),
    ("short_tc", ", short prompts, tensor-core attention"),
)


def markers(block: str = BLOCK) -> tuple[str, str]:
    return f"<!-- {block}:start -->", f"<!-- {block}:end -->"


START, END = markers()


def _cell(x: dict) -> str:
    return f"{x['mean']:,.1f} ({x['min']:,.1f}-{x['max']:,.1f})"


def _table(head: list[str], rows: list[str]) -> list[str]:
    """A markdown table, or nothing when it has no rows."""
    if not rows:
        return []
    return [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *rows,
        "",
    ]


def _headlines(s: dict, c: str):
    """(name, entry) for every headline cell at concurrency c."""
    for stem, label in HEADLINES:
        for o in ORDERS:
            x = s.get(stem, {}).get(c, {}).get(o)
            if x:
                yield f"{o.replace('_', ' ')}{label}", x


def render_md(s: dict) -> str:
    """The report's tables, from the summary alone; a table with no rows in
    this summary is left out."""
    rows = [
        f"| {c} | {name} | {_cell(x['nanoserve_prefix'])} | {_cell(x['vllm'])} "
        f"| {x['ratio']:.3f} | {'apart' if x['apart'] else 'overlap'} |"
        for c in ("8", "32")
        for name, x in _headlines(s, c)
    ]
    out = _table(
        [
            "Concurrency",
            "Order",
            "nanoserve with prefix cache, tok/s",
            "vLLM, tok/s",
            "Ratio",
            "Ranges",
        ],
        rows,
    )

    def lat(x: dict, k: str) -> str:
        a, b = x["nanoserve_prefix"][k], x["vllm"][k]
        verdict = "apart" if x["latency_apart"][k] else "overlap"
        return f"{_cell(a)} | {_cell(b)} | {verdict}"

    rows = [
        f"| {c} | {name} | {lat(x, 'ttft_p50_ms')} | {lat(x, 'tpot_p50_ms')} |"
        for c in ("8", "32")
        for name, x in _headlines(s, c)
        if "latency_apart" in x
    ]
    out += _table(
        [
            "Concurrency",
            "Order",
            "TTFT p50 ms, nanoserve",
            "TTFT p50 ms, vLLM",
            "TTFT ranges",
            "TPOT p50 ms, nanoserve",
            "TPOT p50 ms, vLLM",
            "TPOT ranges",
        ],
        rows,
    )

    rows = []
    for n in CHANGES:
        by_c = s.get("ablate", {}).get(n)
        if not by_c:
            continue
        row = [n, CHANGES[n]]
        for c in ("8", "32"):
            x = by_c.get(c)
            if not x:
                row += ["missing", ""]
                continue
            v = x.get("vs_full")
            if v is None:
                verdict = "reference"
            elif v["apart"] and v["same_sign_in_every_block"]:
                verdict = f"{v['ratio']:.3f}, apart in both blocks"
            elif v["apart"]:
                verdict = f"{v['ratio']:.3f}, apart, blocks disagree"
            else:
                verdict = f"{v['ratio']:.3f}, within noise"
            row += [_cell(x), verdict]
        rows.append("| " + " | ".join(row) + " |")
    out += _table(
        [
            "Configuration",
            "Change from full",
            "c8 tok/s",
            "c8 vs full",
            "c32 tok/s",
            "c32 vs full",
        ],
        rows,
    )

    def cells(pairs) -> str:
        return " | ".join(
            f"{p['same']} of {p['prompts']} | "
            + (f"{p['overlap']} of {p['prompts']}" if shared else "-")
            for p, shared in pairs
        )

    rows = []
    for stem, label in HEADLINES:
        for o in ORDERS:
            cs = [s.get(stem, {}).get(c, {}).get(o) for c in ("8", "32")]
            if not all(cs):
                continue
            where = f"headline {o.replace('_', ' ')}{label}"
            rows.append(
                f"| vLLM and nanoserve, {where} | "
                + cells((x["same_text"], True) for x in cs)
                + " |"
            )
            for side, name in (("vllm", "vLLM"), ("nanoserve_prefix", "nanoserve")):
                if all("self_text" in x[side] for x in cs):
                    rows.append(
                        f"| {name} with itself, {where} | "
                        + cells((x[side]["self_text"], False) for x in cs)
                        + " |"
                    )
    for n in CHANGES:
        xs = [s.get("ablate", {}).get(n, {}).get(c) for c in ("8", "32")]
        if not all(xs):
            continue
        rows.append(
            f"| {n} with itself | " + cells((x["self_text"], False) for x in xs) + " |"
        )
        if all("vs_full" in x for x in xs):
            rows.append(
                f"| {n} and full | "
                + cells((x["vs_full"]["same_text"], True) for x in xs)
                + " |"
            )
    out += _table(
        [
            "Compared",
            "c8: same text",
            "c8: a text in common",
            "c32: same text",
            "c32: a text in common",
        ],
        rows,
    )

    groups = []
    for c in ("8", "32"):
        for name, x in _headlines(s, c):
            groups += [
                (f"headline {name}: vLLM", c, x["vllm"]["gpu"]),
                (f"headline {name}: nanoserve", c, x["nanoserve_prefix"]["gpu"]),
            ]
        for n in CHANGES:
            x = s.get("ablate", {}).get(n, {}).get(c)
            if x:
                groups.append((f"ablate {n}", c, x["gpu"]))
    rows = [
        f"| {name} | {c} | {g['sm_mhz_mean']:,.0f} | {g['sm_mhz_max']:,.0f} "
        f"| {g['power_w_mean']:.1f} | {g['temp_c_max']:.1f} "
        f"| {g['runs_slowed']} of {g['runs_sampled']} |"
        for name, c, g in groups
        if g
    ]
    out += _table(
        [
            "Runs",
            "Concurrency",
            "SM clock mean, MHz",
            "SM clock max, MHz",
            "Power mean, W",
            "Max temp, C",
            "Runs with sw_power_cap",
        ],
        rows,
    )
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out) + "\n"


def fill(doc: str, s: dict, block: str = BLOCK) -> str:
    """`doc` with the text between `block`'s table markers replaced."""
    start, end = markers(block)
    i, k = doc.index(start) + len(start), doc.index(end)
    return doc[:i] + "\n" + render_md(s) + doc[k:]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--fill", default="", help="a markdown file whose table block to rewrite"
    )
    ap.add_argument(
        "--block", default=BLOCK, help="the name in that file's table markers"
    )
    a = ap.parse_args(argv)
    s = build(a.out_dir)
    if a.fill:
        with open(a.fill) as f:
            doc = f.read()
        with open(a.fill, "w") as f:
            f.write(fill(doc, s, a.block))
    path = a.out or os.path.join(a.out_dir, "summary.json")
    with open(path, "w") as f:
        json.dump(s, f, indent=1)
        f.write("\n")
    for stem, _ in HEADLINES:
        for c, by_o in s.get(stem, {}).items():
            for o, x in by_o.items():
                print(
                    f"{stem} c{c} {o}: nanoserve+prefix / vLLM = {x['ratio']:.3f}"
                    f"{'' if x['apart'] else ' (ranges overlap)'}"
                )
    for n, by_c in s["ablate"].items():
        for c, x in by_c.items():
            v = x.get("vs_full")
            tail = (
                f" = {v['ratio']:.3f} of full{'' if v['apart'] else ' (overlap)'}"
                if v
                else ""
            )
            print(f"ablate {n} c{c}: {x['mean']:.1f} tok/s{tail}")
    if s["missing"]:
        print("missing:", ", ".join(s["missing"]))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
