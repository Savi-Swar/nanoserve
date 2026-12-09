"""Summarise one scripts/repro_t4.py session from its output directory.

    python -m bench.repro_summary <OUT> [--out <OUT>/summary.json]

Reads the bench.compare files the script wrote:

- headline_{vllm,nanoserve}_first.json: vLLM and nanoserve with its prefix
  cache on shared-prefix, c 8 and 32. Per order and concurrency: the ratio
  of mean tokens/s, whether the min-max ranges are apart, and the GPU as
  sampled during the runs.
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
            res.setdefault(str(c), {})[o] = {
                "nanoserve_prefix": a | {"gpu": gpu_during(ns)},
                "vllm": b | {"gpu": gpu_during(vl)},
                "ratio": a["mean"] / b["mean"],
                "apart": apart(a, b),
                "same_text": same_text(ns, vl),
            }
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
    return {
        "setup": _load(os.path.join(out_dir, "setup.result.json")),
        "cuda": _load(os.path.join(out_dir, "cuda.result.json")),
        "headline": headline(out_dir, missing),
        # the optional headline_fused part: the headline with fused attention
        "headline_fused": headline(out_dir, [], "headline_fused"),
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
START, END = "<!-- repro-tables:start -->", "<!-- repro-tables:end -->"


def _cell(x: dict) -> str:
    return f"{x['mean']:,.1f} ({x['min']:,.1f}-{x['max']:,.1f})"


def render_md(s: dict) -> str:
    """The report's tables, from the summary alone."""
    out = [
        "| Concurrency | Order | nanoserve with prefix cache, tok/s | vLLM, tok/s "
        "| Ratio | Ranges |",
        "|---|---|---|---|---|---|",
    ]
    for stem, label in (("headline", ""), ("headline_fused", ", fused attention")):
        for c in ("8", "32"):
            x_by_o = s.get(stem, {}).get(c, {})
            for o in ORDERS:
                x = x_by_o.get(o)
                if not x:
                    continue
                out.append(
                    f"| {c} | {o.replace('_', ' ')}{label} | {_cell(x['nanoserve_prefix'])} "
                    f"| {_cell(x['vllm'])} | {x['ratio']:.3f} "
                    f"| {'apart' if x['apart'] else 'overlap'} |"
                )
    out += [
        "",
        "| Configuration | Change from full | c8 tok/s | c8 vs full "
        "| c32 tok/s | c32 vs full |",
        "|---|---|---|---|---|---|",
    ]
    for n in CHANGES:
        by_c = s["ablate"].get(n)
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
        out.append("| " + " | ".join(row) + " |")
    out += [
        "",
        "| Compared | c8: same text | c8: a text in common | c32: same text "
        "| c32: a text in common |",
        "|---|---|---|---|---|",
    ]

    def cells(pairs) -> str:
        return " | ".join(
            f"{p['same']} of {p['prompts']} | "
            + (f"{p['overlap']} of {p['prompts']}" if shared else "-")
            for p, shared in pairs
        )

    for o in ORDERS:
        cs = [s["headline"].get(c, {}).get(o) for c in ("8", "32")]
        if all(cs):
            out.append(
                f"| vLLM and nanoserve, headline {o.replace('_', ' ')} | "
                + cells((x["same_text"], True) for x in cs)
                + " |"
            )
    for n in CHANGES:
        xs = [s["ablate"].get(n, {}).get(c) for c in ("8", "32")]
        if not all(xs):
            continue
        out.append(
            f"| {n} with itself | " + cells((x["self_text"], False) for x in xs) + " |"
        )
        if all("vs_full" in x for x in xs):
            out.append(
                f"| {n} and full | "
                + cells((x["vs_full"]["same_text"], True) for x in xs)
                + " |"
            )
    out += [
        "",
        "| Runs | Concurrency | SM clock mean, MHz | SM clock max, MHz | Power mean, W "
        "| Max temp, C | Runs with sw_power_cap |",
        "|---|---|---|---|---|---|---|",
    ]
    rows = []
    for c in ("8", "32"):
        for o in ORDERS:
            x = s["headline"].get(c, {}).get(o)
            if x:
                rows += [
                    (f"headline {o.replace('_', ' ')}: vLLM", c, x["vllm"]["gpu"]),
                    (
                        f"headline {o.replace('_', ' ')}: nanoserve",
                        c,
                        x["nanoserve_prefix"]["gpu"],
                    ),
                ]
        for n in CHANGES:
            x = s["ablate"].get(n, {}).get(c)
            if x:
                rows.append((f"ablate {n}", c, x["gpu"]))
    for name, c, g in rows:
        if g:
            out.append(
                f"| {name} | {c} | {g['sm_mhz_mean']:,.0f} | {g['sm_mhz_max']:,.0f} "
                f"| {g['power_w_mean']:.1f} | {g['temp_c_max']:.1f} "
                f"| {g['runs_slowed']} of {g['runs_sampled']} |"
            )
    return "\n".join(out) + "\n"


def fill(doc: str, s: dict) -> str:
    """`doc` with the text between the table markers replaced."""
    i, k = doc.index(START) + len(START), doc.index(END)
    return doc[:i] + "\n" + render_md(s) + doc[k:]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--fill", default="", help="a markdown file whose table block to rewrite"
    )
    a = ap.parse_args(argv)
    s = build(a.out_dir)
    if a.fill:
        with open(a.fill) as f:
            doc = f.read()
        with open(a.fill, "w") as f:
            f.write(fill(doc, s))
    path = a.out or os.path.join(a.out_dir, "summary.json")
    with open(path, "w") as f:
        json.dump(s, f, indent=1)
        f.write("\n")
    for c, by_o in s["headline"].items():
        for o, x in by_o.items():
            print(
                f"headline c{c} {o}: nanoserve+prefix / vLLM = {x['ratio']:.3f}"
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
