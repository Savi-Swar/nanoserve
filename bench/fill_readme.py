"""Paste the benchmark headline and table from results/compare.json into README.md.

Every number in the README's benchmark block comes from here, never from a
hand edit. The block sits between two marker comments; everything else in
the README is untouched.

    uv run python -m bench.fill_readme            # results/compare.json -> README.md
    uv run python -m bench.fill_readme --check    # exit 1 if README is stale

With no results/compare.json the block must hold the pending notice instead,
so --check runs in CI either way.

Every number is rounded against nanoserve (the README's rounding rule,
tests/test_readme_numbers.py): its tokens/s and its share of the reference
down, its latencies up; the reference's tokens/s up and its latencies down;
"at most" figures (load, swap, the reference's spread) up. The table and its
notes are rendered here from results/compare.json, not pasted from
results/compare.md, so the rounding is this file's.
"""

from __future__ import annotations

import argparse
import datetime
import decimal
import json
import os
import re
import statistics
import sys
from pathlib import Path

START = "<!-- compare:start -->"
END = "<!-- compare:end -->"
# The block's contents while no clean results/compare.json is committed: the
# README then makes no claim against the reference server.
PENDING = (
    "_Pending: no uncontended `make compare` run is committed yet "
    "(`results/compare.json` is absent), so this README makes no throughput "
    "claim against llama.cpp on this Mac. `bench/fill_readme.py` writes this "
    "block from that file and CI fails if the two disagree._"
)


def load(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def cell_stats(cell: dict) -> dict:
    runs = cell["runs"]
    tps = [r["tokens_per_s"] for r in runs]
    ttft = [r["ttft_p50_ms"] for r in runs]
    return {
        "mean": sum(tps) / len(tps),
        "lo": min(tps),
        "hi": max(tps),
        "ttft_p50": sum(ttft) / len(ttft),
        "load_max": max(r["load_1m_before"] for r in runs),
    }


def directed(value: float, nd: int, way: str) -> str:
    """``value`` with ``nd`` decimals, rounded ``way`` ("down" or "up"); float
    noise below 1e-10 is not a display unit."""
    d = decimal.Decimal(repr(float(value))).quantize(
        decimal.Decimal("1e-10"), rounding=decimal.ROUND_HALF_EVEN
    )
    mode = decimal.ROUND_FLOOR if way == "down" else decimal.ROUND_CEILING
    q = d.quantize(decimal.Decimal(1).scaleb(-nd), rounding=mode)
    return f"{q:.{nd}f}"


def dn(value: float, nd: int) -> str:
    return directed(value, nd, "down")


def up(value: float, nd: int) -> str:
    return directed(value, nd, "up")


def _rng(xs: list[float], nd: int, way: str) -> str:
    m, lo, hi = statistics.fmean(xs), min(xs), max(xs)
    f = dn if way == "down" else up
    if lo == hi:
        return f(m, nd)
    return f"{f(m, nd)} ({f(lo, nd)}–{f(hi, nd)})"


def table(d: dict) -> str:
    """The results table, as bench.compare.render_table lays it out, with
    every figure rounded against nanoserve."""
    ref_name = d["reference"]
    by_c: dict[int, dict[str, dict]] = {}
    for c in d["cells"]:
        by_c.setdefault(c["concurrency"], {})[c["server"]] = c
    rows = [
        "| concurrency | server | output tok/s mean (min–max) | TTFT p50 ms "
        "| TTFT p99 ms | TPOT p50 ms | vs reference |",
        "|---|---|---|---|---|---|---|",
    ]
    for conc in sorted(by_c):
        ref = by_c[conc].get(ref_name)
        for name, cell in sorted(by_c[conc].items(), key=lambda kv: kv[0] != ref_name):
            ours = name != ref_name
            fast, slow = ("down", "up") if ours else ("up", "down")
            col = {k: [r[k] for r in cell["runs"]] for k in cell["runs"][0]}
            row = (
                f"| {conc} | {name} | {_rng(col['tokens_per_s'], 1, fast)} "
                f"| {_rng(col['ttft_p50_ms'], 0, slow)} "
                f"| {_rng(col['ttft_p99_ms'], 0, slow)} "
                f"| {_rng(col['tpot_p50_ms'], 1, slow)} |"
            )
            if ref is None:
                row += " – |"
            elif not ours:
                row += " reference |"
            else:
                o, r = cell_stats(cell), cell_stats(ref)
                pct = f"{dn(100 * o['mean'] / r['mean'], 0)}%"
                if o["lo"] <= r["hi"] and r["lo"] <= o["hi"]:
                    pct += " (within noise)"
                row += f" {pct} |"
            rows.append(row)
    return "\n".join(rows)


def notes(d: dict, md: str) -> str:
    """results/compare.md's lines after its table, with the noise floor, the
    load and the swap re-rounded up (each is an "at most")."""
    lines = md.strip().splitlines()
    rest = [ln for ln in lines if not ln.startswith("|")]
    ref = [c for c in d["cells"] if c["server"] == d["reference"]]

    def spread(c):
        t = [r["tokens_per_s"] for r in c["runs"]]
        return (max(t) - min(t)) / statistics.fmean(t) * 100

    runs = [r for c in d["cells"] for r in c["runs"]]
    # (line it sits on, pattern, replacement)
    subs = [
        (
            "Noise floor",
            r"spreads up to [\d.]+%",
            f"spreads up to {up(max(map(spread, ref)), 1)}%",
        ),
        (
            "Machine was quiet",
            r"\(max [\d.]+\)",
            f"(max {up(max(r['load_1m_before'] for r in runs), 1)})",
        ),
        (
            "Machine was quiet",
            r"swap used at most [\d.]+ GB",
            f"swap used at most {up(max(r['swap_used_mb'] for r in runs) / 1024, 1)} GB",
        ),
    ]
    out = "\n".join(rest)
    for line, pat, rep in subs:
        out, k = re.subn(pat, rep, out)
        # the line is there but its wording changed: fail rather than paste
        # the figure unrounded
        if line in out and k != 1:
            raise ValueError(f"results/compare.md: {k} matches for {pat!r}, want 1")
    return out.strip()


def llama_version(raw: str) -> str:
    """'version: 1.1.0 (build 12774, commit abc)' -> 'llama.cpp 1.1.0 build 12774'."""
    parts = raw.removeprefix("version: ").replace("(", "").replace(")", "")
    words = parts.replace(",", "").split()
    build = words[words.index("build") + 1] if "build" in words else ""
    return f"llama.cpp {words[0]}" + (f" build {build}" if build else "")


def headline(d: dict, when: str) -> str:
    env = d["environment"]
    ref_name = d["reference"]
    by = {}
    for c in d["cells"]:
        by[(c["server"], c["concurrency"])] = cell_stats(c)
    ours = sorted({s for s, _ in by if s != ref_name})
    if len(ours) != 1:
        raise SystemExit(f"expected one non-reference server, got {ours}")
    our = ours[0]
    concs = sorted({c for _, c in by})
    load_max = max(v["load_max"] for v in by.values())
    parts = []
    for c in concs:
        o, r = by[(our, c)], by[(ref_name, c)]
        overlap = o["lo"] <= r["hi"] and r["lo"] <= o["hi"]
        pct = f"{dn(100 * o['mean'] / r['mean'], 0)}%"
        if overlap:
            pct += " (within noise)"
        parts.append(f"{pct} at concurrency {c}")
    frac = ", ".join(parts[:-1]) + f" and {parts[-1]}"
    c1, cmax = concs[0], concs[-1]
    ttft = (
        f"TTFT p50 is {up(by[(our, c1)]['ttft_p50'], 0)} ms against "
        f"{dn(by[(ref_name, c1)]['ttft_p50'], 0)} ms at concurrency {c1} and "
        f"{up(by[(our, cmax)]['ttft_p50'], 0)} ms against "
        f"{dn(by[(ref_name, cmax)]['ttft_p50'], 0)} ms at concurrency {cmax}"
    )
    model = env["model"]
    return (
        f"**Headline ({when}, 1-minute load average at most {up(load_max, 1)} on "
        f"{env['cores']} cores during the runs):** serving `{model}` in fp16 "
        f"with greedy {env['max_tokens']}-token completions on this "
        f"{env['chip']} ({env['memory_gb']:.0f} GB), `{our}` on MPS delivers "
        f"{frac} of `{ref_name}` output tokens/s "
        f"({llama_version(env['llama_cpp'])}, same GGUF weights, same client, "
        f"{d['args']['runs']} runs per cell). "
        f"{ttft}."
    )


# formatters (prettier) must not re-pad the generated table, or --check
# reports it stale after any unrelated README edit
NOFMT = ("<!-- prettier-ignore-start -->", "<!-- prettier-ignore-end -->")


def block(d: dict, md: str, when: str) -> str:
    body = [headline(d, when), "", table(d), "", notes(d, md)]
    return "\n".join([START, NOFMT[0], "", *body, "", NOFMT[1], END])


def pending_block() -> str:
    return "\n".join([START, NOFMT[0], "", PENDING, "", NOFMT[1], END])


def expected_block(json_path: Path, md_path: Path) -> str:
    """The block the README must contain: generated from the results file, or
    the pending notice when no results file is committed."""
    if not json_path.exists():
        return pending_block()
    d = load(json_path)
    md = md_path.read_text()
    if "CONTENTION" in md:
        raise Contended
    when = d["environment"].get("date")
    if not when:
        mtime = os.path.getmtime(json_path)
        when = (
            datetime.datetime.fromtimestamp(mtime)
            .astimezone()
            .isoformat(timespec="minutes")
        )
    return block(d, md, when[:16].replace("T", " "))


class Contended(Exception):
    pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--json", default="results/compare.json")
    p.add_argument("--md", default="results/compare.md")
    p.add_argument("--readme", default="README.md")
    p.add_argument("--check", action="store_true", help="only report staleness")
    a = p.parse_args(argv)
    try:
        want = expected_block(Path(a.json), Path(a.md))
    except Contended:
        print("refusing: results are flagged CONTENDED", file=sys.stderr)
        return 2
    readme = Path(a.readme)
    text = readme.read_text()
    i, j = text.find(START), text.find(END)
    if i < 0 or j < 0:
        print(f"markers {START} / {END} not found in {a.readme}", file=sys.stderr)
        return 2
    new = text[:i] + want + text[j + len(END) :]
    if new == text:
        print("README benchmark block is current")
        return 0
    if a.check:
        print("README benchmark block is stale", file=sys.stderr)
        return 1
    readme.write_text(new)
    print(f"wrote benchmark block to {a.readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
