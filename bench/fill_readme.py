"""Paste the benchmark headline and table from results/compare.json into README.md.

Every number in the README's benchmark block comes from here, never from a
hand edit. The block sits between two marker comments; everything else in
the README is untouched.

    uv run python -m bench.fill_readme            # results/compare.json -> README.md
    uv run python -m bench.fill_readme --check    # exit 1 if README is stale
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

START = "<!-- compare:start -->"
END = "<!-- compare:end -->"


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
        pct = f"{100 * o['mean'] / r['mean']:.0f}%"
        if overlap:
            pct += " (within noise)"
        parts.append(f"{pct} at concurrency {c}")
    frac = ", ".join(parts[:-1]) + f" and {parts[-1]}"
    c1, cmax = concs[0], concs[-1]
    ttft = (
        f"TTFT p50 is {by[(our, c1)]['ttft_p50']:.0f} ms against "
        f"{by[(ref_name, c1)]['ttft_p50']:.0f} ms at concurrency {c1} and "
        f"{by[(our, cmax)]['ttft_p50']:.0f} ms against "
        f"{by[(ref_name, cmax)]['ttft_p50']:.0f} ms at concurrency {cmax}"
    )
    model = env["model"]
    return (
        f"**Headline ({when}, 1-minute load average at most {load_max:.1f} on "
        f"{env['cores']} cores during the runs):** serving `{model}` in fp16 "
        f"with greedy {env['max_tokens']}-token completions on this "
        f"{env['chip']} ({env['memory_gb']:.0f} GB), `{our}` on MPS delivers "
        f"{frac} of `{ref_name}` output tokens/s "
        f"({llama_version(env['llama_cpp'])}, same GGUF weights, same client, "
        f"{d['args']['runs']} runs per cell). "
        f"{ttft}."
    )


def block(d: dict, md: str, when: str) -> str:
    return "\n".join([START, headline(d, when), "", md.strip(), END])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--json", default="results/compare.json")
    p.add_argument("--md", default="results/compare.md")
    p.add_argument("--readme", default="README.md")
    p.add_argument("--check", action="store_true", help="only report staleness")
    a = p.parse_args(argv)
    d = load(Path(a.json))
    if "CONTENTION" in Path(a.md).read_text():
        print("refusing: results are flagged CONTENDED", file=sys.stderr)
        return 2
    when = d["environment"].get("date")
    if not when:
        mtime = os.path.getmtime(a.json)
        when = (
            datetime.datetime.fromtimestamp(mtime)
            .astimezone()
            .isoformat(timespec="minutes")
        )
    when = when[:16].replace("T", " ")
    readme = Path(a.readme)
    text = readme.read_text()
    i, j = text.find(START), text.find(END)
    if i < 0 or j < 0:
        print(f"markers {START} / {END} not found in {a.readme}", file=sys.stderr)
        return 2
    new = text[:i] + block(d, Path(a.md).read_text(), when) + text[j + len(END) :]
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
