"""Summarise the freelist contention runs that name their machine.

`scripts/contention_machine.sh` prints the CPU, then runs
`cpp/bench_contention.cpp` five times. This reads each committed output
(`results/contention_*.txt` listed in RUNS) and writes
`results/contention_machines.json`: per machine and thread count, the range of
each freelist's Mops/s over that machine's runs, and the lowest ratio of the
Treiber stack to the mutex list that the printed figures allow.

The bench prints one decimal, rounded to nearest, so a printed x stands for a
value in [x - 0.05, x + 0.05). The lowest ratio takes the Treiber stack's
lowest printed figure at its lower edge and the mutex list's highest at its
upper edge.

    python -m bench.contention_summary            # rewrite the JSON
    python -m bench.contention_summary --check    # exit 1 if it is stale
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "contention_machines.json"

# machine key -> its output files. The ad hoc x86 file is the same commands
# typed before the script existed, so its header lines are laid out differently.
RUNS = {
    "arm_neoverse_n2": ["results/contention_arm_n2.txt"],
    "x86_xeon_6975p": [
        "results/contention_x86_xeon_adhoc.txt",
        "results/contention_x86_xeon.txt",
    ],
}
LISTS = ("mutex", "naive_cas", "treiber")
ROW = re.compile(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", re.M)
HALF = 0.05  # half of the bench's printed unit


def header(text: str) -> dict:
    def one(pattern: str) -> str:
        m = re.search(pattern, text, re.M)
        if not m:
            raise ValueError(f"no {pattern!r} in the machine header")
        return m.group(1).strip()

    return {
        "model": one(r"^Model name:\s*(.+)$"),
        "architecture": one(r"^Architecture:\s*(.+)$"),
        "cpus": int(one(r"^CPU\(s\):\s*(\d+)$")),
        "threads_per_core": int(one(r"^Thread\(s\) per core:\s*(\d+)$")),
        "cores_per_socket": int(one(r"^Core\(s\) per socket:\s*(\d+)$")),
        "compiler": one(r"^(?:compiler: )?(c\+\+ \(.+)$"),
        "os": one(r'^(?:os: |PRETTY_NAME=")([^"\n]+)"?$'),
    }


def rows(text: str) -> list[dict]:
    """One dict per bench invocation: threads -> the three printed figures."""
    out = []
    for block in re.split(r"^== run \d+.*$", text, flags=re.M)[1:]:
        got = {
            int(t): (float(a), float(b), float(c)) for t, a, b, c in ROW.findall(block)
        }
        out.append(got)
    return out


def summarise(
    runs_by_machine: dict[str, list[str]] | None = None, root: Path = ROOT
) -> dict:
    machines = {}
    for key, files in (runs_by_machine or RUNS).items():
        texts = [(root / f).read_text() for f in files]
        heads = [header(t) for t in texts]
        if any(h != heads[0] for h in heads):
            raise ValueError(f"{key}: the files name different machines")
        runs = [r for t in texts for r in rows(t)]
        threads = sorted(runs[0])
        if any(sorted(r) != threads for r in runs):
            raise ValueError(f"{key}: a run is missing a thread count")
        cells = {}
        for t in threads:
            cell = {}
            for i, name in enumerate(LISTS):
                xs = [r[t][i] for r in runs]
                cell[name] = {"min": min(xs), "max": max(xs)}
            low = (cell["treiber"]["min"] - HALF) / (cell["mutex"]["max"] + HALF)
            cell["treiber_over_mutex_lowest"] = low
            cells[str(t)] = cell
        machines[key] = {
            **heads[0],
            "files": {
                f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in files
            },
            "runs": len(runs),
            "threads": cells,
        }
    return {
        "bench": "cpp/bench_contention.cpp",
        "unit": "Mops/s, each figure the bench's median of 5, printed to one decimal",
        "printed_half_unit": HALF,
        "machines": machines,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args(argv)
    text = json.dumps(summarise(), indent=1) + "\n"
    if a.check:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"{OUT.name} is stale", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
