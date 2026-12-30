"""The op-level kernel figure names the kernel bench/kernel_bench.py times.

bench/kernel_bench.py times ``decode_attention``, the contiguous-KV kernel
(M1); the paged kernel, ``paged_decode_attention``, takes block tables and is
not timed there. So the README row and every paragraph citing
results/kernel_bench.json say "contiguous", and none calls the figure paged.
If the bench ever times the paged kernel, this fails until the text follows.
"""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench/kernel_bench.py"
KERNELS = ROOT / "server/kernels/paged_attention_triton.py"
MODULE = "server.kernels.paged_attention_triton"
CITE = "results/kernel_bench.json"
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def _imported(tree: ast.AST) -> set[str]:
    return {
        a.name
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module == MODULE
        for a in n.names
    }


def _called(tree: ast.AST) -> set[str]:
    return {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }


def _docstring(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text())
    (fn,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    return ast.get_docstring(fn) or ""


def _paragraphs(path: Path) -> list[str]:
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", path.read_text())]


def test_the_bench_times_the_contiguous_kernel():
    tree = ast.parse(BENCH.read_text())
    timed = _imported(tree) & _called(tree)
    assert "decode_attention" in timed
    assert "paged_decode_attention" not in _imported(tree) | _called(tree)
    assert "contiguous KV" in _docstring(KERNELS, "decode_attention")
    assert "paged pool" in _docstring(KERNELS, "paged_decode_attention")


def test_the_readme_row_names_the_contiguous_kernel():
    rows = [
        x
        for x in (ROOT / "README.md").read_text().splitlines()
        if x.startswith("|") and f"]({CITE})" in x
    ]
    assert len(rows) == 1, rows
    label = rows[0].split("|")[1]
    assert "contiguous KV" in label, label
    assert "paged" not in label.lower(), label


def test_every_citation_says_contiguous_and_none_says_paged_kernel():
    cited = []
    for path in DOCS:
        for p in _paragraphs(path):
            if CITE not in p and "kernel_bench" not in p:
                continue
            cited.append((path.name, p))
            assert "contiguous" in p.lower(), (path.name, p[:200])
            assert not re.search(r"paged[ -]attention decode kernel", p, re.I)
            assert not re.search(r"paged decode-attention kernel", p, re.I)
    # the README row, the README's kernel paragraph and docs/kernel.md's note
    assert {n for n, _ in cited} >= {"README.md", "kernel.md"}


def _figure() -> str:
    """The README's range, rounded down as tests/readme_numbers.json does."""
    rows = json.loads((ROOT / CITE).read_text())["rows"]
    lo, hi = (
        math.floor(10 * f(r["split_speedup"] for r in rows)) / 10 for f in (min, max)
    )
    return f"{lo:.1f}x to {hi:.1f}x"


def test_each_sentence_stating_the_figure_names_the_contiguous_kernel():
    fig = _figure()
    found = []
    for path in DOCS:
        text = " ".join(path.read_text().split())
        for s in re.split(r"(?<=[.;])\s", text):
            if fig in s:
                found.append(path.name)
                assert re.search(r"contiguous[ -]KV", s), (path.name, s[:200])
    assert found.count("README.md") == 2 and "kernel.md" in found, found


def test_the_figure_is_not_called_paged_anywhere():
    """The phrases the mislabel used are gone from the README and docs."""
    for path in DOCS:
        text = " ".join(path.read_text().split())
        for bad in (
            "Paged decode-attention kernel (Triton, T4)",
            "Wrote a paged-attention decode kernel",
        ):
            assert bad not in text, (path.name, bad)
