"""The op-level kernel figures name the kernel they time.

bench/kernel_bench.py times ``decode_attention``, the contiguous-KV kernel
(M1), against PyTorch SDPA with repeat_kv; the paged kernel,
``paged_decode_attention``, takes block tables and is not timed there. So
every op-level speedup in the README and docs is attributed to the
contiguous kernel, the README row's label says "contiguous KV", and the
README states the figure as its two end points, each rounded down. If the
bench ever times the paged kernel, this fails until the text follows.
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
# an op-level speedup: "5x", "4.4x", "5-8x", "4.8-8.0x"
SPEEDUP = re.compile(r"\b\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?x\b")
OP_LEVEL = re.compile(r"op[ -]level", re.I)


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


def _table_rows(path: Path) -> list[str]:
    return [x for x in path.read_text().splitlines() if x.startswith("|")]


def _sentences(path: Path) -> list[str]:
    """Prose sentences, table rows and headings left out."""
    prose = "\n".join(
        x
        for x in path.read_text().splitlines()
        if not x.startswith("|") and not x.startswith("#")
    )
    out = []
    for para in re.split(r"\n\s*\n", prose):
        out += re.split(r"(?<=[.;])\s", " ".join(para.split()))
    return out


def _paragraphs(path: Path) -> list[str]:
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", path.read_text())]


def _points() -> tuple[tuple[int, str], tuple[int, str]]:
    """(batch, figure) at the minimum and the maximum, each rounded down as
    tests/readme_numbers.json rounds them."""
    rows = json.loads((ROOT / CITE).read_text())["rows"]
    lo = min(rows, key=lambda r: r["split_speedup"])
    hi = max(rows, key=lambda r: r["split_speedup"])

    def down(x: float) -> str:
        return f"{math.floor(10 * x) / 10:.1f}x"

    return (lo["batch"], down(lo["split_speedup"])), (
        hi["batch"],
        down(hi["split_speedup"]),
    )


def test_the_bench_times_the_contiguous_kernel():
    tree = ast.parse(BENCH.read_text())
    timed = _imported(tree) & _called(tree)
    assert "decode_attention" in timed
    assert "paged_decode_attention" not in _imported(tree) | _called(tree)
    assert "contiguous KV" in _docstring(KERNELS, "decode_attention")
    assert "paged pool" in _docstring(KERNELS, "paged_decode_attention")


def test_the_readme_row_names_the_contiguous_kernel():
    rows = [x for x in _table_rows(ROOT / "README.md") if f"]({CITE})" in x]
    assert len(rows) == 1, rows
    label = rows[0].split("|")[1]
    assert "contiguous KV" in label, label
    # no cell of the row, the result included, calls it paged
    assert "paged" not in rows[0].lower(), rows[0]


def test_every_op_level_speedup_names_the_contiguous_kernel():
    """In each sentence with an op-level speedup, the last kernel named before
    the first figure is the contiguous one; a table row with one says
    contiguous and never paged."""
    seen = []
    for path in DOCS:
        for s in _sentences(path):
            m = SPEEDUP.search(s)
            if not (m and OP_LEVEL.search(s)):
                continue
            seen.append(path.name)
            before = s[: m.start()].lower()
            assert "contiguous" in before, (path.name, s[:200])
            assert before.rfind("contiguous") > before.rfind("paged"), (
                path.name,
                s[:200],
            )
        for row in _table_rows(path):
            if SPEEDUP.search(row) and OP_LEVEL.search(row):
                seen.append(path.name)
                assert "contiguous" in row.lower() and "paged" not in row.lower(), row
    # the README row and paragraph, kernel.md's 5-8x line, the writeup's two
    assert seen.count("README.md") == 2, seen
    assert "kernel.md" in seen and seen.count("writeup.md") == 2, seen


def test_the_op_level_table_heading_names_the_contiguous_kernel():
    lines = (ROOT / "docs/kernel.md").read_text().splitlines()
    i = next(n for n, x in enumerate(lines) if x.startswith("| B | sdpa+repeat_kv"))
    heading = next(x for x in reversed(lines[:i]) if x.startswith("#"))
    assert "contiguous" in heading and "paged" not in heading.lower(), heading


def test_the_readme_states_the_end_points_each_rounded_down():
    """A range would have to round outward (its top up); the README states
    the figure as its two end points instead, each a gain rounded down."""
    (b_lo, lo), (b_hi, hi) = _points()
    rows = json.loads((ROOT / CITE).read_text())["rows"]
    batches = [r["batch"] for r in rows]
    # the end points are the smallest and largest batch, as the text says
    assert (b_lo, b_hi) == (min(batches), max(batches))
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert (
        f"**{lo} faster at batch {b_lo}, {hi} at batch {b_hi}** at op level" in readme
    )
    assert (
        f"contiguous-KV kernel is {lo} faster than the PyTorch SDPA path at batch"
        f" {b_lo} and {hi} at batch {b_hi}"
    ) in readme
    for path in DOCS:
        text = " ".join(path.read_text().split())
        assert f"{lo} to {hi}" not in text, path.name


def test_every_citation_says_contiguous():
    cited = []
    for path in DOCS:
        for p in _paragraphs(path):
            if CITE in p or "kernel_bench" in p:
                cited.append(path.name)
                assert "contiguous" in p.lower(), (path.name, p[:200])
    assert {"README.md", "kernel.md"} <= set(cited)


def test_the_paged_kernel_is_not_called_untimed():
    """The paged kernel has op-level timings against other baselines
    (results/verify_attn_bench_t4.json, results/fused_attn_micro_t4_*.json);
    what no committed run has is this bench's SDPA-plus-repeat_kv baseline."""
    for path in DOCS:
        text = " ".join(path.read_text().split()).lower()
        assert "has no op-level timing" not in text, path.name
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert (
        "That bench does not time the paged kernel, and no committed run compares"
        " the paged kernel with this SDPA-plus-repeat_kv baseline."
    ) in readme
