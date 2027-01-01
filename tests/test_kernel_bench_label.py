"""The op-level kernel figures name the kernel they time.

bench/kernel_bench.py times ``decode_attention``, the contiguous-KV kernel
(M1), against PyTorch SDPA with repeat_kv; the paged kernel,
``paged_decode_attention``, takes block tables and is not timed there. So
every op-level speedup in the README and docs is attributed to the
contiguous kernel, the README row's label says "contiguous KV", and the
paged kernel's own op-level timings are described as committed. If the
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


def _range() -> tuple[str, str]:
    """The README's two ends: gains across batches, each a point claim,
    so each rounds down as tests/readme_numbers.json rounds them."""
    rows = json.loads((ROOT / CITE).read_text())["rows"]

    def down(x: float) -> str:
        return f"{math.floor(10 * x) / 10:.1f}x"

    return down(min(r["split_speedup"] for r in rows)), down(
        max(r["split_speedup"] for r in rows)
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


def test_the_readme_states_the_range_each_end_rounded_down():
    lo, hi = _range()
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert f"**{lo} to {hi} faster** at op level" in readme
    assert (
        f"contiguous-KV kernel is {lo} to {hi} faster than `repeat_kv` + PyTorch SDPA"
        in readme
    )


def test_the_timed_baseline_includes_the_key_and_value_copies():
    """What the wording rests on: run_sdpa copies keys and values group times
    and then calls SDPA, time_fn times all of it, and no row times SDPA alone."""
    tree = ast.parse(BENCH.read_text())
    (fn,) = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "run_sdpa"
    ]
    src = ast.unparse(fn)
    assert "k.repeat_interleave(group, dim=1)" in src
    assert "v.repeat_interleave(group, dim=1)" in src
    assert "scaled_dot_product_attention(q4, kk, vv)" in src
    assert "ms_sdpa = time_fn(run_sdpa)" in ast.unparse(tree)
    d = json.loads((ROOT / CITE).read_text())
    assert d["heads"] / d["kv_heads"] == 7
    for r in d["rows"]:
        assert {k for k in r if k.endswith("_ms")} == {
            "sdpa_ms",
            "triton_ms",
            "triton_split_ms",
        }
        assert math.isclose(r["split_speedup"], r["sdpa_ms"] / r["triton_split_ms"])


def test_every_op_level_speedup_names_the_copies():
    """Each sentence or table row with an op-level speedup names repeat_kv, and
    says the copying is timed; the README paragraph says it in its next one."""
    n = 0
    for path in DOCS:
        for s in [*_sentences(path), *_table_rows(path)]:
            if SPEEDUP.search(s) and OP_LEVEL.search(s):
                n += 1
                assert "`repeat_kv`" in s, (path.name, s[:200])
                assert re.search(r"copies timed|includes", s) or (
                    path.name == "README.md" and not s.startswith("|")
                ), (path.name, s[:200])
        text = " ".join(path.read_text().split())
        assert not re.search(r"faster than (?:the )?PyTorch SDPA", text), path.name
    assert n == 5, n
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert (
        "That baseline's time includes copying every key and value 7 times, from "
        "2 KV heads to 14 query heads."
    ) in readme
    assert "this is not a lead over SDPA alone, which the bench does not time" in readme
    (row,) = [x for x in _table_rows(ROOT / "README.md") if f"]({CITE})" in x]
    assert "includes copying every key and value 7 times" in row.split("|")[2]
    assert "the lead over SDPA alone is unknown" in row
    assert (
        "PyTorch SDPA on keys and values copied from 2 to 14 heads inside the timed "
        "part. SDPA without the copies is not timed"
    ) in row.split("|")[3]


def test_kernel_md_says_what_the_baseline_includes_and_who_avoids_it():
    t = " ".join((ROOT / "docs" / "kernel.md").read_text().split())
    assert "Both parts are timed, and the JSON does not split them." in t
    assert (
        "compare the contiguous kernel with `repeat_kv` + SDPA, not with SDPA alone. "
        "The lead over SDPA alone is not measured."
    ) in t
    lock = (ROOT / "uv.lock").read_text()
    (version,) = re.findall(r'^name = "transformers"\nversion = "([^"]+)"', lock, re.M)
    assert (
        f"At a one-token step transformers {version}, the version in `uv.lock`, does "
        "this or passes `enable_gqa=True`; it still copies under `torch.compile` with "
        "a mask."
    ) in t
    (torch_version,) = re.findall(r'^name = "torch"\nversion = "([^"+]+)', lock, re.M)
    assert (
        f"With `enable_gqa=True` SDPA's backend decides: in PyTorch {torch_version} the "
        "memory-efficient backend on CUDA takes the KV heads as stored, and the math "
        "backend copies them."
    ) in t


def test_the_summary_line_names_its_baseline():
    """results/summary.txt keeps the line its run wrote; the generator names
    the baseline, and kernel.md says what the old line's is."""
    lines = (ROOT / "results" / "summary.txt").read_text().splitlines()
    rows = json.loads((ROOT / CITE).read_text())["rows"]
    cells = "  ".join(f"B{r['batch']}:{r['split_speedup']:.1f}x" for r in rows)
    assert lines[32] == f"decode kernel vs sdpa (T=2048): {cells}"
    t = " ".join((ROOT / "docs" / "kernel.md").read_text().split())
    assert (
        'line 33 of `results/summary.txt`, "decode kernel vs sdpa", holds the same '
        "committed times, so its baseline is also `repeat_kv` + SDPA with the copies "
        "timed."
    ) in t
    gen = (ROOT / "scripts" / "gpu_run.py").read_text()
    assert "contiguous decode kernel vs repeat_kv+sdpa, copies timed" in gen
    assert "decode kernel vs sdpa" not in gen


def test_every_citation_says_contiguous():
    cited = []
    for path in DOCS:
        for p in _paragraphs(path):
            if CITE in p or "kernel_bench" in p:
                cited.append(path.name)
                assert "contiguous" in p.lower(), (path.name, p[:200])
    assert {"README.md", "kernel.md"} <= set(cited)


def test_the_paged_kernels_timings_are_described_as_committed():
    """The paged kernel has op-level timings, against other baselines:
    verify_attn_bench_t4's per_row (against SDPA over K/V gathered
    beforehand) and fused_attn_micro's attn_only (alone in a CUDA graph).
    Both producers time paged_decode_attention."""
    for path in DOCS:
        text = " ".join(path.read_text().split()).lower()
        assert "no op-level timing" not in text, path.name
        assert "no committed run compares" not in text, path.name
    verify = json.loads((ROOT / "results/verify_attn_bench_t4.json").read_text())
    assert all({"per_row", "sdpa"} <= set(c["us"]) for c in verify["cells"])
    micro = json.loads((ROOT / "results/fused_attn_micro_t4_short.json").read_text())
    assert all(
        any(k.startswith("attn_only_s") for k in r["ms_per_step"])
        for r in micro["rows"]
    )
    for producer, key in (
        ("bench/verify_attn_bench.py", "per_row"),
        ("bench/fused_attn_bench.py", "attn_only"),
    ):
        src = (ROOT / producer).read_text()
        assert key in src and "paged_decode_attention(" in src, producer
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert (
        "That bench does not time the paged kernel. The paged kernel's op-level"
        " timings are against SDPA over K/V gathered beforehand"
        " ([results/verify_attn_bench_t4.json](results/verify_attn_bench_t4.json))"
        " and alone in a CUDA graph"
    ) in readme
    kernel_md = " ".join(
        re.sub(r"(?m)^> ?", "", (ROOT / "docs/kernel.md").read_text()).split()
    )
    assert "`results/verify_attn_bench_t4.json`, `per_row`" in kernel_md
    assert "`results/fused_attn_micro_t4_*.json`, `attn_only`" in kernel_md


UNTIMED = re.compile(
    r"not (?:been )?timed|never timed|untimed|no op-level|"
    r"(?:does|did|do)(?: not|n't) time",
    re.I,
)
PAGED_KERNEL = re.compile(r"paged (?:kernel|one|decode|attention)", re.I)
SCOPE = re.compile(r"\b(?:that run|that bench|this bench|neither)\b", re.I)


def _plain_sentences(path: Path) -> list[str]:
    """Every sentence, blockquote markers dropped, tables and headings kept."""
    text = re.sub(r"(?m)^> ?", "", path.read_text())
    out = []
    for para in re.split(r"\n\s*\n", text):
        out += re.split(r"(?<=[.;])\s", " ".join(para.split()))
    return out


def test_no_sentence_calls_the_paged_kernel_untimed_without_a_scope():
    """The paged kernel has op-level timings, so a sentence that says it was
    not timed must say by what: that run, that bench, or neither table."""
    scoped = []
    for path in DOCS:
        for s in _plain_sentences(path):
            if PAGED_KERNEL.search(s) and UNTIMED.search(s):
                assert SCOPE.search(s), (path.name, s[:200])
                scoped.append(path.name)
    assert sorted(scoped) == ["README.md", "kernel_fair_t4.md", "writeup.md"], scoped


def test_the_writeup_bullet_names_both_kernels():
    lines = (ROOT / "docs/writeup.md").read_text().splitlines()
    (bullet,) = [x for x in lines if x.startswith("- Wrote ") and "Triton" in x]
    assert bullet.startswith(
        "- Wrote decode-attention kernels in Triton, contiguous and paged"
    )
    for path in DOCS:
        assert not re.search(r"wrote a paged", path.read_text(), re.I), path.name


def test_the_readme_paragraph_links_the_paged_timings():
    (para,) = [
        p
        for p in _paragraphs(ROOT / "README.md")
        if f"]({CITE})" in p and not p.startswith("|")
    ]
    for f in (
        "results/verify_attn_bench_t4.json",
        "results/fused_attn_micro_t4_short.json",
    ):
        assert f"]({f})" in para, f
    assert para.count(f"]({CITE})") == 1


def test_no_row_of_the_op_level_table_says_paged():
    lines = (ROOT / "docs/kernel.md").read_text().splitlines()
    i = next(n for n, x in enumerate(lines) if x.startswith("| B | sdpa+repeat_kv"))
    rows = []
    for x in lines[i:]:
        if not x.startswith("|"):
            break
        rows.append(x)
    assert len(rows) >= 7, rows  # head, rule, five batches
    assert not any("paged" in r.lower() for r in rows), rows
