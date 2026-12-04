"""Every number in README.md is generated or mapped to a committed result.

A number either sits inside the generated benchmark block (written by
bench/fill_readme.py and checked by its own --check), or has an entry in
tests/readme_numbers.json. An entry is one of two kinds:

- ``expr``: a Python expression (or a list of them, one per meaning of the
  token) over committed files, formatted with ``fmt`` and compared to the
  README text. ``j(path)`` loads JSON, ``rx(path, pattern)`` returns the
  first capture group as a float, ``S`` is results/summary.txt.
- ``literal``: a number that is not a measurement (a year, an HTTP status, a
  size in a setup line), with the reason.

Numbers in fenced code, inline code, link targets and HTML comments are
commands or markup, not claims, and are skipped. The check is per distinct
token string: if one string means two things, every meaning must be listed
under ``expr`` or it is verified only once. The test fails on an unmapped
number, a mismatch, and a manifest entry the README no longer uses.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
MANIFEST = Path(__file__).with_name("readme_numbers.json")

# a number not glued to a word (Qwen2.5, fp16, 0.5B, p99 are identifiers);
# a trailing "x" is a ratio unit
NUM = re.compile(r"(?<![\w.§/])(\d+(?:,\d{3})*(?:\.\d+)?)x?(?!\w)(?!\.\d)")


def claim_text(md: str) -> str:
    md = re.sub(r"<!-- compare:start -->.*?<!-- compare:end -->", " ", md, flags=re.S)
    md = re.sub(r"```.*?```", " ", md, flags=re.S)
    md = re.sub(r"<!--.*?-->", " ", md, flags=re.S)
    md = re.sub(r"`[^`\n]*`", " ", md)
    md = re.sub(r"\]\([^)]*\)", "]", md)
    md = re.sub(r"https?://\S+", " ", md)
    md = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", md)  # dates
    return md


def readme_numbers(md: str) -> set[str]:
    return {m.group(1) for m in NUM.finditer(claim_text(md))}


@cache
def j(path: str):
    return json.loads((ROOT / path).read_text())


@cache
def _text(path: str) -> str:
    return (ROOT / path).read_text()


def rx(path: str, pattern: str) -> float:
    m = re.search(pattern, _text(path))
    if not m:
        raise AssertionError(f"{pattern!r} not found in {path}")
    return float(m.group(1).replace(",", ""))


def evaluate(expr: str) -> float:
    env = {
        "j": j,
        "rx": rx,
        "S": "results/summary.txt",
        "min": min,
        "max": max,
        "sum": sum,
        "len": len,
    }
    return eval(expr, {"__builtins__": {}}, env)  # noqa: S307 (committed manifest)


def manifest() -> dict[str, dict]:
    entries = json.loads(MANIFEST.read_text())["numbers"]
    by_text: dict[str, dict] = {}
    for e in entries:
        assert e["text"] not in by_text, f"duplicate manifest entry {e['text']}"
        by_text[e["text"]] = e
    return by_text


def test_every_readme_number_is_mapped():
    unmapped = readme_numbers(README.read_text()) - set(manifest())
    assert not unmapped, (
        f"README numbers with no entry in {MANIFEST.name}: {sorted(unmapped)}; "
        "map each to a committed result or drop it"
    )


def test_manifest_has_no_stale_entries():
    stale = set(manifest()) - readme_numbers(README.read_text())
    assert not stale, f"manifest entries the README no longer uses: {sorted(stale)}"


def test_literals_carry_a_reason():
    for text, e in manifest().items():
        assert ("expr" in e) != ("literal" in e), text
        if "literal" in e:
            assert len(e["literal"]) > 10, f"{text}: say why it is not a measurement"


@pytest.mark.parametrize(
    "entry", [e for e in manifest().values() if "expr" in e], ids=lambda e: e["text"]
)
def test_number_matches_its_committed_source(entry):
    exprs = entry["expr"] if isinstance(entry["expr"], list) else [entry["expr"]]
    for expr in exprs:
        got = entry["fmt"].format(evaluate(expr))
        assert got == entry["text"], f"{expr} -> {got}, README says {entry['text']}"


def test_extractor_skips_identifiers_and_code():
    md = (
        "Qwen2.5-0.5B in fp16, p99 at 4.5x and 62.9 s.\n"
        "`--n 32` and [x](results/a_7B.json) on 2026-08-31.\n"
        "```\nnanoserve_ttft_p99_ms 464.5\n```\n"
        "<!-- compare:start -->\n99.9\n<!-- compare:end -->\n"
    )
    assert readme_numbers(md) == {"4.5", "62.9"}
