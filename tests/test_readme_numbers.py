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

**Rounding (2026-12-30):** a number is rounded against nanoserve, never in
its favour: our gains, speeds, ratios and accuracies down; our latencies,
costs, memory and "at most" bounds up; a baseline (vLLM, llama.cpp, the base
model, a "before") in its own favour. An ``expr`` whose value loses digits
at ``fmt``'s precision must carry ``round`` (one per expression when
``expr`` is a list): ``"down"``, ``"up"``, or ``"none: <why>"`` for a number
with no favourable side (a setting, a spread used as a noise floor, a
temperature), which is rounded to the nearest. ``directed`` rounds the
unrounded value that way, so a number rounded the flattering way fails.

Numbers in fenced code, inline code, link targets and HTML comments are
commands or markup, not claims, and are skipped. The check is per distinct
token string: if one string means two things, every meaning must be listed
under ``expr`` or it is verified only once. The test fails on an unmapped
number, a mismatch, and a manifest entry the README no longer uses.
"""

from __future__ import annotations

import decimal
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


def directed(value: float, fmt: str, way: str) -> str:
    """``value`` formatted with ``fmt`` after rounding it ``way`` ("down" or
    "up") at ``fmt``'s precision. The value is first rounded to 10 decimals,
    so float noise (1.0500000000000003) is not a display unit."""
    if way not in ("down", "up"):
        raise ValueError(f"round must be 'down' or 'up', not {way!r}")
    m = re.search(r"\.(\d+)f", fmt)
    places = int(m.group(1)) if m else 0
    d = decimal.Decimal(repr(float(value))).quantize(
        decimal.Decimal("1e-10"), rounding=decimal.ROUND_HALF_EVEN
    )
    mode = decimal.ROUND_FLOOR if way == "down" else decimal.ROUND_CEILING
    q = d.quantize(decimal.Decimal(1).scaleb(-places), rounding=mode)
    return fmt.format(float(q)) if m else fmt.format(int(q))


def lossy(value: float, fmt: str) -> bool:
    """Whether ``fmt`` drops digits of ``value`` (down and up differ)."""
    if not re.fullmatch(r"\{:,?\.\d+f\}", fmt):
        return False
    return directed(value, fmt, "down") != directed(value, fmt, "up")


def shown(value: float, fmt: str, way: str | None) -> str:
    """The README text an entry's value must have under its direction."""
    if way is None or way.startswith("none: "):
        return fmt.format(value)
    return directed(value, fmt, way)


def rounding_problems(entry: dict) -> list[str]:
    """What is wrong with an entry's rounding: a lossy value with no
    direction, an unknown direction, or text that its direction does not
    give."""
    exprs = entry["expr"] if isinstance(entry["expr"], list) else [entry["expr"]]
    ways = entry.get("round")
    if not isinstance(ways, list):
        ways = [ways] * len(exprs) if "round" not in entry or len(exprs) == 1 else None
    if ways is None or len(ways) != len(exprs):
        return [f"{entry['text']}: round must be one per expression"]
    bad = []
    for expr, way in zip(exprs, ways):
        v = evaluate(expr)
        if way is not None and not (
            way in ("down", "up") or (way.startswith("none: ") and len(way) > 12)
        ):
            bad.append(f"{entry['text']}: unknown round {way!r}")
            continue
        if way is None and lossy(v, entry["fmt"]):
            bad.append(f"{entry['text']}: {expr} loses digits and has no round")
            continue
        got = shown(v, entry["fmt"], way)
        if got != entry["text"]:
            bad.append(f"{expr} rounded {way} -> {got}, README says {entry['text']}")
    return bad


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
    assert rounding_problems(entry) == []


def test_extractor_skips_identifiers_and_code():
    md = (
        "Qwen2.5-0.5B in fp16, p99 at 4.5x and 62.9 s.\n"
        "`--n 32` and [x](results/a_7B.json) on 2026-08-31.\n"
        "```\nnanoserve_ttft_p99_ms 464.5\n```\n"
        "<!-- compare:start -->\n99.9\n<!-- compare:end -->\n"
    )
    assert readme_numbers(md) == {"4.5", "62.9"}


@pytest.mark.parametrize(
    ("value", "fmt", "way", "text"),
    [
        (1.1096, "{:.2f}", "down", "1.10"),  # a gain is never rounded up
        (1.1088, "{:.2f}", "up", "1.11"),
        (19.67374, "{:.1f}", "up", "19.7"),  # an upper bound covers its value
        (0.0001322, "{:.4f}", "up", "0.0002"),
        (-0.0308, "{:.2f}", "down", "-0.04"),  # a gap against us grows
        (1158.47, "{:,.0f}", "up", "1,159"),
        (0.1 + 0.2, "{:.1f}", "up", "0.3"),  # float noise is not a display unit
        (1.0500000000000003, "{:.2f}", "up", "1.05"),
        (1.0501, "{:.2f}", "up", "1.06"),
        (2.0, "{:.1f}", "down", "2.0"),
    ],
)
def test_directed_rounding(value, fmt, way, text):
    assert directed(value, fmt, way) == text


def test_directed_rounding_refuses_an_unknown_direction():
    with pytest.raises(ValueError):
        directed(1.0, "{:.1f}", "nearest")


def _headline() -> dict:
    return manifest()["1.10"]


def test_the_vllm_headline_is_rounded_down():
    # results/repro_t4_fused: 1.1096 and 1.1088 of vLLM's tok/s; half-up
    # gives 1.11, the rule 1.10
    text = README.read_text()
    assert "**1.10x vLLM's tok/s** in both orders" in text
    assert "1.11x" not in claim_text(text)
    e = _headline()
    i = e["expr"].index(
        "j('results/repro_t4_fused/summary.json')['headline_fused']['32']['vllm_first']['ratio']"
    )
    assert e["round"][i] == "down"


def test_a_flattering_round_is_caught():
    e = dict(_headline())
    e["round"] = ["up" if w == "down" else w for w in e["round"]]
    assert any("rounded up -> 1.11" in p for p in rounding_problems(e))


def test_a_lossy_value_with_no_round_is_caught():
    e = dict(_headline())
    del e["round"]
    assert any("has no round" in p for p in rounding_problems(e))
    e["round"] = ["nearest"] * len(e["expr"])
    assert any("unknown round" in p for p in rounding_problems(e))
    e["round"] = ["none: x"] * len(e["expr"])
    assert any("unknown round" in p for p in rounding_problems(e))


def test_every_lossy_entry_has_a_direction():
    bad = [p for e in manifest().values() if "expr" in e for p in rounding_problems(e)]
    assert bad == []
