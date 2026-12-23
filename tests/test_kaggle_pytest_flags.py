"""Every GPU-host script written from now on (scripts/kaggle_*.py,
scripts/l4_*.py) runs pytest with -rfE (f and E among the -r letters, such as
-rfEs), so a failing test is named in its
log's short summary (and in the tests part's "failed" list), not only as a
count: the int8 GEMV row's scored session 1 logged "1 failed" with an empty
list under -rs (docs/int8_gemv_t4.md). The scripts below were pinned to
their commits and run before this rule; they stay as they ran.

The check reads "-m pytest" with its flags inside one string piece, the way
these scripts build their commands; a pytest started from a list of
arguments (["python", "-m", "pytest", ...]) is not seen, and a script that
does that must be checked by hand."""

from __future__ import annotations

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
BEFORE_THE_RULE = {
    "kaggle_attn.py",
    "kaggle_constrained_t4.py",
    "kaggle_gemv.py",
    "kaggle_int8_gemv_profile.py",
    "kaggle_int8_gemv_t4.py",
    "kaggle_lora_graphs.py",
    "kaggle_lora_int8.py",
    "kaggle_lora_int8_profile.py",
    "kaggle_lora_kdef.py",
    "kaggle_lora_qkv.py",
    "kaggle_lora_qkv_profile.py",
    "kaggle_lora_swap.py",
    "kaggle_recompiles.py",
    "kaggle_spec_catchup.py",
    "kaggle_spec_compile.py",
    "kaggle_spec_graph.py",
    "kaggle_spec_profile.py",
    "kaggle_spec_verify.py",
    "kaggle_specprof.py",
    "kaggle_tp_graph.py",
    "kaggle_vllm_compare.py",
    "kaggle_weight_quant_t4.py",
    "kaggle_weight_quant_t4b.py",
}
_PYTEST = re.compile(r"-m pytest\b([^\"'\n]*)")


def missing_flags(text: str) -> list[str]:
    """Each pytest invocation in text whose flags (on the same string piece)
    lack -rfE: -r with f and E among its letters."""
    out = []
    for m in _PYTEST.finditer(text):
        flags = m.group(1)
        if not any("f" in r and "E" in r for r in re.findall(r"-r([a-zA-Z]+)", flags)):
            out.append(m.group(0).strip())
    return out


def _scripts():
    return sorted(
        p for pat in ("kaggle_*.py", "l4_*.py") for p in (ROOT / "scripts").glob(pat)
    )


@pytest.mark.parametrize(
    "text,bad",
    [
        ('TESTS = ".venv/bin/python -m pytest -q -rfEs tests/a.py"', 0),
        ('TESTS = ".venv/bin/python -m pytest -q -rsfE tests/a.py"', 0),
        ('TESTS = ".venv/bin/python -m pytest -q -rs tests/a.py"', 1),
        ('TESTS = ".venv/bin/python -m pytest -q -rfs tests/a.py"', 1),
        ('TESTS = ".venv/bin/python -m pytest -q -rEs tests/a.py"', 1),
        ('TESTS = ".venv/bin/python -m pytest -q tests/a.py"', 1),
        ('a = "python -m pytest -rfE x"\nb = "python -m pytest -q y"', 1),
        ("no tests here", 0),
    ],
)
def test_the_check_finds_a_pytest_without_the_flag(text, bad):
    assert len(missing_flags(text)) == bad


def test_every_script_after_the_rule_names_its_failures():
    names = {p.name for p in _scripts()}
    # both kinds of GPU-host script are read
    assert any(n.startswith("l4_") for n in names)
    assert any(n.startswith("kaggle_") for n in names)
    assert BEFORE_THE_RULE <= names, "a listed script is gone; drop it from the list"
    late = {
        p.name: missing_flags(p.read_text())
        for p in _scripts()
        if p.name not in BEFORE_THE_RULE
    }
    assert {n: m for n, m in late.items() if m} == {}


def test_the_list_holds_only_scripts_that_lacked_the_flag():
    # a script listed here that already has the flag needs no exemption
    for name in BEFORE_THE_RULE:
        assert missing_flags((ROOT / "scripts" / name).read_text()), name
